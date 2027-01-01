"""Selective camera revisions over real, hash-bound Scene3D project files."""
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import tempfile
import unittest

from rig_errors import RigError
from scene3d_contracts import canonical_bytes, load_project
from scene3d_example import build_example
from scene3d_evaluate import camera_matrices, evaluate_scene


class DirectorCameraRevisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        self.bundle = build_example(self.source)
        self._add_second_shot()
        self.bundle = load_project(self.source)
        self.digest = self.bundle['inventory']['project.json']['sha256']
        self.before_bytes = {p.relative_to(self.source).as_posix(): p.read_bytes()
                             for p in self.source.rglob('*') if p.is_file()}

    def _add_second_shot(self):
        project = deepcopy(self.bundle['project'])
        scene = deepcopy(self.bundle['documents']['example-scene.json'])
        shot = deepcopy(self.bundle['documents']['example-shot.json'])
        scene.update(id='second-scene', shots=['second-shot'])
        shot.update(id='second-shot', name='Second unchanged shot')
        scene_bytes = canonical_bytes(scene)
        (self.source / 'second-scene.json').write_bytes(scene_bytes)
        scene_ref = dict(kind='scene3d-scene', id='second-scene', version=scene['version'],
                         path='second-scene.json', sha256=hashlib.sha256(scene_bytes).hexdigest())
        shot['scene'] = scene_ref
        shot_bytes = canonical_bytes(shot)
        (self.source / 'second-shot.json').write_bytes(shot_bytes)
        second_ref = dict(kind='scene3d-shot', id='second-shot', version=shot['version'],
                          path='second-shot.json', sha256=hashlib.sha256(shot_bytes).hexdigest())
        project['shots'].append(second_ref)
        project['scenes'].append(scene_ref)
        project['dependency_lock'] += [scene_ref, second_ref]
        (self.source / 'project.json').write_bytes(canonical_bytes(project))

    @staticmethod
    def transform(x):
        return dict(translation=[x, 3, 5], rotation=[0, 0, 0, 1], scale=[1, 1, 1])

    def revise(self, destination, transform=None, digest=None, shot='example-shot'):
        from director_camera_revision import revise_camera
        return revise_camera(self.source, destination, shot,
                             self.digest if digest is None else digest,
                             self.transform(9) if transform is None else transform)

    def test_revision_isolated_half_open_and_original_remains_rollback_source(self):
        destination = self.root / 'revised'
        result = self.revise(destination)
        reopened = load_project(destination)
        self.assertEqual(reopened['status'], 'hash-and-contract-verified')
        self.assertEqual({p.relative_to(self.source).as_posix(): p.read_bytes()
                          for p in self.source.rglob('*') if p.is_file()}, self.before_bytes)
        revised = {p.relative_to(destination).as_posix(): p.read_bytes()
                   for p in destination.rglob('*') if p.is_file()}
        self.assertEqual(set(self.before_bytes) <= set(revised), True)
        self.assertTrue(set(revised) - set(self.before_bytes))
        for relative, payload in self.before_bytes.items():
            if relative != 'project.json':
                self.assertEqual(revised[relative], payload)
        self.assertIn('example-shot.json', reopened['documents'])
        revised_path = result['shot_revision']['path']
        self.assertEqual(reopened['documents'][revised_path]['camera_overrides']['transform'], self.transform(9))
        self.assertEqual(reopened['documents']['second-shot.json']['camera_overrides'], {})
        for shot in ('example-shot', 'second-shot'):
            for frame in (0, 23):
                selector = revised_path if shot == 'example-shot' else 'second-shot'
                scene = 'example-scene' if shot == 'example-shot' else 'second-scene'
                evaluated = evaluate_scene(destination, scene, selector, frame)
                baseline = evaluate_scene(self.source, scene, shot, frame)
                matrices = camera_matrices(evaluated, dict(width=128, height=128))
                self.assertEqual(matrices['render']['width'], 128)
                self.assertFalse(evaluated['render_evaluated'])
                self.assertEqual(evaluated['frame']['numerator'], frame)
                self.assertEqual(evaluated['nodes']['mesh']['channels'],
                                 baseline['nodes']['mesh']['channels'])
                if shot == 'example-shot':
                    self.assertEqual(evaluated['nodes']['camera']['channels']['translation'], [9, 3, 5])
        changed_shot = reopened['documents'][revised_path]
        self.assertEqual(changed_shot['duration_frames'], 24)
        self.assertFalse(changed_shot.get('review', {}).get('status') == 'approved')
        self.assertEqual(result['shot_id'], 'example-shot')
        self.assertEqual(result['frames'], dict(start=0, end=24))
        original = load_project(self.source)
        self.assertEqual(original['inventory']['project.json']['sha256'], self.digest)
        self.assertEqual(evaluate_scene(self.source, 'example-scene', 'example-shot', 0)
                         ['nodes']['camera']['channels']['translation'], [0, 2, 4])

    def test_stale_invalid_altered_and_occupied_inputs_fail_closed(self):
        with self.assertRaises(RigError):
            self.revise(self.root / 'stale', digest='0' * 64)
        bad_transforms = (
            dict(translation=[0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1]),
            dict(translation=[0, 0, 0], rotation=[0, 0, 0, 0], scale=[1, 1, 1]),
            dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1], scale=[0, 1, 1]))
        for index, transform in enumerate(bad_transforms):
            with self.subTest(transform=transform), self.assertRaises(RigError):
                self.revise(self.root / ('invalid-' + str(index)), transform=transform)
        altered = self.root / 'altered'
        shutil.copytree(self.source, altered)
        with (altered / 'triangle.obj').open('ab') as stream:
            stream.write(b'changed')
        from director_camera_revision import revise_camera
        with self.assertRaises(RigError):
            revise_camera(altered, self.root / 'tampered-output', 'example-shot', self.digest, self.transform(9))
        occupied = self.root / 'occupied'
        occupied.mkdir()
        with self.assertRaises(OSError):
            self.revise(occupied)
        self.assertEqual(list(occupied.iterdir()), [])
        self.assertFalse((self.root / 'stale').exists())
        self.assertFalse((self.root / 'tampered-output').exists())


if __name__ == '__main__':
    unittest.main()
