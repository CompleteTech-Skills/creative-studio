"""Editor pose inspection stays bound to a verified native rig and pose."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from animation3d_poses import load_pose
from editor3d_rig_inspector import RigPoseInspector
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]
RIG_FILE = ROOT / 'examples/rig-3d/winged-creature/rig.json'
RIG_ROOT = RIG_FILE.parent


def rig_reference():
    payload = RIG_FILE.read_bytes()
    manifest = json.loads(payload)
    return {
        'owner': 'rig', 'id': manifest['id'], 'version': manifest['version'],
        'native_kind': 'Rig',
        'file': {'path': 'rig.json',
                 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload),
                 'media_type': 'application/json'},
    }


class RigPoseInspectorTests(unittest.TestCase):
    def open(self, pose=None):
        return RigPoseInspector.open(rig_reference(), RIG_ROOT, pose=pose)

    def test_verified_rig_has_stable_hierarchy_and_local_and_evaluated_transforms(self):
        inspector = self.open()
        first, second = inspector.snapshot(), inspector.snapshot()
        self.assertEqual(first['hierarchy'], second['hierarchy'])
        self.assertEqual(first['source_sha256'], second['source_sha256'])
        self.assertEqual(len(first['hierarchy']), len({b['id'] for b in first['hierarchy']}))
        for bone in first['hierarchy']:
            self.assertIn('parent', bone)
            self.assertIn('translation', bone['local'])
            self.assertEqual(len(bone['evaluated']), 4)
            self.assertTrue(all(len(row) == 4 for row in bone['evaluated']))

    def test_inspection_reports_mesh_scoped_morphs_and_disabled_controls(self):
        inspector = self.open()
        snapshot = inspector.snapshot()
        mesh_ids = [mesh['id'] for mesh in snapshot['meshes']]
        self.assertEqual(len(mesh_ids), len(set(mesh_ids)))
        names_to_meshes = {}
        for mesh in snapshot['meshes']:
            self.assertIsInstance(mesh['morphs'], list)
            for control in mesh['morphs']:
                self.assertIn('name', control)
                self.assertIn('enabled', control)
                names_to_meshes.setdefault(control['name'], set()).add(mesh['id'])
                if not control['enabled']:
                    self.assertTrue(control.get('reason'))
        self.assertTrue(any(len(meshes) > 1 for meshes in names_to_meshes.values()),
                        'Fixture should prove equal morph names stay scoped to different meshes.')
        self.assertTrue(any(not mesh['morphs'] for mesh in snapshot['meshes']),
                        'Meshes without morph channels should expose no inert morph controls.')
        # Exercise a native-supported constraint that pose authoring cannot
        # enforce as an editor control; it must be visibly disabled with a reason.
        bone_ids = {bone['id'] for bone in inspector.rig.skeleton['bones']}
        source_bone = next(iter(bone_ids))
        target_bone = next(bone for bone in bone_ids if bone != source_bone)
        inspector.rig.manifest['controllers']['constraints'].append({
            'id': 'editor-test-copy-rotation', 'bone': source_bone,
            'target': target_bone, 'type': 'copy-rotation'})
        snapshot = inspector.snapshot()
        unavailable = next(item for item in snapshot['constraints']
                           if item['id'] == 'editor-test-copy-rotation')
        self.assertFalse(unavailable['enabled'])
        self.assertTrue(unavailable['reason'])
        for control in snapshot['constraints']:
            self.assertIn('enabled', control)
            if not control['enabled']:
                self.assertTrue(control.get('reason'))
        shared_name, shared_meshes = next((name, meshes) for name, meshes in names_to_meshes.items()
                                          if len(meshes) > 1)
        target_mesh, other_mesh = sorted(shared_meshes)[:2]
        before = inspector.snapshot()
        edited = inspector.edit(morphs={target_mesh: {shared_name: 0.5}},
                                expected_source_sha256=before['source_sha256'],
                                expected_pose_sha256=before['pose_sha256'])
        values = {mesh['id']: {morph['name']: morph['value'] for morph in mesh['morphs']}
                  for mesh in edited['meshes']}
        self.assertEqual(values[target_mesh][shared_name], 0.5)
        self.assertNotEqual(values[other_mesh][shared_name], 0.5)

    def test_edits_reset_locks_and_save_reopen_keep_original_pose_and_rig(self):
        inspector = self.open()
        initial = inspector.snapshot()
        children = {bone['id']: [child['id'] for child in initial['hierarchy']
                                 if child['parent'] == bone['id']]
                    for bone in initial['hierarchy']}
        editable = next(b for b in initial['hierarchy']
                        if b['parent'] is not None and children[b['id']])
        from rig_skinning import evaluate_deformation
        before_vertices = {mesh_id: result['positions'].copy()
                           for mesh_id, result in evaluate_deformation(inspector.rig, inspector.pose).items()}
        moved = inspector.edit(
            bones={editable['id']: {'translation': [0.0, 0.1, 0.0]}},
            expected_source_sha256=initial['source_sha256'],
            expected_pose_sha256=initial['pose_sha256'])
        self.assertNotEqual(moved['pose_sha256'], initial['pose_sha256'])
        locked = inspector.reset(locked_bones=[editable['id']],
                                 expected_source_sha256=moved['source_sha256'],
                                 expected_pose_sha256=moved['pose_sha256'])
        self.assertEqual(locked['pose_sha256'], moved['pose_sha256'])
        moved_by_id = {bone['id']: bone for bone in moved['hierarchy']}
        initial_by_id = {bone['id']: bone for bone in initial['hierarchy']}
        self.assertNotEqual(moved_by_id[editable['id']]['evaluated'],
                            initial_by_id[editable['id']]['evaluated'])
        child_id = children[editable['id']][0]
        self.assertNotEqual(moved_by_id[child_id]['evaluated'],
                            initial_by_id[child_id]['evaluated'])
        with self.assertRaises(RigError):
            inspector.save(RIG_ROOT / 'accidental-overwrite.json',
                           expected_source_sha256=locked['source_sha256'],
                           expected_pose_sha256=locked['pose_sha256'])
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'edited-pose.json'
            inspector.save(target, expected_source_sha256=locked['source_sha256'],
                           expected_pose_sha256=locked['pose_sha256'])
            self.assertTrue(target.is_file())
            saved = load_pose(inspector.rig, target)
            reopened = self.open(target)
            after_vertices = {mesh_id: result['positions']
                              for mesh_id, result in evaluate_deformation(reopened.rig, reopened.pose).items()}
            self.assertEqual(saved['id'], 'neutral')
            self.assertEqual(saved['bones'][editable['id']]['translation'], [0.0, 0.1, 0.0])
            self.assertTrue(any(not np.allclose(before_vertices[key], after_vertices[key])
                                for key in before_vertices))
        self.assertEqual(inspector.snapshot()['source_sha256'], initial['source_sha256'])

    def test_stale_source_and_pose_identities_are_rejected_before_change(self):
        inspector = self.open()
        snapshot = inspector.snapshot()
        bone = next(b for b in snapshot['hierarchy'] if b['parent'] is not None)
        for kwargs in (
            {'expected_source_sha256': '0' * 64, 'expected_pose_sha256': snapshot['pose_sha256']},
            {'expected_source_sha256': snapshot['source_sha256'], 'expected_pose_sha256': '0' * 64},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(RigError):
                inspector.edit(bones={bone['id']: {'translation': [0, .1, 0]}}, **kwargs)
            self.assertEqual(inspector.snapshot()['pose_sha256'], snapshot['pose_sha256'])

    def test_unapproved_or_unavailable_mirror_fails_without_changing_pose(self):
        inspector = self.open()
        snapshot = inspector.snapshot()
        with self.assertRaises(RigError):
            inspector.mirror(approved=False, expected_source_sha256=snapshot['source_sha256'],
                             expected_pose_sha256=snapshot['pose_sha256'])
        self.assertEqual(inspector.snapshot()['pose_sha256'], snapshot['pose_sha256'])
        with self.assertRaises(RigError):
            inspector.mirror(approved=True, mapping={'root': 'unknown'},
                             expected_source_sha256=snapshot['source_sha256'],
                             expected_pose_sha256=snapshot['pose_sha256'])
        self.assertEqual(inspector.snapshot()['pose_sha256'], snapshot['pose_sha256'])

    def test_stale_native_reference_fails_before_rig_load(self):
        reference = rig_reference()
        reference['file']['sha256'] = '0' * 64
        with self.assertRaises(RigError):
            RigPoseInspector.open(reference, RIG_ROOT)


if __name__ == '__main__':
    unittest.main()
