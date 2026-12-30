"""Scene3D camera framing proposes bounded translations without scene edits."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from rig_errors import RigError
from scene3d_example import build_example, node
from scene3d_evaluate import camera_matrices, evaluate_scene, frame_camera
from camera3d_math import project


class CameraFramingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'project'
        self.bundle = build_example(self.root)
        self.scene = self.bundle['documents']['example-scene.json']
        self.shot = self.bundle['documents']['example-shot.json']

    def evaluated(self, *, sample_geometry=False):
        return evaluate_scene(self.bundle, 'example-scene', 'example-shot', 0,
                              sample_geometry=sample_geometry)

    def test_portrait_landscape_and_asymmetric_safe_margins_reproject_all_corners(self):
        evaluation = self.evaluated()
        original = deepcopy(self.bundle)
        for render in (dict(width=800, height=1200), dict(width=1600, height=900)):
            with self.subTest(raster=render):
                result = frame_camera(evaluation, render, ['mesh'],
                                      margins=dict(left=70, top=30, right=140, bottom=90))
                self.assertFalse(result['orientation_changed'])
                self.assertLessEqual(result['travel_m'], 10000)
                state = evaluation['nodes']['mesh']
                lo, hi = state['world_bounds']['minimum'], state['world_bounds']['maximum']
                matrices = camera_matrices(evaluation, render)
                world = np.asarray(result['world_matrix'])
                projection = np.asarray(matrices['projection_matrix'])
                pixels = [project([x, y, z], world, projection, render['width'], render['height'])['pixel']
                          for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
                self.assertTrue(all(70 - 1e-5 <= p[0] <= render['width'] - 140 + 1e-5 and
                                    30 - 1e-5 <= p[1] <= render['height'] - 90 + 1e-5 for p in pixels))
                self.assertEqual(self.bundle, original)

    def test_parented_camera_and_disjoint_group_targets(self):
        root = self.scene['nodes'][0]
        root['transform']['translation'] = [3, 1, -2]
        self.scene['nodes'].append(node('far-subject', 'group', 'root'))
        self.scene['nodes'][-1]['bounds'] = dict(minimum=[-1, -0.5, -1], maximum=[1, 0.5, 1])
        evaluation = self.evaluated()
        result = frame_camera(evaluation, dict(width=1024, height=576), ['mesh', 'far-subject'])
        self.assertLessEqual(result['travel_m'], 10000)
        self.assertFalse(result['orientation_changed'])
        self.assertEqual(result['transform']['rotation'], evaluation['nodes']['camera']['channels']['rotation'])
        self.assertTrue(all(v >= -1e-6 for v in result['margins'].values()))

    def test_orthographic_group_too_large_reports_infeasible(self):
        self.scene['nodes'][2]['camera']['projection'] = 'orthographic'
        self.scene['nodes'][2]['camera']['orthographic_height'] = 0.1
        self.scene['nodes'].append(node('wide-subject', 'group', 'root'))
        self.scene['nodes'][-1]['bounds'] = dict(minimum=[-100, -1, -1], maximum=[100, 1, 1])
        evaluation = self.evaluated()
        with self.assertRaises(RigError):
            frame_camera(evaluation, dict(width=640, height=480), ['mesh', 'wide-subject'])

    def test_travel_limit_rejects_required_translation(self):
        evaluation = self.evaluated()
        with self.assertRaises(RigError) as caught:
            frame_camera(evaluation, dict(width=640, height=480), ['mesh'], max_travel=0)
        self.assertEqual(caught.exception.report['code'], 'SCENE3D_FRAMING_INFEASIBLE')

    def test_sampled_deformation_uses_sampled_bounds_and_keeps_cheap_rejection(self):
        import hashlib
        from rig_test_helpers import fixture
        from scene3d_contracts import canonical_bytes
        rig = fixture(self.root, name='actor')
        for path in (self.root / 'actor').rglob('*'):
            if path.is_file():
                payload = path.read_bytes()
                self.bundle['inventory'][path.relative_to(self.root).as_posix()] = dict(
                    bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        asset = deepcopy(self.bundle['documents']['triangle.json'])
        def file(path):
            return dict(path=path, sha256=hashlib.sha256((self.root / path).read_bytes()).hexdigest())
        rig_ref = dict(kind='hatch-3d-rig', id=rig.manifest['id'],
                       version=rig.manifest['version'], **file('actor/rig.json'))
        bend = next(item for item in rig.manifest['animations'] if item['id'] == 'bend')
        clip_ref = dict(kind='hatch-3d-animation', id=bend['id'], version=bend['version'],
                        **file('actor/' + bend['path']))
        asset.update(id='actor-asset', asset_type='character', skeleton=rig_ref, animations=[clip_ref])
        self.bundle['documents']['actor-asset.json'] = asset
        asset_ref = dict(kind='scene3d-asset', id=asset['id'], version=asset['version'],
                         path='actor-asset.json', sha256=hashlib.sha256(canonical_bytes(asset)).hexdigest())
        character = node('actor', 'skinned_character', 'root')
        character['asset'] = asset_ref
        self.scene['nodes'].append(character)
        self.shot['bindings'].append(dict(target='actor', clip=clip_ref, start_frame=0,
                                           end_frame=24, speed=1, loop=False))
        cheap = self.evaluated()
        bind_bounds = cheap['nodes']['actor']['world_bounds']
        with self.assertRaises(RigError) as caught:
            frame_camera(cheap, dict(width=640, height=480), ['actor'])
        self.assertEqual(caught.exception.report['code'], 'SCENE3D_EVALUATION_GEOMETRY')
        sampled = evaluate_scene(self.bundle, 'example-scene', 'example-shot', 12,
                                 source_root=self.root, sample_geometry=True)
        self.assertTrue(sampled['native_geometry_sampled'])
        self.assertTrue(sampled['nodes']['actor']['native_bounds_evaluated'])
        self.assertNotEqual(sampled['nodes']['actor']['world_bounds'], bind_bounds)
        frame_camera(sampled, dict(width=640, height=480), ['actor'])


if __name__ == '__main__':
    unittest.main()
