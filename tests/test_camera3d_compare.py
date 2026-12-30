"""Local numerical contract for side-by-side Scene3D camera framing."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from camera3d_math import project
from scene3d_example import build_example, node
from scene3d_evaluate import camera_matrices, evaluate_scene
from camera3d_compare import compare_cameras


class Camera3DCompareTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'project'
        self.bundle = build_example(self.root)
        self.scene = self.bundle['documents']['example-scene.json']
        self.shot = self.bundle['documents']['example-shot.json']

    def add_camera(self, identifier, parent, translation, fov):
        camera = node(identifier, 'camera', parent)
        camera['transform']['translation'] = translation
        camera['camera'] = dict(projection='perspective', near=.1, far=100,
                                vertical_fov=fov, orthographic_height=4)
        self.scene['nodes'].append(camera)
        self.scene['cameras'].append(identifier)

    def compare(self, cameras=('camera', 'camera-wide'), targets=('mesh',)):
        return compare_cameras(self.bundle, 'example-scene', 'example-shot', 0,
                               list(cameras), list(targets), {'width': 640, 'height': 480},
                               source_root=self.root)

    def test_numeric_overlay_positions_match_independent_camera_projection(self):
        # A translated, parented second camera with distinct optics must get its
        # own evaluated world matrix and projection, while scene state is shared.
        self.scene['nodes'].append(node('camera-rig', 'group', 'root'))
        self.scene['nodes'][-1]['transform']['translation'] = [1, 0, 0]
        self.add_camera('camera-wide', 'camera-rig', [-1, 2, 4], 1.1)
        self.shot['camera_overrides']['camera'] = deepcopy(self.scene['nodes'][2]['camera'])
        self.shot['camera_overrides']['camera']['vertical_fov'] = .55
        before = deepcopy(self.bundle)
        result = self.compare()
        evaluation = evaluate_scene(self.bundle, 'example-scene', 'example-shot', 0)

        self.assertEqual(self.bundle, before)
        self.assertEqual(set(result['measurements']), {'camera', 'camera-wide'})
        for camera_id in ('camera', 'camera-wide'):
            matrices = camera_matrices({**evaluation, 'camera': camera_id},
                                       {'width': 640, 'height': 480})
            corners = evaluation['nodes']['mesh']['world_bounds']
            points = [[x, y, z]
                      for x in (corners['minimum'][0], corners['maximum'][0])
                      for y in (corners['minimum'][1], corners['maximum'][1])
                      for z in (corners['minimum'][2], corners['maximum'][2])]
            expected = [project(point, matrices['world_matrix'], matrices['projection_matrix'],
                                640, 480)['pixel'] for point in points]
            measured = result['measurements'][camera_id]['targets']['mesh']['projected_pixels']
            self.assertEqual(len(measured), len(expected))
            for actual, reference in zip(measured, expected):
                np.testing.assert_allclose(actual, reference, atol=1e-7)
        self.assertIn('camera', result['sheet_svg'])
        self.assertIn('camera-wide', result['sheet_svg'])
        self.assertIn('approximate', result['sheet_svg'].lower())

    def test_near_plane_crossing_and_target_behind_lens_are_reported(self):
        # The box straddles the near clip plane in camera-local depth.
        self.scene['nodes'][1]['transform']['translation'] = [0, 2, 3.8]
        result = self.compare(cameras=('camera',), targets=('mesh',))
        target = result['measurements']['camera']['targets']['mesh']
        self.assertTrue(target['clipped'])
        self.assertTrue(target['near_plane_crossing'])

        self.scene['nodes'][1]['transform']['translation'] = [0, 2, 8]
        behind = self.compare(cameras=('camera',), targets=('mesh',))
        target = behind['measurements']['camera']['targets']['mesh']
        self.assertTrue(target['offscreen'])
        self.assertTrue(target['behind_lens'])

    def test_missing_geometry_is_explicit(self):
        self.scene['nodes'][1]['type'] = 'group'
        self.scene['nodes'][1].pop('asset')
        self.scene['nodes'][1]['bounds'] = None
        result = self.compare(cameras=('camera',), targets=('mesh',))
        target = result['measurements']['camera']['targets']['mesh']
        self.assertEqual(target['status'], 'missing_geometry')
        self.assertEqual(target['projected_pixels'], [])

    def test_invalid_frame_and_duplicate_camera_are_rejected(self):
        with self.assertRaises(Exception):
            compare_cameras(self.bundle, 'example-scene', 'example-shot', 24,
                            ['camera'], ['mesh'], {'width': 640, 'height': 480},
                            source_root=self.root)
        with self.assertRaises(Exception):
            self.compare(cameras=('camera', 'camera'))


if __name__ == '__main__':
    unittest.main()
