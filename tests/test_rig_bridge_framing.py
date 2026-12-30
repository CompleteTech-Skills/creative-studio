import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from asset_contracts import hash_object
from bridge_2d3d_framing import frame_camera
from profile_spec import validate_profile


class BridgeCameraFramingTests(unittest.TestCase):
    def setUp(self):
        self.profile = validate_profile({
            'schema_version': 1, 'id': 'camera-fixture',
            'layout': {'columns': 3, 'cell_width': 192, 'cell_height': 208},
            'states': [
                {'id': 'run', 'frames': 1, 'durations': [100], 'purpose': 'run'},
                {'id': 'idle', 'frames': 1, 'durations': [100], 'purpose': 'rest'},
                {'id': 'high-jump', 'frames': 1, 'durations': [100], 'purpose': 'jump'},
            ]})
        self.request = {
            'schema_version': 1, 'kind': 'bridge-3d-to-2d-spec',
            'source': {'kind': 'RigAsset', 'sha256': 'a' * 64, 'derived_from_3d': True},
            'profile_sha256': hash_object(self.profile),
            'clips': {'run': 'run', 'idle': 'idle', 'high-jump': 'jump'},
            'camera': {'azimuth_degrees': 37, 'elevation_degrees': 23},
            'margin': 0.1, 'supersample': 3, 'resampling': 'lanczos'}
        self.poses = [
            [(-1.2, 0, -0.3), (1.7, 1.4, 0.8), (0.4, 2.1, -0.9)],
            [(-0.4, 0, -0.2), (0.7, 1.6, 0.5)],
            [(-0.8, 0, -0.7), (0.9, 3.4, 0.6), (1.1, 2.8, -1.3)],
        ]

    def frame(self, *, width=None, height=None, poses=None, request=None):
        profile = copy.deepcopy(self.profile)
        if width is not None:
            profile['layout']['cell_width'] = width
        if height is not None:
            profile['layout']['cell_height'] = height
        profile['layout']['width'] = profile['layout']['columns'] * profile['layout']['cell_width']
        profile['layout']['height'] = len(profile['states']) * profile['layout']['cell_height']
        profile = validate_profile(profile)
        req = copy.deepcopy(self.request if request is None else request)
        req['profile_sha256'] = hash_object(profile)
        return frame_camera(req, profile, self.poses if poses is None else poses)

    def test_shared_camera_contains_asymmetric_poses_at_oblique_and_vertical_angles(self):
        for elevation in (23, 90):
            with self.subTest(elevation=elevation):
                req = copy.deepcopy(self.request)
                req['camera']['elevation_degrees'] = elevation
                for width, height in ((192, 208), (320, 160)):
                    result = self.frame(width=width, height=height, request=req)
                    self.assertEqual(result['cell_size'], (width, height))
                    self.assertEqual(result['viewport'], (0, 0, width, height))
                    matrix = result['world_to_camera']
                    axes = [row[:3] for row in matrix[:3]]
                    for i in range(3):
                        for j in range(3):
                            dot = sum(a * b for a, b in zip(axes[i], axes[j]))
                            self.assertAlmostEqual(dot, float(i == j), places=10)
                    determinant = (axes[0][0] * (axes[1][1] * axes[2][2] - axes[1][2] * axes[2][1])
                                   - axes[0][1] * (axes[1][0] * axes[2][2] - axes[1][2] * axes[2][0])
                                   + axes[0][2] * (axes[1][0] * axes[2][1] - axes[1][1] * axes[2][0]))
                    self.assertAlmostEqual(determinant, 1.0, places=10)
                    self.assertAlmostEqual(result['pixels_per_unit'], height / result['ortho_height'])
                    # Margin reserves the same fraction of each dimension on all edges.
                    for pose in self.poses:
                        for point in pose:
                            projected = [sum(matrix[row][i] * point[i] for i in range(3)) for row in (0, 1)]
                            px = result['anchor_px'][0] + projected[0] * result['pixels_per_unit']
                            py = result['anchor_px'][1] - projected[1] * result['pixels_per_unit']
                            self.assertGreaterEqual(px, width * req['margin'] - 1e-8)
                            self.assertLessEqual(px, width * (1 - req['margin']) + 1e-8)
                            self.assertGreaterEqual(py, height * req['margin'] - 1e-8)
                            self.assertLessEqual(py, height * (1 - req['margin']) + 1e-8)

    def test_pose_order_does_not_change_fixed_projection(self):
        original = self.frame()
        reordered = self.frame(poses=list(reversed(self.poses)))
        for key in ('world_to_camera', 'pixels_per_unit', 'anchor_px'):
            self.assertEqual(original[key], reordered[key])

    def test_supersampling_does_not_change_final_pixel_coordinates(self):
        original = self.frame()
        req = copy.deepcopy(self.request)
        req['supersample'] = 1
        changed = self.frame(request=req)
        for key in ('world_to_camera', 'pixels_per_unit', 'anchor_px', 'viewport'):
            self.assertEqual(original[key], changed[key])

    def test_rejects_degenerate_invalid_and_over_budget_inputs(self):
        for poses in ([], [[(0, 0, 0)]], [[(0, 0, float('nan'))]],
                      [[(True, 0, 0)]], [[(1_000_001, 0, 0)]],
                      [[], [(0, 0, 0)]]):
            with self.subTest(poses=poses), self.assertRaises(ValueError):
                self.frame(poses=poses)
        for mutate in (
            lambda req: req.update(margin=-0.1),
            lambda req: req.update(margin=0.5),
            lambda req: req['camera'].update(azimuth_degrees=361),
            lambda req: req['camera'].update(elevation_degrees=91),
            lambda req: req.update(supersample=5),
        ):
            req = copy.deepcopy(self.request)
            mutate(req)
            with self.subTest(request=req), self.assertRaises(ValueError):
                self.frame(request=req)
        with self.assertRaises(ValueError):
            self.frame(poses=[[(0, 0, 0)]] * 4097)


if __name__ == '__main__':
    unittest.main()
