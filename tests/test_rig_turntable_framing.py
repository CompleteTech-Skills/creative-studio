import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bridge_2d3d_turntable import frame_turntable


class TurntableFramingTests(unittest.TestCase):
    def test_moving_asymmetric_geometry_fits_every_view(self):
        poses = [
            [(-1, 0, -.4), (1.4, 2, .2), (.2, 1, 1.1)],
            [(-.6, 0, .8), (2.3, 4.5, -.3), (.1, 1.1, -1.5)],
        ]
        for directions in (4, 8):
            result = frame_turntable(poses, directions=directions, elevation_deg=30, width=180, height=120)
            self.assertEqual(len(result['views']), directions)
            anchors = []
            for view in result['views']:
                matrix = view['world_to_camera']
                def project(point):
                    local = [sum(row[i] * point[i] for i in range(3)) + row[3] for row in matrix[:2]]
                    return (90 + local[0] * result['pixels_per_unit'], 60 - local[1] * result['pixels_per_unit'])
                anchor = project((0, 0, 0))
                anchors.append(anchor)
                for a, b in zip(anchor, view['anchor_px']):
                    self.assertAlmostEqual(a, b)
                for pose in poses:
                    for point in pose:
                        x, y = project(point)
                        self.assertGreaterEqual(x, -1e-9)
                        self.assertLessEqual(x, 180 + 1e-9)
                        self.assertGreaterEqual(y, -1e-9)
                        self.assertLessEqual(y, 120 + 1e-9)
            self.assertLess(max(math.dist(anchors[0], p) for p in anchors), 1e-8)
            without_limb = frame_turntable([poses[0]], directions=directions, elevation_deg=30, width=180, height=120)
            self.assertLess(result['pixels_per_unit'], without_limb['pixels_per_unit'])
            self.assertAlmostEqual(result['ortho_height'] * result['pixels_per_unit'], 120)

    def test_basis_and_known_projection(self):
        result = frame_turntable([[(-1, 0, 0), (1, 2, 0)]], directions=4, elevation_deg=0, width=100, height=200)
        view = result['views'][0]
        self.assertEqual(view['direction'], 'N')
        self.assertEqual(view['anchor_px'], (50, 150))
        self.assertAlmostEqual(result['pixels_per_unit'], 50)
        self.assertEqual(view['world_to_camera'][0][:3], (1, 0, 0))
        self.assertEqual(view['world_to_camera'][1][:3], (0, 1, 0))

    def test_evaluated_skin_positions(self):
        import numpy as np
        from rig_skinning import evaluate_deformation
        from test_rig_skinning import bound_fixture

        positions = evaluate_deformation(bound_fixture())['strip']['positions']
        self.assertEqual(positions.dtype, np.float64)
        self.assertEqual(frame_turntable([positions]), frame_turntable([positions.tolist()]))
        for value in (np.bool_(True), np.float64('inf'), np.float64(1_000_001)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                frame_turntable([[(value, 0, 0), (1, 1, 1)]])

    def test_top_down_ignores_height(self):
        with self.assertRaisesRegex(ValueError, 'zero extent'):
            frame_turntable([[(0, 0, 0), (0, 1, 0)]], elevation_deg=90)
        result = frame_turntable([[(1, 0, 0), (1, 100, 0)]], elevation_deg=90)
        for view in result['views']:
            up = view['world_to_camera'][1]
            self.assertEqual(up[1], 0.0)
            self.assertEqual(up[0] + up[3], up[0] + 100 * up[1] + up[3])

    def test_invalid_inputs(self):
        pose = [[(0, 0, 0), (1, 1, 1)]]
        for kwargs in ({'width': 0}, {'height': -1}, {'width': True}, {'width': 1.5},
                       {'directions': 6}, {'directions': True}, {'elevation_deg': float('nan')},
                       {'elevation_deg': 91}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                frame_turntable(pose, **kwargs)
        for bad in ([], [[]], [[(0, 0)]], [[(0, float('inf'), 0)]], [[(True, 0, 0)]], [[(0, 0, 0)]], [[(5e-324, 0, 0)]]):
            with self.subTest(poses=bad), self.assertRaises(ValueError):
                frame_turntable(bad)


if __name__ == '__main__':
    unittest.main()
