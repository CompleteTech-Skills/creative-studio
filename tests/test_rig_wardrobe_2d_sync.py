import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from wardrobe_2d_sync import frame_wardrobe


class WardrobeFramingTests(unittest.TestCase):
    def test_equipment_fits_with_fixed_ground_origin(self):
        body = [(-.4, 0, -.25), (.4, 1.8, .25)]
        hat = [(-.3, 1.8, -.3), (.2, 3.4, .2)]
        prop = [(2.8, 1.0, -.3), (3.1, 1.2, .3)]
        poses = [body + hat, body + prop]
        for directions in (4, 8):
            result = frame_wardrobe(poses, ground_origin_px=(71, 172), border=7,
                                    width=192, height=208, directions=directions)
            reversed_result = frame_wardrobe([list(reversed(p)) for p in reversed(poses)],
                                             ground_origin_px=(71, 172), border=7,
                                             width=192, height=208, directions=directions)
            self.assertEqual(result, reversed_result)
            self.assertEqual(len(result['views']), directions)
            scale = result['pixels_per_unit']
            self.assertGreater(scale, 0)
            self.assertAlmostEqual(result['ortho_height'] * scale, 208)
            for view in result['views']:
                matrix = view['world_to_camera']
                def project(p):
                    x = sum(matrix[0][i] * p[i] for i in range(3)) + matrix[0][3]
                    y = sum(matrix[1][i] * p[i] for i in range(3)) + matrix[1][3]
                    return 96 + x * scale, 104 - y * scale
                self.assertEqual(view['anchor_px'], (71, 172))
                for actual, expected in zip(project((0, 0, 0)), (71, 172)):
                    self.assertAlmostEqual(actual, expected)
                for pose in poses:
                    for point in pose:
                        x, y = project(point)
                        self.assertGreaterEqual(x, 7 - 1e-9)
                        self.assertLessEqual(x, 185 + 1e-9)
                        self.assertGreaterEqual(y, 7 - 1e-9)
                        self.assertLessEqual(y, 201 + 1e-9)
            self.assertLess(scale, frame_wardrobe([body], ground_origin_px=(71, 172),
                                                 border=7, width=192, height=208,
                                                 directions=directions)['pixels_per_unit'])

    def test_known_anchor_limited_scale_and_basis(self):
        result = frame_wardrobe([[(0, 0, 0), (0.5, 4, 0)]],
                                ground_origin_px=(60, 180), border=10,
                                width=192, height=208, directions=4, elevation_deg=0)
        # The hat reaches y=4: its distance to the top inset is 170 pixels.
        self.assertAlmostEqual(result['pixels_per_unit'], 42.5)
        north = result['views'][0]['world_to_camera']
        self.assertEqual(north[0][:3], (1, 0, 0))
        self.assertEqual(north[1][:3], (0, 1, 0))
        self.assertAlmostEqual(104 - (4 + north[1][3]) * 42.5, 10)

    def test_rejects_bad_inputs_and_bounds_aggregate(self):
        good = [[(0, 0, 0), (1, 1, 1)]]
        for origin, border in [((0, 100), 0), ((7, 100), 7), ((100, 201), 7),
                               ((math.nan, 100), 0), ((100, math.inf), 0),
                               ((True, 100), 0), ((100,), 0), ((100, 100), -1),
                               ((100, 100), math.nan), ((100, 100), 104)]:
            with self.subTest(origin=origin, border=border), self.assertRaises(ValueError):
                frame_wardrobe(good, ground_origin_px=origin, border=border, width=192, height=208)
        for poses in ([], [[]], [[(0, float('nan'), 0)]], [[(0, 0, float('inf'))]],
                      [[(0, 0, 0)]], [[(0, 0, 0)], [(1, 0, 0)]]):
            with self.subTest(poses=poses):
                if len(poses) == 2:
                    with patch('bridge_2d3d_turntable.MAX_VERTEX_SAMPLES', 1), self.assertRaises(ValueError):
                        frame_wardrobe(poses, ground_origin_px=(50, 50), width=100, height=100)
                else:
                    with self.assertRaises(ValueError):
                        frame_wardrobe(poses, ground_origin_px=(50, 50), width=100, height=100)


if __name__ == '__main__':
    unittest.main()
