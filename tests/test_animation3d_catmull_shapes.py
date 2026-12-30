from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import animation3d_math as animation_math
from rig_errors import RigError


class CatmullRomShapeTests(unittest.TestCase):
    def test_scalar_and_three_dimensional_curves_match_literal_values(self):
        self.assertAlmostEqual(
            animation_math.catmull_rom(-2, 1, 5, 3, 0.5), 3.3125,
        )
        np.testing.assert_allclose(
            animation_math.catmull_rom(
                [1, -2, 4], [2, 1, -1], [6, 3, 2], [5, -1, 8], 0.5,
            ),
            [4.125, 2.4375, -0.1875],
            rtol=0,
            atol=0,
        )

    def test_every_point_position_rejects_broadcastable_shape_mismatches(self):
        points = ([1, -2, 4], [2, 1, -1], [6, 3, 2], [5, -1, 8])
        for index in range(4):
            malformed = list(points)
            malformed[index] = 7
            with self.subTest(point=index):
                with self.assertRaises(RigError) as caught:
                    animation_math.catmull_rom(*malformed, 0.5)
                self.assertEqual(caught.exception.report['code'], 'ANIMATION_CURVE')

    def test_every_point_position_rejects_nonbroadcastable_shape_mismatches(self):
        points = ([1, -2, 4], [2, 1, -1], [6, 3, 2], [5, -1, 8])
        for index in range(4):
            malformed = list(points)
            malformed[index] = [7, 8]
            with self.subTest(point=index):
                with self.assertRaises(RigError) as caught:
                    animation_math.catmull_rom(*malformed, 0.5)
                self.assertEqual(caught.exception.report['code'], 'ANIMATION_CURVE')

    def test_nonfinite_point_is_rejected(self):
        with self.assertRaises(RigError):
            animation_math.catmull_rom([1, 0, 0], [2, 1, 0], [3, 2, 0], [4, np.inf, 0], 0.5)


if __name__ == '__main__':
    unittest.main()
