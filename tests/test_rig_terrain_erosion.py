import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_terrain import Heightfield
from terrain_erosion import thermal_erosion


class ThermalErosionTests(unittest.TestCase):
    def terrain(self, heights, width=4, depth=4):
        return Heightfield(width=width, depth=depth, resolution=len(heights),
                           elevation=100, heights=heights)

    def test_mound_conserves_and_converges_repeatably(self):
        heights = np.zeros((5, 5)); heights[2, 2] = 8
        terrain = self.terrain(heights)
        first = thermal_erosion(terrain, 20, max_iterations=5000)
        second = thermal_erosion(terrain, 20, max_iterations=5000)
        np.testing.assert_array_equal(terrain.heights, heights)
        np.testing.assert_array_equal(first.heights, second.heights)
        np.testing.assert_allclose(first.delta, first.heights - heights)
        self.assertAlmostEqual(float(first.heights.sum()), float(heights.sum()), places=11)
        self.assertTrue(np.isfinite(first.heights).all())
        self.assertGreaterEqual(first.heights.min(), heights.min())
        self.assertLessEqual(first.heights.max(), heights.max())
        self.assertTrue(first.converged)
        checked = self.terrain(first.heights)
        self.assertAlmostEqual(first.residual_slope, checked._steepest())
        self.assertLessEqual(first.residual_slope, math.tan(math.radians(20)) + 1e-9)
        checked.max_slope = 20
        checked.mesh()

    def test_stable_plane_is_unchanged(self):
        heights = np.tile(np.arange(5) * .3, (5, 1))
        result = thermal_erosion(self.terrain(heights), 20, max_iterations=100)
        np.testing.assert_array_equal(result.heights, heights)
        np.testing.assert_array_equal(result.delta, np.zeros_like(heights))
        self.assertEqual(result.iterations, 0)
        self.assertTrue(result.converged)

    def test_unequal_spacing_and_triangle_slope(self):
        heights = np.zeros((5, 5)); heights[2, 2] = 5
        terrain = self.terrain(heights, width=8, depth=2)
        result = thermal_erosion(terrain, 25, max_iterations=5000)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.heights.sum(), heights.sum(), places=11)
        checked = self.terrain(result.heights, width=8, depth=2)
        self.assertAlmostEqual(result.residual_slope, checked._steepest())
        self.assertLessEqual(result.residual_slope, math.tan(math.radians(25)) + 1e-9)
        self.assertFalse(np.array_equal(result.heights, result.heights.T))

    def test_budget_exhaustion_and_validation(self):
        heights = np.zeros((5, 5)); heights[2, 2] = 8
        terrain = self.terrain(heights)
        result = thermal_erosion(terrain, 20, max_iterations=1)
        self.assertFalse(result.converged)
        self.assertEqual(result.iterations, 1)
        self.assertGreater(result.residual_slope, math.tan(math.radians(20)))
        self.assertAlmostEqual(result.heights.sum(), heights.sum())
        for kwargs in ({'talus_angle_deg': -1}, {'talus_angle_deg': 90},
                       {'talus_angle_deg': float('nan')},
                       {'talus_angle_deg': 20, 'max_iterations': -1},
                       {'talus_angle_deg': 20, 'max_iterations': 10001}):
            with self.assertRaises(ValueError):
                thermal_erosion(terrain, **kwargs)


if __name__ == '__main__':
    unittest.main()
