import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_terrain import Heightfield
from terrain_erosion import hydraulic_erosion, thermal_erosion
from terrain_hydrology_contracts import validate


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


class HydraulicErosionTests(unittest.TestCase):
    def terrain(self, heights, width=4, depth=4):
        return Heightfield(width=width, depth=depth, resolution=len(heights),
                           elevation=100, heights=heights)

    def settings(self, resolution, droplets=100, seed=7, **overrides):
        values = {
            'schema_version': 1, 'kind': 'terrain-erosion-spec',
            'grid_width': resolution, 'grid_height': resolution,
            'droplet_count': droplets, 'inertia': .15,
            'sediment_capacity': 2.0, 'erode_speed': .3,
            'deposit_speed': .3, 'evaporation': .08,
            'talus_angle_deg': 35, 'seed': seed,
        }
        values.update(overrides)
        return validate(values)

    def assert_result_contract(self, result, original):
        self.assertEqual(result.heights.dtype, np.float32)
        self.assertEqual(result.delta.dtype, np.float32)
        self.assertEqual(result.flow_wear.dtype, np.float32)
        self.assertEqual(result.heights.shape, original.shape)
        self.assertEqual(result.delta.shape, original.shape)
        self.assertEqual(result.flow_wear.shape, original.shape)
        self.assertTrue(np.isfinite(result.heights).all())
        self.assertTrue(np.isfinite(result.delta).all())
        self.assertTrue(np.isfinite(result.flow_wear).all())
        np.testing.assert_allclose(result.delta, result.heights - original, atol=1e-6)
        self.assertGreaterEqual(float(result.flow_wear.min()), 0)

    def test_slope_and_unequal_spacing_use_physical_gradient(self):
        heights = np.tile(np.linspace(0, 6, 9), (9, 1))
        original = heights.copy()
        terrain = self.terrain(heights, width=16, depth=4)
        result = hydraulic_erosion(terrain, self.settings(9, droplets=80, seed=3))
        self.assert_result_contract(result, original)
        self.assertLess(abs(float(result.delta.sum(dtype=np.float64))), 1e-3)
        np.testing.assert_array_equal(terrain.heights, original)
        self.assertTrue(result.converged)
        checked = self.terrain(result.heights, width=16, depth=4)
        self.assertLessEqual(checked._steepest(), math.tan(math.radians(35)) + 1e-6)

    def test_downhill_ramp_produces_wear(self):
        heights = np.tile(np.linspace(0, 6, 9), (9, 1))
        result = hydraulic_erosion(self.terrain(heights),
                                   self.settings(9, droplets=1, seed=3, inertia=0,
                                                 deposit_speed=0))
        self.assertGreater(float(result.flow_wear[:, 1:-1].sum()), 0)

    def test_basin_accumulates_wear_and_accounts_for_sediment(self):
        axis = np.linspace(-1, 1, 17)
        x, z = np.meshgrid(axis, axis)
        heights = (x * x + z * z) * 8
        result = hydraulic_erosion(self.terrain(heights),
                                   self.settings(17, droplets=600, seed=11))
        self.assert_result_contract(result, heights)
        self.assertLess(abs(float(result.delta.sum(dtype=np.float64))), 1e-3)
        self.assertGreater(float(result.flow_wear.sum()), 0)
        self.assertGreater(float(np.abs(result.delta).sum()), 0)
        self.assertTrue(result.converged)

    def test_zero_droplets_still_runs_thermal_stabilization(self):
        heights = np.zeros((7, 7)); heights[3, 3] = 5
        original = heights.copy()
        result = hydraulic_erosion(self.terrain(heights), self.settings(7, droplets=0))
        self.assert_result_contract(result, original)
        self.assertTrue(result.converged)
        self.assertEqual(float(result.flow_wear.sum()), 0)
        self.assertGreater(float(np.abs(result.delta).sum()), 0)
        self.assertLessEqual(self.terrain(result.heights)._steepest(),
                             math.tan(math.radians(35)) + 1e-6)

    def test_seed_repeatability_and_variation(self):
        heights = np.zeros((11, 11)); heights[3:8, 3:8] = 4
        terrain = self.terrain(heights)
        first = hydraulic_erosion(terrain, self.settings(11, droplets=250, seed=19))
        repeated = hydraulic_erosion(terrain, self.settings(11, droplets=250, seed=19))
        other = hydraulic_erosion(terrain, self.settings(11, droplets=250, seed=20))
        np.testing.assert_array_equal(first.heights, repeated.heights)
        np.testing.assert_array_equal(first.delta, repeated.delta)
        np.testing.assert_array_equal(first.flow_wear, repeated.flow_wear)
        self.assertFalse(np.array_equal(first.heights, other.heights))

    def test_invalid_dimensions_and_exhausted_work_are_rejected(self):
        terrain = self.terrain(np.zeros((5, 5)))
        with self.assertRaises(ValueError):
            hydraulic_erosion(terrain, self.settings(6))
        with self.assertRaises(ValueError):
            hydraulic_erosion(terrain, self.settings(5, droplets=10_000_000))


if __name__ == '__main__':
    unittest.main()
