"""Hand-derived D8 confluence regression on a heightfield."""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_terrain import Heightfield
from terrain_drainage import fill_depressions, d8_flow_accumulation


class DrainageConfluenceRegressionTest(unittest.TestCase):
    def test_two_tributaries_join_then_reach_one_boundary_outlet(self):
        # The north and south tributaries at (1, 2) and (3, 2) join at
        # (2, 2), then drain through (2, 1) to the boundary outlet (2, 0).
        # The eastern branch joins at (2, 3); every steepest choice is unique.
        heights = np.array([
            [100, 100, 100, 100, 100],
            [ 25,  23,  30, 100, 100],
            [  0,   5,  10,  20, 100],
            [ 26,  24,  31, 100, 100],
            [100, 100, 100, 100, 100],
        ], dtype=float)
        terrain = Heightfield(width=4, depth=4, resolution=5,
                              elevation=100, heights=heights)
        original = terrain.heights.copy()

        expected_downstream = np.array([
            [[-1, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1]],
            [[-1, -1], [ 2,  1], [ 2,  2], [ 2,  3], [-1, -1]],
            [[-1, -1], [ 2,  0], [ 2,  1], [ 2,  2], [-1, -1]],
            [[-1, -1], [ 2,  1], [ 2,  2], [ 2,  3], [-1, -1]],
            [[-1, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1]],
        ], dtype=np.int64)
        expected_counts = np.array([
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            # Outlet, connector, confluence, and eastern branch totals.
            [10, 9, 6, 3, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ], dtype=np.int64)
        filled, lake = fill_depressions(terrain)
        np.testing.assert_array_equal(filled, heights)
        self.assertFalse(lake.any())
        np.testing.assert_array_equal(terrain.heights, original)
        first_downstream, first_counts = d8_flow_accumulation(filled)
        np.testing.assert_array_equal(first_downstream, expected_downstream)
        np.testing.assert_array_equal(first_counts, expected_counts)

        filled_again, lake_again = fill_depressions(terrain)
        second_downstream, second_counts = d8_flow_accumulation(filled_again)
        np.testing.assert_array_equal(filled_again, filled)
        np.testing.assert_array_equal(lake_again, lake)
        np.testing.assert_array_equal(second_downstream, first_downstream)
        np.testing.assert_array_equal(second_counts, first_counts)
        np.testing.assert_array_equal(terrain.heights, original)


if __name__ == '__main__':
    unittest.main()
