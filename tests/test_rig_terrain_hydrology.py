"""Offline drainage behavior on scene3d heightfields."""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_terrain import Heightfield
from terrain_drainage import fill_depressions, d8_flow_accumulation


class DrainageTest(unittest.TestCase):
    def terrain(self, heights, width=4, depth=4):
        return Heightfield(width=width, depth=depth, resolution=len(heights),
                           elevation=100, heights=heights)

    def check_paths(self, filled, downstream, accumulation):
        rows, cols = filled.shape
        outlets = 0
        for z in range(rows):
            for x in range(cols):
                seen = set()
                pos = (z, x)
                while tuple(downstream[pos]) != (-1, -1):
                    self.assertNotIn(pos, seen)
                    seen.add(pos)
                    target = tuple(downstream[pos])
                    self.assertLessEqual(max(abs(target[0]-pos[0]), abs(target[1]-pos[1])), 1)
                    self.assertLessEqual(filled[target], filled[pos])
                    pos = target
                self.assertTrue(pos[0] in (0, rows-1) or pos[1] in (0, cols-1))
                if (z, x) == pos:
                    outlets += accumulation[pos]
        self.assertEqual(outlets, rows * cols)

    def route(self, terrain):
        original = terrain.heights.copy()
        filled, lake = fill_depressions(terrain)
        self.assertTrue(np.array_equal(terrain.heights, original))
        self.assertTrue(np.array_equal(lake, filled-original))
        step_x = terrain.width / (terrain.resolution-1)
        step_z = terrain.depth / (terrain.resolution-1)
        downstream, accumulation = d8_flow_accumulation(filled, dx=step_x, dz=step_z)
        self.check_paths(filled, downstream, accumulation)
        return filled, lake, downstream, accumulation

    def test_crater_spills_at_lowest_rim(self):
        heights = np.array([[9,9,9,9,9], [9,5,5,5,9], [9,5,0,5,3],
                            [9,5,5,5,9], [9,9,9,9,9]])
        filled, lake, _, _ = self.route(self.terrain(heights))
        self.assertEqual(filled[2,2], 5)
        self.assertEqual(lake[2,2], 5)
        self.assertEqual(np.count_nonzero(lake), 1)

    def test_flat_is_deterministic_and_reaches_boundary(self):
        terrain = self.terrain(np.zeros((7,7)))
        first = self.route(terrain)
        second = self.route(terrain)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(first[1].any())

    def test_multiple_outlets(self):
        h = [[0,4,4,4,0], [4,3,3,3,4], [4,3,4,3,4],
             [4,3,3,3,4], [0,4,4,4,0]]
        _, _, _, counts = self.route(self.terrain(h))
        self.assertTrue(all(counts[p] > 1 for p in [(0,0), (0,4), (4,0), (4,4)]))

    def test_unequal_spacing_selects_physical_steepest_slope(self):
        # The larger x drop is shallower because x cells are much wider.
        h = [[10,8,6,4,2], [9,7,5,3,1], [8,6,4,2,0],
             [7,5,3,1,-1], [6,4,2,0,-2]]
        _, _, downstream, _ = self.route(self.terrain(h, width=40, depth=4))
        self.assertEqual(tuple(downstream[2,2]), (3,2))
        self.assertGreater(1, 2/math.hypot(10,1))


if __name__ == '__main__':
    unittest.main()
