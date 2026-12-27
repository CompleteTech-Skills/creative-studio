"""Receiver-plane splatting and flux accounting tests."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from optics_diagnostics import caustic_map


class CausticMapTests(unittest.TestCase):
    def bake(self, origins, directions, weights, **kwargs):
        return caustic_map(origins, directions, weights, plane_origin=(0, 0, 0),
                           axis_u=(1, 0, 0), axis_v=(0, 1, 0),
                           bounds=(0, 2, 0, 1), resolution=(4, 2), **kwargs)

    def test_misses_and_unequal_weights(self):
        result = self.bake([(0.5, .25, 1)] * 3 + [(3, .5, 1)],
                           [(0, 0, -1), (1, 0, 0), (0, 0, 1), (0, 0, -1)],
                           [2, 3, 5, 7])
        self.assertEqual(result['missed_flux'], {'parallel': 3, 'backward': 5, 'outside': 7})
        self.assertEqual(result['hit_flux'], 2)
        self.assertAlmostEqual(sum(map(sum, result['intensity'])) * .25, 2)
        self.assertEqual(result['intensity'][0][:2], [4, 4])

    def test_focusing_bundle_conserves_flux(self):
        origins = [(i / 10, j / 10, 1) for i in range(11) for j in range(11)]
        directions = [(1-x, .5-y, -1) for x, y, _ in origins]
        weights = [i / 37 for i in range(len(origins))]
        result = self.bake(origins, directions, weights)
        grid = result['intensity']
        self.assertTrue(all(math.isfinite(x) and x >= 0 for row in grid for x in row))
        self.assertAlmostEqual(sum(map(sum, grid)) * .25, sum(weights), places=10)
        self.assertEqual(sum(x > 0 for row in grid for x in row), 4)

    def test_wrapped_seam_splits_energy(self):
        result = self.bake([(0, .25, 1), (2, .25, 1)], [(0, 0, -1)] * 2,
                           [1, 3], wrap=True)
        self.assertEqual(result['intensity'][0], [8, 0, 0, 8])
        self.assertAlmostEqual(sum(map(sum, result['intensity'])) * .25, 4)
        self.assertEqual(result['hit_flux'], 4)

    def test_edges_conserve_and_outside_is_missed(self):
        result = self.bake([(0, 0, 1), (2, 1, 1), (2.01, 0, 1)],
                           [(0, 0, -1)] * 3, [1, 2, 3])
        self.assertAlmostEqual(sum(map(sum, result['intensity'])) * .25, 3)
        self.assertEqual(result['missed_flux']['outside'], 3)

    def test_rotated_plane_and_sample_bound(self):
        result = caustic_map([(1, .5, .25)], [(-1, 0, 0)], [2],
                             plane_origin=(0, 0, 0), axis_u=(0, 1, 0),
                             axis_v=(0, 0, 1), bounds=(0, 2, 0, 1),
                             resolution=(4, 2))
        self.assertEqual(result['intensity'][0][:2], [4, 4])
        with self.assertRaises(ValueError):
            self.bake(range(1_000_001), range(1_000_001), range(1_000_001))

    def test_invalid_inputs_and_limits(self):
        for args, kwargs in [(([(0, 0, 1)], [], [1]), {}),
                             (([(0, 0, 1)], [(0, 0, 0)], [1]), {}),
                             (([(0, 0, 1)], [(0, 0, -1)], [-1]), {}),
                             (([(0, 0, 1)], [(0, 0, -1)], [float('nan')]), {}),
                             (([], [], []), {'wrap': 1})]:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError):
                self.bake(*args, **kwargs)
        with self.assertRaises(ValueError):
            caustic_map([], [], [], plane_origin=(0, 0, 0), axis_u=(1, 0, 0),
                         axis_v=(1, 0, 0), bounds=(0, 1, 0, 1), resolution=(2, 2))
        with self.assertRaises(ValueError):
            caustic_map([], [], [], plane_origin=(0, 0, 0), axis_u=(1, 0, 0),
                         axis_v=(0, 1, 0), bounds=(0, 1, 0, 1), resolution=(100000, 2))


if __name__ == '__main__':
    unittest.main()
