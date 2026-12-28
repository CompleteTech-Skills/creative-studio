"""Offline reference placements on real Scene3D heightfields."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_terrain import Heightfield
from geonodes_presets_scatter import poisson_scatter


class ScatterTests(unittest.TestCase):
    def setUp(self):
        # Left triangle is flat, right triangle rises at 45 degrees.
        self.terrain = Heightfield(width=10, depth=10, resolution=3, elevation=5,
                                   heights=[[0, 0, 5]] * 3)

    def test_spacing_masks_seed_and_coordinates(self):
        kwargs = dict(total=20, spacing=.4, seed=17, max_instances=30,
                      slope_range=(40, 50), altitude_range=(1, 4),
                      scale_range=(.5, 1.5), spin_range=(-1, 2), max_attempts=2000)
        result = poisson_scatter(self.terrain, **kwargs)
        self.assertEqual(result, poisson_scatter(self.terrain, **kwargs))
        self.assertNotEqual(result, poisson_scatter(self.terrain, **dict(kwargs, seed=18)))
        self.assertEqual(len(result), 20)
        for i, p in enumerate(result):
            x, y, z = p['position']
            sample = self.terrain.sample(x, z)
            self.assertEqual(y, sample['height'])
            self.assertEqual(p['normal'], sample['normal'])
            self.assertTrue(40 <= sample['slope'] <= 50)
            self.assertTrue(1 <= y <= 4)
            self.assertTrue(.5 <= p['scale'] <= 1.5)
            self.assertTrue(-1 <= p['spin'] <= 2)
            self.assertEqual(p['blender_position'], [x, -z, y])
            self.assertEqual(p['blender_normal'], [p['normal'][0], -p['normal'][2], p['normal'][1]])
            for other in result[:i]:
                self.assertGreaterEqual(math.hypot(x-other['position'][0], z-other['position'][2]), .4-1e-12)

    def test_slope_rounding_on_unit_ramp(self):
        ramp = Heightfield(width=1, depth=1, resolution=2, elevation=1,
                           heights=[[0, 1], [0, 1]])
        for bounds in [(0, 45), (45, 45), (45 + 5e-10, 90)]:
            with self.subTest(bounds=bounds):
                self.assertEqual(len(poisson_scatter(ramp, slope_range=bounds, max_attempts=1)), 1)
        for bounds in [(0, 45 - 2e-9), (45 + 2e-9, 90)]:
            with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, 'found 0 of 1'):
                poisson_scatter(ramp, slope_range=bounds, max_attempts=1)

    def test_inclusive_slope_and_altitude_boundaries(self):
        opts = dict(total=1, spacing=.1, seed=7, max_attempts=1000)
        self.assertEqual(len(poisson_scatter(self.terrain, slope_range=(45, 45), **opts)), 1)
        flat = Heightfield(width=4, depth=4, resolution=2, elevation=1, heights=[[1, 1], [1, 1]])
        self.assertEqual(len(poisson_scatter(flat, altitude_range=(1, 1), slope_range=(0, 0), **opts)), 1)
        for slope_range, altitude_range in [((46, 90), (-5, 5)), ((0, 44), (1, 5)),
                                             ((40, 50), (5.1, 6)), ((40, 50), (-2, -1))]:
            with self.subTest(slope_range=slope_range, altitude_range=altitude_range):
                with self.assertRaisesRegex(ValueError, 'found 0 of 1'):
                    poisson_scatter(self.terrain, slope_range=slope_range, altitude_range=altitude_range, **opts)

    def test_invalid_ranges_budgets_and_exhaustion(self):
        for bad in [dict(slope_range=(30, 10)), dict(altitude_range=(2, 1)),
                    dict(scale_range=(2, 1)), dict(spin_range=(2, 1)),
                    dict(scale_range=(0, 1)), dict(slope_range=(-1, 30)),
                    dict(altitude_range=(float('nan'), 1)), dict(total=3, max_instances=2),
                    dict(max_instances=10001), dict(max_attempts=200001), dict(seed=True),
                    dict(spacing=1e-320), dict(spin_range=(-1e308, 1e308))]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                poisson_scatter(self.terrain, **bad)
        with self.assertRaisesRegex(ValueError, 'found .* of 2'):
            poisson_scatter(self.terrain, total=2, spacing=100, max_attempts=5)


if __name__ == '__main__':
    unittest.main()
