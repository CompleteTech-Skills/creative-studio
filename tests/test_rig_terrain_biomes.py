import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_terrain import Heightfield
from terrain_biomes import classify_biomes


class TerrainBiomesTest(unittest.TestCase):
    def test_reject_unrepresentable_spacing(self):
        water = np.zeros((3, 3))
        for dimensions in ({'width': 5e-324}, {'depth': 5e-324}):
            with self.subTest(dimensions=dimensions):
                terrain = Heightfield(resolution=3, elevation=0, heights=water,
                                      **dimensions)
                with self.assertRaisesRegex(ValueError, 'spacing'):
                    classify_biomes(terrain, water, water)

    def test_reject_nonfinite_gradients(self):
        z, x = np.indices((3, 3))
        water = np.zeros((3, 3))
        for width, depth in ((2e-310, 2e-309), (2e-310, 2), (2, 2e-309)):
            with self.subTest(width=width, depth=depth):
                terrain = Heightfield(width=width, depth=depth, resolution=3,
                                      elevation=4, heights=x + z)
                with self.assertRaisesRegex(ValueError, 'gradient'):
                    classify_biomes(terrain, water, water)

    def test_reject_unrepresentable_moisture_scale(self):
        water = np.zeros((3, 3))
        water[1, 1] = 1
        terrain = Heightfield(width=1e-323, depth=1e-323, resolution=3,
                              elevation=0, heights=np.zeros((3, 3)))
        with self.assertRaisesRegex(ValueError, 'moisture scale'):
            classify_biomes(terrain, water, np.zeros((3, 3)))

    def test_wet_snow_transition_weights_sum_to_one(self):
        heights = np.tile([0, 31, 40], (3, 1))
        terrain = Heightfield(width=200, depth=200, resolution=3,
                              elevation=40, heights=heights)
        streams = np.zeros((3, 3))
        streams[1, 1] = 1
        result = classify_biomes(terrain, streams, np.zeros((3, 3)))
        np.testing.assert_allclose(result['weights'].sum(axis=-1), 1, atol=1e-10)
        np.testing.assert_allclose(result['weights'][1, 1], [0, .5, 0, .5])
        self.assertAlmostEqual(result['densities']['vegetation'][1, 1], .125)

    def test_rectangular_cliff_banks_and_peak(self):
        n = 9
        heights = np.zeros((n, n))
        heights[:, 4:] = 8
        heights[6:, 6:] = 16
        terrain = Heightfield(width=8, depth=32, resolution=n, elevation=16, heights=heights)
        streams = np.zeros((n, n), dtype=bool)
        streams[2, 1] = True
        lakes = np.zeros((n, n))
        lakes[3, 1] = 1
        result = classify_biomes(terrain, streams, lakes)
        weights = result['weights']
        channels = result['channels']
        self.assertTrue(np.allclose(weights.sum(axis=-1), 1, atol=1e-5, rtol=0))
        self.assertGreater(result['slope'][1, 3], 45)
        self.assertGreater(weights[1, 3, channels.index('rock')], .8)
        self.assertGreater(weights[2, 1, channels.index('riparian_sand')], weights[0, 8, channels.index('riparian_sand')])
        self.assertGreater(weights[8, 8, channels.index('alpine_snow')], .5)
        self.assertEqual(set(result['densities']), {'vegetation', 'rock'})
        for density in result['densities'].values():
            self.assertTrue(np.all((density >= 0) & (density <= 1)))
        again = classify_biomes(terrain, streams, lakes)
        np.testing.assert_array_equal(weights, again['weights'])

    def test_spacing_aspect_and_flat_dry(self):
        n = 5
        x, z = np.meshgrid(np.arange(n), np.arange(n))
        terrain = Heightfield(width=8, depth=4, resolution=n, elevation=20, heights=2*x+z)
        result = classify_biomes(terrain, np.zeros((n,n)), np.zeros((n,n)))
        np.testing.assert_allclose(result['slope'], np.degrees(np.arctan(np.sqrt(2))))
        np.testing.assert_allclose(result['aspect'], 225)
        self.assertTrue(np.all(result['moisture'] == 0))
        flat = Heightfield(resolution=n, elevation=0, heights=np.zeros((n,n)))
        result = classify_biomes(flat, np.zeros((n,n)), np.zeros((n,n)))
        self.assertTrue(np.all(result['aspect'] == 0))
        self.assertTrue(np.isfinite(result['weights']).all())

    def test_reject_bad_arrays(self):
        terrain = Heightfield(resolution=3)
        for streams, lakes in [(np.zeros((3, 2)), np.zeros((3, 3))),
                               (np.zeros((3, 3)), np.zeros((2, 3))),
                               (np.full((3, 3), np.nan), np.zeros((3, 3))),
                               (np.zeros((3, 3)), -np.ones((3, 3))),
                               (np.full((3, 3), 2), np.zeros((3, 3)))]:
            with self.subTest(streams=streams, lakes=lakes), self.assertRaises(ValueError):
                classify_biomes(terrain, streams, lakes)


if __name__ == '__main__':
    unittest.main()
