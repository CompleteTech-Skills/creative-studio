"""Tests for the XZ Kelvin wake contribution."""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from ocean_wake import wake_height


class WakeTests(unittest.TestCase):
    def setUp(self):
        self.x, self.z = np.meshgrid(np.arange(-80., 21.), np.arange(-40., 41.))
        self.track = [dict(time=0., position=(0., 0.), heading=0., speed=5.)]

    def test_trailing_symmetry_and_wedge(self):
        height = wake_height(self.x, self.z, self.track)
        np.testing.assert_allclose(height, height[::-1, :], atol=1e-12)
        self.assertGreater(np.max(np.abs(height)), 0.01)
        self.assertTrue(np.all(height[:, self.x[0] >= 0] == 0))
        # Entirely outside the Kelvin wedge is zero, including the far edge.
        outside = np.abs(self.z) >= np.maximum(-self.x, 0) * math.tan(math.asin(1 / 3))
        self.assertTrue(np.all(height[outside] == 0))
        # Samples close to either side of the wedge remain active just inside it.
        a = math.asin(1 / 3)
        angles = np.array([a - .02, a + .02])
        h = wake_height(-60 * np.cos(angles), 60 * np.sin(angles), self.track)
        self.assertNotEqual(h[0], 0.)
        self.assertEqual(h[1], 0.)

    def test_extreme_coordinates_outside_wake(self):
        track = [dict(time=0., position=(0., 0.), heading=0., speed=1.)]
        with np.errstate(over="raise", invalid="raise"):
            self.assertEqual(wake_height(1., 1e308, track), 0.)
            heights = wake_height([1., -1., -1e308, -1.], [1e308, -1e308, 0., 0.], track)
        np.testing.assert_array_equal(heights[:3], 0.)
        self.assertNotEqual(heights[3], 0.)
        self.assertEqual(heights[3], wake_height(-1., 0., track))

    def test_large_finite_wake_lengths(self):
        # At 4e307 m directly aft, the amplitude is capped and the wedge is full.
        for speed, phase in ((2e154, 0.981), (1e154, 3.924)):
            with self.subTest(speed=speed):
                track = [dict(self.track[0], speed=speed)]
                waves = math.cos(phase) + 0.65 * math.cos(0.8 * phase)
                expected = (1 - math.exp(-phase)) * math.exp(-phase / 80) * waves
                self.assertAlmostEqual(wake_height(-4e307, 0., track).item(), expected, places=12)

    def test_unrepresentable_wake_length(self):
        with self.assertRaises(ValueError):
            wake_height(-4e307, 0., [dict(self.track[0], speed=5e154)])

    def test_unrepresentable_coordinates_and_spacing(self):
        track = [dict(time=0., position=(-1e308, 0.), heading=0., speed=1.)]
        rotated = [dict(time=0., position=(0., 0.), heading=math.pi / 4, speed=1.)]
        spacing = [dict(time=t, position=(0., 0.), heading=0., speed=1.)
                   for t in (-1e308, 1e308)]
        with np.errstate(over="raise", invalid="raise"):
            for x, z, samples in ((1e308, 0., track),
                                  (1.7e308, 1.7e308, rotated),
                                  (0., 0., spacing)):
                with self.subTest(x=x, z=z, samples=samples):
                    with self.assertRaises(ValueError):
                        wake_height(x, z, samples)

    def test_heading_rotation_translation_and_repeat(self):
        original = wake_height(self.x, self.z, self.track)
        rotated = [dict(time=0., position=(3., -2.), heading=math.pi / 2, speed=5.)]
        result = wake_height(3 - self.z, -2 + self.x, rotated)
        np.testing.assert_allclose(result, original, atol=1e-12)
        np.testing.assert_array_equal(original, wake_height(self.x, self.z, self.track))

    def test_stationary_and_spacing(self):
        stationary = [dict(time=0., position=(0., 0.), heading=0., speed=0.)]
        self.assertTrue(np.all(wake_height(self.x, self.z, stationary) == 0))
        for times in ((0., 0.), (1., 0.), (0., float('nan'))):
            track = [dict(time=t, position=(0., 0.), heading=0., speed=5.) for t in times]
            with self.subTest(times=times), self.assertRaises(ValueError):
                wake_height(self.x, self.z, track)

    def test_track_sampling_and_boundaries(self):
        track = [dict(time=t, position=(t, 0.), heading=0., speed=5.) for t in (0., 1., 2.)]
        whole = wake_height(self.x, self.z, track)
        # Each grid point is independent of the extent of the supplied grid.
        np.testing.assert_array_equal(whole[10:30, 20:40],
                                      wake_height(self.x[10:30, 20:40], self.z[10:30, 20:40], track))
        self.assertTrue(np.all(whole[:, self.x[0] >= 2] == 0))


if __name__ == '__main__':
    unittest.main()
