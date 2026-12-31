"""Numeric scene-linear exposure checks, independent of view transforms and I/O."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect
from cinematics3d_exposure import apply_exposure, MAX_PIXELS
from rig_errors import RigError


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.effect = default_effect('exposure', 'exposure')
        self.pixels = np.array([[[0.18, 0.5, 2.0, 0.0], [-0.25, 1.0, 0.0, 0.7]]])

    def effect_at(self, stops, *, enabled=True):
        effect = copy.deepcopy(self.effect)
        effect['operation']['parameters']['stops'] = stops
        effect['enabled'] = enabled
        return effect

    def apply(self, pixels=None, stops=0, *, alpha='straight', enabled=True):
        return apply_exposure(self.pixels if pixels is None else pixels,
                              self.effect_at(stops, enabled=enabled), alpha=alpha)

    def test_stops_scale_scene_linear_rgb_once_and_preserve_alpha(self):
        # One stop doubles scene-linear RGB, including middle gray and HDR values.
        result = self.apply(stops=1)
        np.testing.assert_allclose(result[0, 0], [0.36, 1.0, 4.0, 0.0])
        np.testing.assert_allclose(result[0, 1], [-0.5, 2.0, 0.0, 0.7])
        self.assertGreater(result[0, 0, 2], 1)

    def test_fractional_negative_and_inverse_exposure(self):
        source = np.array([[[0.18, -0.5, 3.0, 0.4]]], dtype=np.float64)
        up = self.apply(source, 0.5)
        down = self.apply(source, -1)
        np.testing.assert_allclose(up[0, 0, :3], source[0, 0, :3] * np.sqrt(2))
        np.testing.assert_allclose(down[0, 0, :3], source[0, 0, :3] / 2)
        restored = self.apply(up, -0.5)
        np.testing.assert_allclose(restored, source, rtol=1e-15, atol=1e-15)

    def test_straight_and_premultiplied_color_are_scaled_without_alpha_conversion(self):
        straight = np.array([[[4.0, -2.0, 0.5, 0.25]]])
        premultiplied = np.array([[[1.0, -0.5, 0.125, 0.25]]])
        straight_result = self.apply(straight, 2, alpha='straight')
        premultiplied_result = self.apply(premultiplied, 2, alpha='premultiplied')
        np.testing.assert_allclose(straight_result[0, 0], [16, -8, 2, 0.25])
        np.testing.assert_allclose(premultiplied_result[0, 0], [4, -2, 0.5, 0.25])
        np.testing.assert_allclose(premultiplied_result[0, 0, :3], straight_result[0, 0, :3] * 0.25)

    def test_independent_output_no_mutation_and_disabled_copy(self):
        source = self.pixels.copy()
        effect = self.effect_at(2, enabled=False)
        effect_before = copy.deepcopy(effect)
        result = apply_exposure(source, effect, alpha='straight')
        np.testing.assert_array_equal(result, source)
        self.assertFalse(np.shares_memory(result, source))
        np.testing.assert_array_equal(source, self.pixels)
        self.assertEqual(effect, effect_before)

    def test_transparent_rgb_is_scaled_and_alpha_is_preserved(self):
        # Hidden RGB is retained and graded even when alpha is zero.
        source = np.array([[[3.0, -1.0, 0.5, 0.0]]])
        result = self.apply(source, 1)
        np.testing.assert_array_equal(result[0, 0], [6.0, -2.0, 1.0, 0.0])

    def test_reject_invalid_alpha_effect_and_pixels_even_when_disabled(self):
        source = np.array([[[1.0, 0.0, 0.0, 1.2]]])
        for alpha in ('associated', 'unknown', None):
            with self.subTest(alpha=alpha), self.assertRaises(RigError):
                self.apply(alpha=alpha)
        for pixels in (source, np.array([[[np.nan, 0, 0, 1.0]]])):
            with self.subTest(pixels=pixels), self.assertRaises(RigError):
                self.apply(pixels, enabled=False)
        for stops in (-24.01, 24.01, float('inf'), float('nan'), True, '1'):
            with self.subTest(stops=stops), self.assertRaises(RigError):
                self.apply(stops=stops, enabled=False)

    def test_reject_layout_and_pixel_budget(self):
        for pixels in (np.zeros((4,)), np.zeros((1, 1, 3)), np.zeros((0, 1, 4)),
                       np.zeros((1, 1, 4), dtype=np.int64),
                       np.zeros((1, MAX_PIXELS + 1, 4), dtype=np.float32)):
            with self.subTest(shape=pixels.shape), self.assertRaises(RigError):
                self.apply(pixels)

    def test_reject_nonfinite_result(self):
        source = np.array([[[1e308, 0.0, 0.0, 1.0]]])
        with self.assertRaises(RigError):
            self.apply(source, 24)


if __name__ == '__main__':
    unittest.main()
