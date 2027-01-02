"""Pixel contracts for scene-linear halation and display-space vignette."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect, effect_registry
from cinematics3d_halation import apply_effect as apply_halation
from cinematics3d_vignette import apply_vignette
from rig_errors import RigError


def effect(kind, **params):
    document = default_effect(kind, kind)
    document['operation']['parameters'].update(params)
    return document


def rgba(height, width, alpha=1.0):
    image = np.zeros((height, width, 4), dtype=np.float64)
    image[..., 3] = alpha
    return image


class LensFinishTests(unittest.TestCase):
    def test_registry_keeps_halation_and_vignette_stages_distinct(self):
        registry = effect_registry()
        self.assertEqual(registry['halation']['stage'], 'linear-composite')
        self.assertEqual(registry['vignette']['stage'], 'display')
        self.assertEqual(registry['vignette']['parameters']['radius']['unit'], 'normalized-image')

    def test_halation_spreads_warm_fringe_from_hdr_highlight(self):
        image = rgba(7, 11)
        image[3, 4, :3] = [8.0, 5.0, 1.0]
        source = image.copy()
        result = apply_halation(image, effect('halation', strength=0.8), alpha='straight')
        self.assertGreater(result[3, 5, 0], 0)
        self.assertGreater(result[3, 5, 0], result[3, 5, 2])
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(result[..., 3], image[..., 3])
        np.testing.assert_array_equal(image, source)

    def test_halation_preserves_transparent_coverage_and_ignores_hidden_color(self):
        image = rgba(5, 8, alpha=0)
        image[2, 3] = [100.0, 80.0, 20.0, 0.0]
        result = apply_halation(image, effect('halation', strength=1), alpha='straight')
        np.testing.assert_array_equal(result[..., 3], image[..., 3])
        np.testing.assert_array_equal(result[2, 3, :3], image[2, 3, :3])
        self.assertEqual(np.count_nonzero(result[..., :3]), 3)

    def test_halation_alpha_modes_disabled_zero_and_invalid(self):
        for alpha in ('straight', 'premultiplied'):
            image = rgba(6, 9, alpha=.5)
            image[2, 4, :3] = [2.0, .8, .2]
            if alpha == 'premultiplied':
                image[2, 4, :3] *= image[2, 4, 3]
            active = apply_halation(image, effect('halation', strength=.5), alpha=alpha)
            self.assertTrue(np.isfinite(active).all())
            np.testing.assert_array_equal(active[..., 3], image[..., 3])
            np.testing.assert_array_equal(apply_halation(image, effect('halation', strength=0), alpha=alpha), image)
            disabled = effect('halation', strength=.5)
            disabled['enabled'] = False
            np.testing.assert_array_equal(apply_halation(image, disabled, alpha=alpha), image)
        with self.assertRaises(RigError):
            apply_halation(rgba(2, 3), effect('halation', strength=1.1), alpha='straight')
        with self.assertRaises(ValueError):
            apply_halation(rgba(2, 3), effect('bloom'), alpha='straight')

    def test_vignette_dims_rectangular_display_frame_around_pixel_centers(self):
        # Pixel centers use integer array coordinates relative to the frame
        # center; this handles rectangular and odd/even dimensions.
        for height, width in ((5, 8), (6, 9), (6, 8), (5, 9)):
            image = np.full((height, width, 4), .8, dtype=np.float64)
            image[..., 3] = .6
            result = apply_vignette(image, effect('vignette', strength=.75, radius=.65), alpha='straight')
            self.assertEqual(result.shape, image.shape)
            self.assertLess(result[0, 0, 0], result[height // 2, width // 2, 0])
            np.testing.assert_array_equal(result[..., 3], image[..., 3])

    def test_vignette_active_straight_and_premultiplied_match_and_preserve_coverage(self):
        straight = np.full((5, 8, 4), .6, dtype=np.float64)
        straight[..., 3] = .5
        premultiplied = straight.copy()
        premultiplied[..., :3] *= premultiplied[..., 3:4]
        record = effect('vignette', strength=.7, radius=.4)
        out_straight = apply_vignette(straight, record, alpha='straight')
        out_premultiplied = apply_vignette(premultiplied, record, alpha='premultiplied')
        np.testing.assert_allclose(out_premultiplied[..., :3], out_straight[..., :3] * .5)
        np.testing.assert_array_equal(out_premultiplied[..., 3], premultiplied[..., 3])

    def test_vignette_uniform_dark_frame_and_hidden_transparent_pixels(self):
        dark = rgba(5, 8, alpha=.7)
        out = apply_vignette(dark, effect('vignette', strength=.9, radius=.4), alpha='straight')
        np.testing.assert_array_equal(out[..., :3], dark[..., :3])
        transparent = rgba(5, 8, alpha=0)
        transparent[..., :3] = .9
        result = apply_vignette(transparent, effect('vignette', strength=1, radius=.5), alpha='straight')
        np.testing.assert_array_equal(result[..., :3], np.zeros_like(transparent[..., :3]))
        np.testing.assert_array_equal(result[..., 3], transparent[..., 3])

    def test_vignette_disabled_zero_strength_and_validation(self):
        image = np.full((4, 7, 4), .5, dtype=np.float64)
        image[..., 3] = .25
        original = image.copy()
        result = apply_vignette(image, effect('vignette', strength=0), alpha='premultiplied')
        np.testing.assert_array_equal(result, image)
        self.assertFalse(np.shares_memory(result, image))
        disabled = effect('vignette', strength=.8)
        disabled['enabled'] = False
        np.testing.assert_array_equal(apply_vignette(image, disabled, alpha='premultiplied'), image)
        for strength, radius in ((-0.1, 1), (1.1, 1), (.5, 0), (.5, 2.1)):
            with self.subTest(strength=strength, radius=radius), self.assertRaises(RigError):
                apply_vignette(image, effect('vignette', strength=strength, radius=radius), alpha='straight')
        for invalid in (np.zeros((0, 2, 4)), np.zeros((2, 2, 3)), np.zeros((2, 2, 4), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                apply_vignette(invalid, effect('vignette'), alpha='straight')
        np.testing.assert_array_equal(image, original)


if __name__ == '__main__':
    unittest.main()
