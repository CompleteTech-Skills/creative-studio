"""Offline Cinematics3D lens warp coverage and crop contracts."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect, validate_document
from cinematics3d_lens import apply_lens_effect


def effect(*, enabled=True, distortion=0.0, dispersion=0.0):
    doc = default_effect('lens-distortion', 'lens-test')
    doc['enabled'] = enabled
    doc['operation']['parameters'].update(distortion=distortion, dispersion=dispersion)
    return validate_document(doc)


def grid(size=9):
    y, x = np.mgrid[:size, :size]
    result = np.zeros((size, size, 4), dtype=np.float64)
    result[..., 0] = x / (size - 1)
    result[..., 1] = y / (size - 1)
    result[..., 2] = (x + y) / (2 * (size - 1))
    result[..., 3] = 1
    return result


class LensEffectTests(unittest.TestCase):
    def test_identity_and_disabled_are_exact_copies(self):
        source = grid()
        for doc in (effect(), effect(enabled=False, distortion=.8, dispersion=.7)):
            result, valid = apply_lens_effect(source, doc)
            np.testing.assert_array_equal(result, source)
            self.assertTrue(valid.all())

    def test_hdr_values_are_not_clipped(self):
        source = np.array([[[8.0, 2.5, 1.25, 1.0]]], dtype=np.float64)
        result, valid = apply_lens_effect(source, effect())
        np.testing.assert_array_equal(result, source)
        self.assertTrue(valid.all())

    def test_positive_and_negative_distortion_move_grid_in_opposite_directions(self):
        source = grid()
        positive, _ = apply_lens_effect(source, effect(distortion=.35))
        negative, _ = apply_lens_effect(source, effect(distortion=-.35))
        # Positive radial k1 samples further inward, while negative k1
        # samples further outward near the right edge.
        self.assertLess(positive[4, 7, 0], source[4, 7, 0])
        self.assertGreater(negative[4, 7, 0], source[4, 7, 0])

    def test_dispersion_separates_red_and_blue_edges(self):
        source = grid(17)
        result, valid = apply_lens_effect(source, effect(dispersion=.5))
        self.assertTrue(valid.all())
        self.assertFalse(np.array_equal(result[..., 0], result[..., 2]))

    def test_hidden_rgb_does_not_make_colored_transparent_border(self):
        source = grid(7)
        source[..., 3] = 0
        source[..., 0] = 1000
        source[2:5, 2:5, 3] = 1
        source[2:5, 2:5, :3] = [.2, .4, .6]
        result, valid = apply_lens_effect(source, effect(distortion=-.1, dispersion=.4))
        self.assertTrue(valid.any())
        self.assertTrue(np.any(~valid))
        transparent = result[..., 3] == 0
        np.testing.assert_array_equal(result[..., :3][transparent], 0)
        np.testing.assert_array_equal(result[..., 3][~valid], 0)

    def test_overscan_can_be_cropped_and_mask_marks_out_of_frame(self):
        source = grid(9)
        cropped, crop_valid = apply_lens_effect(source, effect(distortion=-.1), overscan=.2, crop=True)
        expanded, expanded_valid = apply_lens_effect(source, effect(distortion=-.1), overscan=.2, crop=False)
        self.assertEqual(cropped.shape, source.shape)
        self.assertEqual(expanded.shape[:2], (13, 13))
        self.assertFalse(crop_valid.all())
        self.assertTrue(expanded_valid.any())
        self.assertTrue(np.any(~expanded_valid))

    def test_failed_inverse_and_bad_bounds_raise(self):
        with self.assertRaises(ValueError):
            apply_lens_effect(grid(), effect(distortion=-1.0))
        with self.assertRaises(ValueError):
            apply_lens_effect(grid(), effect(), overscan=100)
