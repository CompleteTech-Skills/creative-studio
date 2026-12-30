from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect
from cinematics3d_grade_report import report_grade
from rig_errors import RigError


class GradeReportTests(unittest.TestCase):
    def effect(self, **parameters):
        effect = default_effect('color-grade', 'report-grade')
        effect['operation']['parameters'].update(parameters)
        return effect

    def test_hand_computed_patches_and_signed_difference(self):
        before = np.array([[[.18, .18, .18, 1.0], [1.0, 0.0, 0.0, .5]]])
        result = report_grade(before, self.effect(gain=2), bins=4)
        np.testing.assert_allclose(result['after_pixels'], np.array([[[.36, .36, .36], [2., 0., 0.]]]))
        np.testing.assert_allclose(result['difference'], result['after_pixels'] - before[..., :3])
        self.assertEqual(result['after']['channel_excursions']['below_zero'], [0, 0, 0])
        self.assertEqual(result['after']['channel_excursions']['above_one'], [.5, 0.0, 0.0])
        np.testing.assert_allclose(result['neutral_patch_drift'], [.18, .18, .18])
        np.testing.assert_array_equal(before, [[[.18, .18, .18, 1.], [1., 0., 0., .5]]])

    def test_saturated_colors_and_explicit_bounded_histogram_edges(self):
        pixels = np.array([[[1., 0., 0., 1.], [0., 1., 0., 1.], [0., 0., 1., 1.]]])
        result = report_grade(pixels, self.effect(), bins=4)
        np.testing.assert_array_equal(result['bin_edges'], np.linspace(0., 1., 5))
        self.assertEqual(sum(result['before']['histogram']), 3)
        self.assertEqual(result['before']['channel_excursions']['above_one'], [0, 0, 0])

    def test_neutral_ramp_negative_highlight_and_float_retention(self):
        ramp = np.array([[[0., 0., 0., 1.], [.25, .25, .25, 1.], [.5, .5, .5, 1.], [1.5, 1.5, 1.5, 1.]]])
        result = report_grade(ramp, self.effect(lift=-.25), bins=4)
        np.testing.assert_allclose(result['after_pixels'][0, :, :3], [[-.25] * 3, [0.] * 3, [.25] * 3, [1.25] * 3])
        self.assertEqual(result['after']['channel_excursions']['below_zero'], [1, 1, 1])
        self.assertEqual(result['after']['channel_excursions']['above_one'], [1, 1, 1])
        np.testing.assert_allclose(result['difference'], -.25)
        self.assertTrue(any('display' in item.lower() for item in result['semantics']))

    def test_partial_and_zero_coverage_exclude_hidden_pixels_from_diagnostics(self):
        pixels = np.array([[[.2, .2, .2, 0.], [.4, .4, .4, .25]]])
        result = report_grade(pixels, self.effect(gain=2), bins=4)
        self.assertEqual(result['before']['visible_coverage'], .25)
        self.assertAlmostEqual(result['difference'][0, 0, 0], .2)
        np.testing.assert_allclose(result['neutral_patch_drift'], [.4, .4, .4])
        hidden = pixels.copy()
        hidden[..., 3] = 0
        empty = report_grade(hidden, self.effect(gain=2), bins=4)
        self.assertEqual(empty['before']['visible_coverage'], 0)
        self.assertEqual(sum(empty['before']['histogram']), 0)
        self.assertIsNone(empty['neutral_patch_drift'])

    def test_disabled_grade_custom_coverage_and_no_mutation(self):
        pixels = np.array([[[.2, .4, 1.2, .4]]])
        effect = self.effect(gain=3)
        effect['enabled'] = False
        saved_pixels, saved_effect = pixels.copy(), repr(effect)
        result = report_grade(pixels, effect, coverage=np.array([[.5]]))
        np.testing.assert_array_equal(result['after_pixels'], pixels[..., :3])
        np.testing.assert_array_equal(result['difference'], np.zeros((1, 1, 3)))
        self.assertAlmostEqual(result['before']['visible_coverage'], .2)
        np.testing.assert_array_equal(pixels, saved_pixels)
        self.assertEqual(repr(effect), saved_effect)

    def test_invalid_shapes_samples_and_coverage_are_rejected(self):
        effect = self.effect()
        invalid = [np.zeros((4,)), np.zeros((1, 1, 3)), np.zeros((0, 1, 4)), np.zeros((1, 1, 4), dtype=int),
                   np.array([[[0., 0., np.nan, 1.]]]), np.array([[[0., 0., 0., 1.1]]]), [[[0., 0., 0., 1.]]]]
        for pixels in invalid:
            with self.subTest(shape=getattr(pixels, 'shape', None)), self.assertRaises(RigError):
                report_grade(pixels, effect)
        with self.assertRaises(RigError):
            report_grade(np.ones((1, 1, 4)), effect, coverage=np.ones((2, 2)))
        for bins in (0, -1, 1.5):
            with self.subTest(bins=bins), self.assertRaises((RigError, ValueError)):
                report_grade(np.ones((1, 1, 4)), effect, bins=bins)


if __name__ == '__main__':
    unittest.main()
