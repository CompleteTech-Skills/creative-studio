import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect
from cinematics3d_grade import apply_grade, MAX_PIXELS
from rig_errors import RigError


class GradeTests(unittest.TestCase):
    def setUp(self):
        self.effect = default_effect('color-grade', 'grade')
        self.pixels = np.array([[[0.25, 0.5, 2.0, 0.0], [-0.25, 1.0, 0.0, 0.7]]])

    def grade(self, **parameters):
        effect = copy.deepcopy(self.effect)
        effect['operation']['parameters'].update(parameters)
        return apply_grade(self.pixels, effect)

    def test_neutral_disabled_and_no_mutation(self):
        before = self.pixels.copy()
        effect_before = copy.deepcopy(self.effect)
        result = self.grade()
        np.testing.assert_array_equal(result, before)
        self.assertFalse(np.shares_memory(result, self.pixels))
        self.effect['enabled'] = False
        self.effect['operation']['parameters']['gain'] = 10
        np.testing.assert_array_equal(apply_grade(self.pixels, self.effect), before)
        np.testing.assert_array_equal(self.pixels, before)
        effect_before['enabled'] = False
        effect_before['operation']['parameters']['gain'] = 10
        self.assertEqual(self.effect, effect_before)

    def test_neutral_preserves_small_values_and_float32_alpha(self):
        tiny = np.array([[[1e-30, -1e-30, 0.123456789, .3]]])
        np.testing.assert_array_equal(apply_grade(tiny, self.effect), tiny)
        single = tiny.astype(np.float32)
        result = apply_grade(single, self.effect)
        np.testing.assert_array_equal(result, single.astype(np.float64))

    def test_individual_controls(self):
        cases = [
            ({'lift': .25}, [.5, .75, 2.25, 0]),
            ({'gain': 2}, [.5, 1, 4, 0]),
            ({'gamma': 2}, [.5, 2**-.5, 2**.5, 0]),
            ({'contrast': 2}, [.32, .82, 3.82, 0]),
            ({'saturation': 0}, [0.55515, 0.55515, 0.55515, 0]),
        ]
        for params, expected in cases:
            with self.subTest(params=params):
                np.testing.assert_allclose(self.grade(**params)[0, 0], expected, atol=1e-12)
        self.assertEqual(self.grade(gamma=2)[0, 1, 0], -.5)

    def test_combined_and_saturated_color(self):
        # (RGB + .25) * 2 -> signed square root -> contrast about .18,
        # then mix twice the chroma around Rec.709 luminance.
        source = np.array([[[.25, 1.75, -.75, .4], [1., 0., 0., 1.]]])
        result = apply_grade(source, self._effect(lift=.25, gain=2, gamma=2, contrast=2, saturation=2))
        np.testing.assert_allclose(result[0, 0], [0.6784, 4.6784, -7.3216, .4], atol=1e-12)
        red = apply_grade(source[:, 1:, :], self._effect(saturation=0))
        np.testing.assert_allclose(red[0, 0], [.2126, .2126, .2126, 1])
        self.assertGreater(result[0, 0, 1], 1)

    def _effect(self, **parameters):
        value = copy.deepcopy(self.effect)
        value['operation']['parameters'].update(parameters)
        return value

    def test_reject_invalid_layout_input_and_effect(self):
        for pixels in [np.zeros((4,)), np.zeros((1, 1, 3)), np.zeros((0, 1, 4)),
                       np.zeros((1, MAX_PIXELS + 1, 4)), np.zeros((1, 1, 4), dtype=int),
                       np.array([[[0, 0, float('nan'), 1]]]), np.array([[[0, 0, 0, 1.1]]]),
                       [[[0., 0., 0., 1.]]]]:
            with self.subTest(shape=getattr(pixels, 'shape', None)):
                with self.assertRaises(RigError): apply_grade(pixels, self.effect)
        for effect in [default_effect('exposure', 'other'), self._effect(gamma=0), self._effect(gain=float('inf'))]:
            with self.assertRaises(RigError): apply_grade(self.pixels, effect)
        disabled = self._effect(gamma=0); disabled['enabled'] = False
        with self.assertRaises(RigError): apply_grade(self.pixels, disabled)

    def test_reject_nonfinite_result(self):
        pixels = np.array([[[1e308, 0, 0, 1]]])
        with self.assertRaises(RigError): apply_grade(pixels, self._effect(gain=10))

    def test_subclass_cannot_hide_invalid_pixels(self):
        class FloatDtype(np.ndarray):
            dtype = np.dtype('float64')

        class ClippedAlpha(np.ndarray):
            def __getitem__(self, key):
                values = super().__getitem__(key)
                if key == (Ellipsis, 3):
                    return values.clip(0, 1)
                return values

        class AlwaysFinite(np.ndarray):
            def __array_ufunc__(self, ufunc, method, *args, **kwargs):
                if ufunc is np.isfinite:
                    return np.ones(self.shape, dtype=bool)
                return getattr(ufunc, method)(*map(np.asarray, args), **kwargs)

        cases = [
            (np.zeros((1, 1, 4), dtype=int).view(FloatDtype), 'GRADE_PIXELS'),
            (np.array([[[0., 0., 0., 1.5]]]).view(ClippedAlpha), 'GRADE_ALPHA'),
            (np.array([[[np.nan, 0., 0., 1.]]]).view(AlwaysFinite), 'GRADE_PIXELS'),
        ]
        for enabled in (True, False):
            self.effect['enabled'] = enabled
            for pixels, code in cases:
                with self.subTest(enabled=enabled, subclass=type(pixels).__name__):
                    with self.assertRaises(RigError) as error:
                        apply_grade(pixels, self.effect)
                    self.assertEqual(error.exception.report['code'], code)

    def test_reject_masked_arrays(self):
        for enabled in (True, False):
            effect = copy.deepcopy(self.effect)
            effect['enabled'] = enabled
            for channel, value in ((0, float('nan')), (3, 1.1), (None, None)):
                pixels = np.ma.array(self.pixels.copy(), mask=False)
                if channel is not None:
                    pixels.data[0, 0, channel] = value
                    pixels.mask[0, 0, channel] = True
                with self.subTest(enabled=enabled, channel=channel):
                    with self.assertRaises(RigError):
                        apply_grade(pixels, effect)


if __name__ == '__main__':
    unittest.main()
