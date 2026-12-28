"""Offline exposure scope behavior and input limits."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'numpy is optional in the delivery environment')
class FalseColorTests(unittest.TestCase):
    def test_calibrated_ramp_and_grey(self):
        from lookdev_scopes import false_color
        # These encoded grey levels correspond directly to IRE percentages.
        levels = np.array([0, .05, .20, .45, .50, .52, .56, .60, .80, .95, 1.])
        preview, counts = false_color(np.repeat(levels[:, None], 3, axis=1)[None, :, :], encoding='srgb')
        expected = ['shadow', 'shadow', 'neutral', 'middle_grey', 'middle_grey',
                    'skin', 'skin', 'skin', 'neutral', 'highlight', 'highlight']
        from lookdev_scopes import BAND_COLORS
        self.assertEqual(preview.dtype, np.uint8)
        self.assertEqual(preview.tolist()[0], [list(BAND_COLORS[name]) for name in expected])
        self.assertEqual(counts, {'shadow': 2, 'neutral': 2, 'middle_grey': 2, 'skin': 3, 'highlight': 2})
        grey, count = false_color(np.full((1, 1, 3), .18), encoding='linear')
        self.assertEqual(grey[0, 0].tolist(), list(BAND_COLORS['middle_grey']))
        self.assertEqual(count['middle_grey'], 1)

    def test_transition_boundaries(self):
        from lookdev_scopes import false_color, BAND_COLORS
        eps = 1e-7
        levels = [.05-eps, .05, .05+eps, .45-eps, .45, .45+eps,
                  .52-eps, .52, .52+eps, .60-eps, .60, .60+eps,
                  .95-eps, .95, .95+eps]
        bands = ['shadow', 'shadow', 'neutral', 'neutral', 'middle_grey', 'middle_grey',
                 'middle_grey', 'skin', 'skin', 'skin', 'skin', 'neutral',
                 'neutral', 'highlight', 'highlight']
        data = np.repeat(np.array(levels)[None, :, None], 3, axis=2)
        preview, counts = false_color(data, encoding='srgb')
        self.assertEqual(preview.tolist()[0], [list(BAND_COLORS[x]) for x in bands])
        self.assertEqual(sum(counts.values()), len(levels))

    def test_encoded_and_linear_equivalence_and_clipping(self):
        from lookdev_scopes import false_color
        encoded = np.array([[[0., 0., 0.], [.4613561295]*3, [1., 1., 1.], [.1, .5, .9]]])
        linear = np.where(encoded <= .04045, encoded / 12.92, ((encoded + .055) / 1.055) ** 2.4)
        a, ac = false_color(encoded, encoding='srgb')
        b, bc = false_color(linear, encoding='linear')
        np.testing.assert_array_equal(a, b)
        self.assertEqual(ac, bc)
        self.assertEqual(ac['highlight'], 1)
        high, counts = false_color(np.array([[[2., 2., 2.], [-1., -1., -1.]]]), encoding='linear')
        self.assertEqual((counts['highlight'], counts['shadow']), (1, 1))
        self.assertFalse(np.array_equal(high[0, 0], high[0, 1]))
        u8 = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
        _, counts = false_color(u8, encoding='srgb')
        self.assertEqual((counts['shadow'], counts['highlight']), (1, 1))

    def test_invalid_inputs(self):
        from lookdev_scopes import false_color, MAX_PIXELS
        for data, encoding in [(np.full((1, 1, 3), np.nan), 'linear'),
                               (np.full((1, 1, 3), np.inf), 'srgb'),
                               (np.full((1, 1, 3), 1.1), 'srgb'),
                               (np.zeros((1, 1, 4)), 'linear'),
                               (np.zeros((0, 1, 3)), 'linear'),
                               (np.zeros((1, 1, 3)), 'unknown'),
                               (np.zeros((1, 1, 3), dtype=np.uint8), 'linear'),
                               (np.broadcast_to(np.zeros((1, 1, 3)), (1, MAX_PIXELS + 1, 3)), 'linear')]:
            with self.subTest(shape=data.shape, encoding=encoding), self.assertRaises(ValueError):
                false_color(data, encoding=encoding)
