"""Offline shader-ball gray-card measurement checks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_shaderball import analyze_gray_card


class GrayCardTests(unittest.TestCase):
    def test_colored_card_even_median_and_clipping_outside(self):
        image = [
            [(1., 0., 0.), (0., 1., 0.), (4., 0., 0.)],
            [(0., 0., 1.), (1., 1., 1.), (0., 0., 0.)],
        ]
        result = analyze_gray_card(image, (0, 0, 2, 2), 4.)
        self.assertAlmostEqual(result['gray_card_median_luminance'], (0.2126 + 0.7152) / 2)
        self.assertAlmostEqual(result['clipped_highlight_fraction'], 1 / 6)

    def test_hdr_and_negative_values_remain_linear(self):
        result = analyze_gray_card([[(2., 2., 2.), (-1., -1., -1.), (5., 5., 5.)]],
                                   (0, 0, 2, 1), 2.)
        self.assertAlmostEqual(result['gray_card_median_luminance'], 0.5)
        self.assertAlmostEqual(result['clipped_highlight_fraction'], 2 / 3)

    def test_nonfinite_anywhere_and_invalid_layouts(self):
        for image in ([[(0., 0., 0.), (float('nan'), 0., 0.)]],
                      [[(0., 0., 0.), (0., float('inf'), 0.)]],
                      [], [[]], [[(1., 2.)]], [[(1., 2., 3., 4.)]],
                      [[(0., 0., 0.)], []], [[('x', 0., 0.)]]):
            with self.subTest(image=image), self.assertRaises(ValueError):
                analyze_gray_card(image, (0, 0, 1, 1), 1.)

    def test_invalid_rectangles_and_thresholds(self):
        image = [[(0., 0., 0.)]]
        for rect in [(0, 0, 0, 1), (-1, 0, 1, 1), (0, 0, 2, 1),
                     (0, 1, 1, 0), (0, 0, 1.0, 1), (True, 0, 1, 1), (0, 0, 1)]:
            with self.subTest(rect=rect), self.assertRaises(ValueError):
                analyze_gray_card(image, rect, 1.)
        for threshold in (float('nan'), float('inf'), True, '1'):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                analyze_gray_card(image, (0, 0, 1, 1), threshold)


if __name__ == '__main__':
    unittest.main()
