"""Offline display-referred swatch histogram and clipping contracts."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pbr_library_swatches import swatch_metrics


class SwatchMetricsTests(unittest.TestCase):
    def test_numpy_comparison_mask(self):
        pixels = np.array([[[1., 0., 0.], [0., 1., 1.]]])
        mask = pixels[..., 0] > .5
        self.assertEqual(swatch_metrics(pixels, mask),
                         swatch_metrics(pixels, [[True, False]]))

    def test_numeric_masks_are_rejected(self):
        for dtype in (int, float, np.uint8, np.float32):
            for value in (0, 1):
                with self.subTest(dtype=dtype, value=value), self.assertRaises(ValueError):
                    swatch_metrics([[(0., 0., 0.)]], [[dtype(value)]])

    def test_numpy_integer_channels(self):
        for dtype in (np.uint8, np.int8, np.uint16, np.int16):
            with self.subTest(dtype=dtype):
                pixels = np.array([[[1, 0, 0]]], dtype=dtype)
                result = swatch_metrics(pixels, [[True]])
                self.assertEqual(result['clipped_channels'], [1, 0, 0])
                self.assertEqual(result['clipped_pixels'], 1)
                self.assertTrue(result['blown_out'])
                self.assertEqual([h[i] for h, i in zip(result['histograms'], (255, 0, 0))], [1, 1, 1])

    def test_boundary_and_foreground(self):
        pixels = [[(1., 0., 0.)] + [(0.5, 0.5, 0.5)] * 4 + [(1., 1., 1.)] * 10]
        mask = [[True] * 5 + [False] * 10]
        result = swatch_metrics(pixels, mask)
        self.assertEqual(result['foreground_pixels'], 5)
        self.assertEqual(result['clipped_pixels'], 1)
        self.assertEqual(result['clipped_channels'], [1, 0, 0])
        self.assertEqual(result['clipped_fraction'], .2)
        self.assertFalse(result['blown_out'])
        self.assertEqual([sum(h) for h in result['histograms']], [5, 5, 5])
        self.assertEqual(result['histograms'][0][255], 1)
        pixels[0][1] = (0., 1., 1.)
        result = swatch_metrics(pixels, mask)
        self.assertEqual(result['clipped_pixels'], 2)
        self.assertEqual(result['clipped_channels'], [1, 1, 1])
        self.assertTrue(result['blown_out'])

    def test_histograms_distinguish_equal_means_and_repeat(self):
        mask = [[True, True]]
        a = [[(0., 0., 0.), (1., 1., 1.)]]
        b = [[(.5, .5, .5), (.5, .5, .5)]]
        self.assertEqual(sum(p[0] for p in a[0]), sum(p[0] for p in b[0]))
        self.assertNotEqual(swatch_metrics(a, mask)['histograms'], swatch_metrics(b, mask)['histograms'])
        self.assertEqual(swatch_metrics(a, mask), swatch_metrics(a, mask))

    def test_empty_selection(self):
        result = swatch_metrics([[(1., 1., 1.)]], [[False]])
        self.assertEqual(result['foreground_pixels'], 0)
        self.assertIsNone(result['clipped_fraction'])
        self.assertIsNone(result['blown_out'])
        self.assertEqual([sum(h) for h in result['histograms']], [0, 0, 0])

    def test_invalid_inputs(self):
        for pixels, mask in [([], []), ([[(0., 0., 0.)]], [[]]),
                             ([[(0., 0., 0.)]], [[1]]),
                             ([[(0., 0.)]], [[True]]),
                             ([[(float('nan'), 0., 0.)]], [[False]]),
                             ([[(float('inf'), 0., 0.)]], [[True]]),
                             ([[(1.01, 0., 0.)]], [[True]]),
                             ([[(-.01, 0., 0.)]], [[True]]),
                             ([[(True, 0., 0.)]], [[True]]),
                             ([[(0., 0., 0.)], []], [[True], []])]:
            with self.subTest(pixels=pixels, mask=mask), self.assertRaises(ValueError):
                swatch_metrics(pixels, mask)

    def test_unordered_and_mapping_containers_are_rejected(self):
        pixel = (0., .5, 1.)
        cases = [
            ({(pixel,): True}, [[True]]),
            ({(pixel,)}, [[True]]),
            ([[pixel]], {(True,): True}),
            ([[pixel]], {(True,)}),
            ([{pixel: True}], [[True]]),
            ([{pixel}], [[True]]),
            ([[pixel]], [{False: True}]),
            ([[pixel]], [{True}]),
            ([[{0.: 9, .5: 9, 1.: 9}]], [[True]]),
            ([[{0., .5, 1.}]], [[True]]),
        ]
        for pixels, mask in cases:
            with self.subTest(pixels=pixels, mask=mask), self.assertRaises(ValueError):
                swatch_metrics(pixels, mask)

    def test_ordered_tuple_inputs(self):
        result = swatch_metrics((((0., .5, 1.),),), ((True,),))
        self.assertEqual(result['clipped_channels'], [0, 0, 1])
        self.assertEqual([h[i] for h, i in zip(result['histograms'], (0, 128, 255))], [1, 1, 1])
