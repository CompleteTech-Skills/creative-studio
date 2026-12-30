"""Offline acceptance tests for color and seeded decomposition masks."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from decomposition_masks import decode_mask


class SeededColorMaskTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new('RGBA', (7, 3), (0, 0, 0, 255))
        # Two disconnected same-color islands, a max-channel delta of 2 at
        # the inclusive boundary, delta 3 just outside, and transparent match.
        for xy in ((0, 0), (1, 0), (5, 2), (6, 2)):
            self.image.putpixel(xy, (100, 120, 140, 255))
        self.image.putpixel((2, 0), (102, 120, 140, 255))
        self.image.putpixel((3, 0), (103, 120, 140, 255))
        self.image.putpixel((4, 0), (100, 120, 140, 0))
        self.original = self.image.copy()
        self.selection = {'values': ['#64788C'], 'tolerance': 2}

    def assert_pixels(self, mask, expected):
        self.assertEqual(mask.mode, 'L')
        self.assertEqual(mask.size, self.image.size)
        self.assertEqual(
            mask.tobytes(),
            bytes(255 if (x, y) in expected else 0 for y in range(3) for x in range(7)),
        )
        self.assertEqual(self.image.tobytes(), self.original.tobytes())

    def test_pixel_assertion_rejects_nonbinary_mask_values(self):
        for value in (1, 254):
            with self.subTest(value=value):
                mask = Image.new('L', self.image.size, 0)
                mask.putpixel((0, 0), value)
                with self.assertRaises(AssertionError):
                    self.assert_pixels(mask, [(0, 0)])

    def test_unseeded_selects_matching_opaque_pixels_in_both_regions(self):
        mask = decode_mask({'colors': self.selection}, self.image.size, image=self.image)
        self.assert_pixels(mask, [(0, 0), (1, 0), (2, 0), (5, 2), (6, 2)])
        self.assertEqual(self.image.tobytes(), self.original.tobytes())

    def test_one_seed_selects_only_its_connected_region(self):
        selection = {**self.selection, 'seeds': [[0, 0]]}
        mask = decode_mask({'colors': selection}, self.image.size, image=self.image)
        self.assert_pixels(mask, [(0, 0), (1, 0), (2, 0)])

    def test_two_seeds_select_both_disconnected_regions(self):
        selection = {**self.selection, 'seeds': [[0, 0], [5, 2]]}
        mask = decode_mask({'colors': selection}, self.image.size, image=self.image)
        self.assert_pixels(mask, [(0, 0), (1, 0), (2, 0), (5, 2), (6, 2)])

    def test_polygon_restriction_is_applied_before_seed_components(self):
        # A matching bridge at x=2 joins both sides before polygon clipping.
        for x in range(5):
            self.image.putpixel((x, 0), (100, 120, 140, 255))
        self.original = self.image.copy()
        within = [
            [[0, 0], [1, 0], [1, 1], [0, 1]],
            [[3, 0], [4, 0], [4, 1], [3, 1]],
        ]
        selection = {**self.selection, 'within': within}
        self.assert_pixels(
            decode_mask({'colors': selection}, self.image.size, image=self.image),
            [(0, 0), (1, 0), (3, 0), (4, 0)],
        )
        for seed, expected in (
                ([0, 0], [(0, 0), (1, 0)]),
                ([4, 0], [(3, 0), (4, 0)])):
            with self.subTest(seed=seed):
                seeded = {**selection, 'seeds': [seed]}
                mask = decode_mask({'colors': seeded}, self.image.size, image=self.image)
                self.assert_pixels(mask, expected)

    def test_seed_excluded_by_polygon_or_not_matching_color_fails(self):
        excluded = {**self.selection, 'within': [[[0, 0], [2, 0], [2, 1], [0, 1]]],
                    'seeds': [[5, 2]]}
        nonmatching = {**self.selection, 'seeds': [[3, 0]]}
        for selection in (excluded, nonmatching):
            with self.subTest(selection=selection), self.assertRaisesRegex(
                    ValueError, 'color seed does not match'):
                decode_mask({'colors': selection}, self.image.size, image=self.image)
        self.assertEqual(self.image.tobytes(), self.original.tobytes())


if __name__ == '__main__':
    unittest.main()
