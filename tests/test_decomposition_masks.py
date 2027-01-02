"""Run-length encoding accepts only single-channel ownership masks."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from decomposition_masks import decode_mask, mask_to_runs


class MaskRunTests(unittest.TestCase):
    def test_images_that_are_not_single_channel_masks_are_rejected(self):
        # Fully transparent, but with leftover red in RGB: not an ownership mask.
        with self.assertRaisesRegex(ValueError, 'single-channel 1/L, not RGBA'):
            mask_to_runs(Image.new('RGBA', (32, 32), (255, 0, 0, 0)))
        for mode in ('RGB', 'LA', 'P', 'I', 'F'):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'single-channel 1/L, not ' + mode):
                mask_to_runs(Image.new(mode, (32, 32)))

    def test_grayscale_and_one_bit_masks_roundtrip_losslessly(self):
        size = (13, 5)  # Width is not a multiple of eight, so mode 1 rows are padded.
        scattered = Image.new('L', size)
        for xy in ((0, 0), (12, 0), (3, 1), (4, 1), (8, 1), (0, 4), (11, 4), (12, 4)):
            scattered.putpixel(xy, 255)
        runs = [[0, 0, 1], [0, 12, 13], [1, 3, 5], [1, 8, 9], [4, 0, 1], [4, 11, 13]]
        full = Image.new('L', size, 255), [[y, 0, 13] for y in range(5)]
        empty = Image.new('L', size), []
        for name, (mask, expected) in (('scattered', (scattered, runs)), ('full', full), ('empty', empty)):
            for mode in ('L', '1'):
                with self.subTest(mask=name, mode=mode):
                    actual = mask_to_runs(mask.convert(mode))
                    self.assertEqual(actual, expected)
                    decoded = decode_mask({'runs': actual}, size)
                    self.assertEqual(decoded.mode, 'L')
                    self.assertEqual(decoded.tobytes(), mask.tobytes())

    def test_many_duplicate_seeds_select_polygon_split_regions_with_bounded_mask_reads(self):
        size = (7, 3)
        image = Image.new('RGBA', size, (0, 0, 0, 255))
        # The matching row is one connected region until the polygon clips its
        # middle pixel away, leaving two separately selectable components.
        for x in range(5):
            image.putpixel((x, 0), (100, 120, 140, 255))
        values = ['#64788C']
        within = [[[0, 0], [1, 0], [1, 1], [0, 1]],
                  [[3, 0], [4, 0], [4, 1], [3, 1]]]

        def decode_and_count(seeds):
            original_tobytes = Image.Image.tobytes
            full_mask_reads = []

            def counted_tobytes(mask, *args, **kwargs):
                if mask.size == size and mask.mode == 'L':
                    full_mask_reads.append(mask.size)
                return original_tobytes(mask, *args, **kwargs)

            selection = {'values': values, 'within': within, 'seeds': seeds}
            with patch.object(Image.Image, 'tobytes', counted_tobytes):
                result = decode_mask({'colors': selection}, size, image=image)
            expected = ([(0, 0), (1, 0)] if len(set(map(tuple, seeds))) == 1 else
                        [(0, 0), (1, 0), (3, 0), (4, 0)])
            self.assertEqual(result.tobytes(), bytes(
                255 if (x, y) in expected else 0 for y in range(3) for x in range(7)))
            return len(full_mask_reads)

        one_seed_reads = decode_and_count([[0, 0]])
        many_seed_reads = decode_and_count([[0, 0], [4, 0]] * 512)
        self.assertLessEqual(one_seed_reads, 2)
        self.assertEqual(many_seed_reads, one_seed_reads)

    def test_seed_limit_and_out_of_canvas_points_keep_existing_errors(self):
        size = (2, 1)
        image = Image.new('RGBA', size, (100, 120, 140, 255))
        colors = {'values': ['#64788C']}
        with self.assertRaisesRegex(ValueError, 'color seeds require 1..1024 source pixel points'):
            decode_mask({'colors': {**colors, 'seeds': [[0, 0]] * 1025}}, size, image=image)
        with self.assertRaisesRegex(ValueError, 'color seeds must be integer pixel coordinates inside canvas'):
            decode_mask({'colors': {**colors, 'seeds': [[2, 0]]}}, size, image=image)


if __name__ == '__main__':
    unittest.main()
