"""Run-length encoding accepts only single-channel ownership masks."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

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


if __name__ == '__main__':
    unittest.main()
