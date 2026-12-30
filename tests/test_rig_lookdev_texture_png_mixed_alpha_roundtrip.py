"""Mixed-channel PNG encoding regressions for integer and float RGBA pixels."""
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from PIL import Image
import lookdev_textures as textures


class MixedAlphaRoundtripTests(unittest.TestCase):
    def decoded_png(self, pixels, encoding):
        encoded = textures.encode_png(pixels, encoding=encoding)
        with Image.open(io.BytesIO(encoded)) as image:
            return np.asarray(image).copy()

    def test_int8_mixed_rgba_binary_channels_preserve_alpha(self):
        pixels = np.array([[[0, 1, 0, 1], [1, 0, 1, 0]]], dtype=np.int8)
        original = pixels.copy()
        expected = np.array([[[0, 255, 0, 255], [255, 0, 255, 0]]], dtype=np.uint8)

        for encoding in ('data', 'srgb'):
            with self.subTest(encoding=encoding):
                np.testing.assert_array_equal(self.decoded_png(pixels, encoding), expected)
                np.testing.assert_array_equal(pixels, original)

    def test_float32_mixed_rgba_values_have_independent_srgb_bytes(self):
        pixels = np.array([[[0.0, 0.5, 1.0, 0.25]]], dtype=np.float32)
        original = pixels.copy()

        np.testing.assert_array_equal(
            self.decoded_png(pixels, 'srgb'),
            np.array([[[0, 188, 255, 64]]], dtype=np.uint8),
        )
        np.testing.assert_array_equal(
            self.decoded_png(pixels, 'data'),
            np.array([[[0, 128, 255, 64]]], dtype=np.uint8),
        )
        np.testing.assert_array_equal(pixels, original)


if __name__ == '__main__':
    unittest.main()
