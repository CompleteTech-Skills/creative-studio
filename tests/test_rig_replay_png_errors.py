"""Replay PNG validation using Pillow directly, without a renderer worker."""
from io import BytesIO
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch
import zlib

from PIL import Image, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import physics_backends as p
from physics_rigid_render import _png


def second_header(png, side):
    data = struct.pack('>IIBBBBB', side, side, 8, 6, 0, 0, 0)
    kind = b'IHDR'
    chunk = struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    return png[:33] + chunk + png[33:]


class ReplayPngErrorsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stream = BytesIO()
        Image.new('RGBA', (128, 128), (1, 2, 3, 4)).save(stream, format='PNG')
        cls.valid = stream.getvalue()

    def test_valid_preview_is_accepted(self):
        limit = Image.MAX_IMAGE_PIXELS
        self.assertIsNone(_png(self.valid))
        self.assertEqual(Image.MAX_IMAGE_PIXELS, limit)

    def test_oversized_second_headers_fail_before_decoding(self):
        limit = Image.MAX_IMAGE_PIXELS
        for side in (4096, 20000):
            with self.subTest(side=side), patch.object(PngImagePlugin.PngImageFile, 'load',
                                                       side_effect=AssertionError('decoded pixels')) as load:
                with self.assertRaises(p.BackendError) as caught:
                    _png(second_header(self.valid, side))
                self.assertEqual(caught.exception.report['code'], 'PHYSICS_REPLAY_FAILED')
                load.assert_not_called()
                self.assertEqual(Image.MAX_IMAGE_PIXELS, limit)

    def test_interrupts_and_memory_errors_propagate(self):
        for error in (KeyboardInterrupt, SystemExit, MemoryError):
            with self.subTest(error=error), patch.object(Image, 'open', side_effect=error):
                with self.assertRaises(error):
                    _png(self.valid)


if __name__ == '__main__':
    unittest.main()
