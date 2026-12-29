"""Independent PNG integrity controls for the public Render3D verifier."""
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from render3d_contracts import Render3DError
from render3d_verify import verify_image


def chunk(kind, payload):
    return (struct.pack('>I', len(payload)) + kind + payload
            + struct.pack('>I', zlib.crc32(payload, zlib.crc32(kind)) & 0xffffffff))


def tiny_png(width=2, height=1, compressed=None):
    # Two opaque RGB pixels; PNG scanlines each start with filter byte zero.
    rows = b'\x00\xff\x20\x10\x40\x80\x60'
    if compressed is None:
        compressed = zlib.compress(rows)
    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
            + chunk(b'IDAT', compressed) + chunk(b'IEND', b''))


class RenderPngIntegrityTests(unittest.TestCase):
    def test_workflow_selects_this_render3d_module(self):
        workflow = (ROOT / '.github/workflows/render3d-verification.yml').read_text(encoding='utf-8')
        self.assertTrue(Path(__file__).name.startswith('test_render3d_'))
        self.assertIn(f'"{Path(__file__).name}"', workflow)

    def test_png_crc_compressed_stream_and_advertised_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'tiny.png'
            options = dict(output=dict(format='png', bit_depth=8, color_space='srgb',
                                       alpha='opaque', passes=['combined']),
                           resolution=[2, 1])

            path.write_bytes(tiny_png())
            report = verify_image(path, **options)
            self.assertEqual(report['resolution'], [2, 1])

            valid = tiny_png()
            # Corrupt the stored CRC while leaving the compressed stream intact.
            idat_start = valid.index(b'IDAT')
            length = struct.unpack('>I', valid[idat_start - 4:idat_start])[0]
            data_at = idat_start + 4
            damaged_crc = bytearray(valid)
            damaged_crc[data_at + length] ^= 0x01
            path.write_bytes(damaged_crc)
            with self.assertRaisesRegex(Render3DError, 'PNG CRC mismatch'):
                verify_image(path, **options)

            # Truncate the zlib stream and rebuild the chunk CRC, isolating the
            # decompressor/end-of-stream integrity check from the CRC check.
            compressed = zlib.compress(b'\x00\xff\x20\x10\x40\x80\x60')
            path.write_bytes(tiny_png(compressed=compressed[:-2]))
            with self.assertRaises(Render3DError):
                verify_image(path, **options)

            # The image is valid at 2x1 but does not match the requested 3x1.
            path.write_bytes(valid)
            with self.assertRaisesRegex(Render3DError, 'PNG dimensions or precision differ from request'):
                verify_image(path, **dict(options, resolution=[3, 1]))
