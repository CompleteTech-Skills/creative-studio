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
            # Corrupt compressed image data without updating the stored CRC.
            idat_start = valid.index(b'IDAT')
            length = struct.unpack('>I', valid[idat_start - 4:idat_start])[0]
            data_at = idat_start + 4
            damaged_crc = bytearray(valid)
            damaged_crc[data_at + length // 2] ^= 0x01
            path.write_bytes(damaged_crc)
            with self.assertRaises(Render3DError):
                verify_image(path, **options)

            # Truncate the zlib stream and rebuild the chunk CRC, isolating the
            # decompressor/end-of-stream integrity check from the CRC check.
            compressed = zlib.compress(b'\x00\xff\x20\x10\x40\x80\x60')
            path.write_bytes(tiny_png(compressed=compressed[:-2]))
            with self.assertRaises(Render3DError):
                verify_image(path, **options)

            # Keep the payload valid but advertise a different width in IHDR.
            wrong_dimensions = bytearray(valid)
            ihdr_start = wrong_dimensions.index(b'IHDR') + 4
            wrong_dimensions[ihdr_start:ihdr_start + 4] = struct.pack('>I', 3)
            ihdr_payload = bytes(wrong_dimensions[ihdr_start:ihdr_start + 13])
            crc_at = ihdr_start + 13
            wrong_dimensions[crc_at:crc_at + 4] = struct.pack(
                '>I', zlib.crc32(ihdr_payload, zlib.crc32(b'IHDR')) & 0xffffffff)
            path.write_bytes(wrong_dimensions)
            with self.assertRaises(Render3DError):
                verify_image(path, **options)
