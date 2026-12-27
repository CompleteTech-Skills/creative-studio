import json
import subprocess
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from bridge_2d_identity_extract import extract_reference, srgb_to_linear


class ExtractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'reference.png'

    def save(self, image):
        image.save(self.path)
        return self.path

    def test_asymmetric_bounds_visible_histogram_and_identity_priority(self):
        image = Image.new('RGBA', (8, 9), (4, 5, 6, 0))
        image.putpixel((2, 1), (255, 0, 0, 255))
        image.putpixel((4, 5), (0, 0, 255, 1))
        image.putpixel((3, 4), (255, 0, 0, 128))
        self.save(image)
        before = self.path.read_bytes()
        result = extract_reference(self.path, {'coat': '#808080'})
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(result['bounds'], [2, 1, 5, 6])
        self.assertEqual(result['aspect_ratio'], 3 / 5)
        self.assertEqual(result['bottom_margin_pixels'], 3)
        self.assertEqual(result['histogram'], [dict(hex='#FF0000', count=2), dict(hex='#0000FF', count=1)])
        self.assertEqual(result['suggested_colors'][0]['hex'], '#808080')
        self.assertEqual(result['suggested_colors'][0]['name'], 'coat')
        self.assertAlmostEqual(result['suggested_colors'][0]['linear_srgb'][0], 0.2158605001)
        self.assertIn('advisory', result['notice'].lower())

    def test_single_pixel_and_tie_order(self):
        image = Image.new('RGBA', (4, 3), (0, 0, 0, 0))
        image.putpixel((3, 2), (0, 255, 0, 255))
        result = extract_reference(self.save(image))
        self.assertEqual(result['bounds'], [3, 2, 4, 3])
        self.assertEqual(result['aspect_ratio'], 1)
        self.assertEqual(result['bottom_margin_pixels'], 0)
        image.putpixel((0, 0), (0, 0, 255, 255))
        result = extract_reference(self.save(image))
        self.assertEqual([v['hex'] for v in result['histogram']], ['#0000FF', '#00FF00'])
        self.assertEqual([v['hex'] for v in result['suggested_colors']], ['#0000FF', '#00FF00'])

    def test_16_bit_rgba_is_rejected_before_alpha_is_lost(self):
        def chunk(kind, data):
            return (struct.pack('>I', len(data)) + kind + data +
                    struct.pack('>I', zlib.crc32(kind + data)))

        header = struct.pack('>IIBBBBB', 1, 2, 16, 6, 0, 0, 0)
        # Opaque red followed by blue with alpha 1/65535.
        pixels = (b'\x00' + struct.pack('>4H', 65535, 0, 0, 65535) +
                  b'\x00' + struct.pack('>4H', 0, 0, 65535, 1))
        signature = b'\x89PNG\r\n\x1a\n'
        ihdr = chunk(b'IHDR', header)
        rest = chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b'')
        self.path.write_bytes(signature + ihdr + rest)
        with Image.open(self.path) as image:
            self.assertEqual(image.mode, 'RGBA')
            self.assertEqual(image.getpixel((0, 1))[3], 0)
        with self.assertRaisesRegex(ValueError, '8-bit RGBA'):
            extract_reference(self.path)

        # A second IHDR can cause Pillow to replace the header it first read.
        first_header = struct.pack('>IIBBBBB', 1, 2, 8, 6, 0, 0, 0)
        self.path.write_bytes(signature + chunk(b'IHDR', first_header) + ihdr + rest)
        with self.assertRaisesRegex(ValueError, 'IHDR'):
            extract_reference(self.path)

    def test_png_color_declarations(self):
        self.save(Image.new('RGBA', (1, 1), (128, 128, 128, 255)))
        original = self.path.read_bytes()

        def chunk(kind, data):
            return (struct.pack('>I', len(data)) + kind + data +
                    struct.pack('>I', zlib.crc32(kind + data)))

        def with_chunks(*chunks):
            self.path.write_bytes(original[:33] + b''.join(chunks) + original[33:])

        # The midtone is already linear; matching it to #808080 would be wrong.
        incompatible = [
            (b'gAMA', struct.pack('>I', 100000)),
            (b'cHRM', struct.pack('>8I', 31270, 32900, 68000, 32000, 26500, 69000, 15000, 6000)),
            (b'cICP', bytes((1, 8, 0, 1))),
            (b'iCCP', b'profile\0\0' + zlib.compress(b'unknown profile')),
            (b'mDCV', bytes(24)),
            (b'cLLI', bytes(8)),
        ]
        for kind, value in incompatible:
            with self.subTest(kind=kind):
                with_chunks(chunk(kind, value))
                with self.assertRaisesRegex(ValueError, 'convert .*sRGB'):
                    extract_reference(self.path, {'coat': '#808080'})
        # Explicit sRGB and conventional equivalent declarations remain usable.
        with_chunks(chunk(b'sRGB', b'\x00'), chunk(b'gAMA', struct.pack('>I', 45455)),
                    chunk(b'cHRM', struct.pack('>8I', 31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000)),
                    chunk(b'cICP', bytes((1, 13, 0, 1))))
        result = extract_reference(self.path, {'coat': '#808080'})
        self.assertEqual(result['histogram'], [{'hex': '#808080', 'count': 1}])
        self.assertEqual(len(result['suggested_colors']), 1)
        self.assertAlmostEqual(result['suggested_colors'][0]['linear_srgb'][0], 0.2158605001)
        # Conflicting or malformed declarations must never be silently ignored.
        with_chunks(chunk(b'gAMA', struct.pack('>I', 45455)), chunk(b'gAMA', struct.pack('>I', 100000)))
        with self.assertRaises(ValueError):
            extract_reference(self.path)
        with_chunks(chunk(b'gAMA', b'\x00'))
        with self.assertRaises(ValueError):
            extract_reference(self.path)

    def test_empty_rejected(self):
        with self.assertRaisesRegex(ValueError, 'visible'):
            extract_reference(self.save(Image.new('RGBA', (2, 2), (1, 2, 3, 0))))

    def test_linear_conversion_and_bad_input(self):
        self.assertAlmostEqual(srgb_to_linear('#808080')[0], 0.2158605001)
        self.assertEqual(srgb_to_linear('#00FF00'), [0.0, 1.0, 0.0])
        for bad in ('#fff', '#GG0000', '123456'):
            with self.assertRaises(ValueError):
                srgb_to_linear(bad)
        with self.assertRaises(ValueError):
            extract_reference(self.save(Image.new('RGB', (1, 1), 'red')))

    def test_read_limits_and_animated_rejection(self):
        self.save(Image.new('RGBA', (2, 2), (1, 2, 3, 255)))
        with patch('bridge_2d_identity_extract.MAX_SOURCE_BYTES', 8):
            with self.assertRaisesRegex(ValueError, 'byte limit'):
                extract_reference(self.path)
        with patch('bridge_2d_identity_extract.MAX_SOURCE_PIXELS', 3):
            with self.assertRaisesRegex(ValueError, 'pixel limit'):
                extract_reference(self.path)
        frames = [Image.new('RGBA', (1, 1), (i, 0, 0, 255)) for i in (1, 2)]
        frames[0].save(self.path, save_all=True, append_images=frames[1:])
        with self.assertRaisesRegex(ValueError, 'single-frame'):
            extract_reference(self.path)

    def test_cli(self):
        self.save(Image.new('RGBA', (1, 1), (128, 128, 128, 255)))
        proc = subprocess.run([sys.executable, str(ROOT / 'scripts/bridge_2d_identity_extract.py'), str(self.path)], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(proc.stdout)['bounds'], [0, 0, 1, 1])


if __name__ == '__main__':
    unittest.main()
