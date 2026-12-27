import hashlib
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from bubble_truetype import load_font


def pack(fmt, *values):
    return struct.pack('>' + fmt, *values)


def simple():
    return pack('hhhhhHHH', 1, 0, 0, 100, 100, 2, 0, 0x3133) + bytes([0x27, 100, 100, 100])


def compound(target=1, count=2):
    return pack('hhhhh', -1, 0, 0, 200, 100) + b''.join(
        pack('HHhh', 0x23 if i < count - 1 else 3, target, i * 100, 0) for i in range(count))


def font(glyphs, fmt=12):
    offsets = [0]
    for glyph in glyphs:
        offsets.append(offsets[-1] + len(glyph))
    head = bytearray(54); struct.pack_into('>H', head, 18, 1000); struct.pack_into('>h', head, 50, 1)
    hhea = bytearray(36); struct.pack_into('>H', hhea, 34, len(glyphs))
    maxp = pack('IH', 0x10000, len(glyphs))
    if fmt == 12:
        sub = pack('HHIII', 12, 0, 28, 0, 1) + pack('III', 65, 65, len(glyphs)-1)
    else:
        sub = pack('HHHHHHH', 4, 32, 0, 4, 4, 1, 0) + pack('HHH', 65, 65535, 0) + pack('HH', 65, 65535) + pack('HH', (len(glyphs)-1-65) % 65536, 1) + pack('HH', 0, 0)
    tables = {b'head': bytes(head), b'hhea': bytes(hhea), b'maxp': maxp,
              b'hmtx': pack('Hh', 500, 0) * len(glyphs), b'loca': pack('I' * len(offsets), *offsets),
              b'glyf': b''.join(glyphs), b'cmap': pack('HHHHI', 0, 1, 3, 10 if fmt == 12 else 1, 12) + sub}
    at = 12 + 16 * len(tables); directory = b''; body = b''
    for tag, value in tables.items():
        directory += pack('4sIII', tag, 0, at, len(value)); body += value; at += len(value)
    return pack('IHHHH', 0x10000, len(tables), 0, 0, 0) + directory + body


class TrueTypeTests(unittest.TestCase):
    def read(self, data, chars='A'):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / 'font.ttf'; path.write_bytes(data)
            return load_font(path, chars)

    def test_formats_and_repeated_components(self):
        for fmt in (4, 12):
            data = font([b'', simple(), compound()], fmt)
            result = self.read(data)
            self.assertEqual(result.unit, 1000)
            self.assertEqual(result.widths['A'], 500)
            self.assertEqual(result.name, 'font.ttf')
            self.assertEqual(result.sha256, hashlib.sha256(data).hexdigest())
            self.assertEqual(len(result.outlines['A']), 2)
            self.assertEqual(result.outlines['A'][1].start[0] - result.outlines['A'][0].start[0], 100)

    def test_damaged_and_missing(self):
        for data in (b'ttcf' + bytes(20), font([b'', simple()])[:-1], font([b'', compound(1, 1)]), font([b'', simple()[:12]])):
            with self.subTest(data=data[:8]), self.assertRaises(ValueError):
                self.read(data)
        with self.assertRaisesRegex(ValueError, 'U\\+0042'):
            self.read(font([b'', simple()]), 'B')

    def test_transforms_and_point_attachment(self):
        scaled = (pack('hhhhh', -1, 0, 0, 200, 100) +
                  pack('HHhh', 0x2b, 1, 20, 10) + pack('h', 8192) +
                  pack('HHHH', 1, 1, 1, 0))
        result = self.read(font([b'', simple(), scaled]))
        first, second = result.outlines['A']
        self.assertEqual(first.start, (20, 10))
        self.assertEqual(second.start, (70, 10))

    def test_expansion_and_invalid_offsets(self):
        glyphs = [b'', simple()]
        for index in range(2, 19):
            glyphs.append(compound(index - 1))
        with mock.patch('bubble_truetype.MAX_EXPANSION', 1000):
            with self.assertRaisesRegex(ValueError, 'limit'):
                self.read(font(glyphs))
        data = bytearray(font([b'', simple()]))
        struct.pack_into('>I', data, 20, len(data) + 1)
        with self.assertRaisesRegex(ValueError, 'damaged'):
            self.read(data)

    def test_oversized(self):
        with self.assertRaisesRegex(ValueError, 'size|large|limit'):
            self.read(bytes(17 * 1024 * 1024))

    def test_pillow_default_simple_outline(self):
        try:
            from PIL import ImageFont
            data = ImageFont.load_default(size=20).font_bytes
        except (ImportError, AttributeError):
            self.skipTest('Pillow bundled TrueType font unavailable')
        import vfx2d_bubbles
        expected = vfx2d_bubbles._font()
        actual = self.read(data)
        self.assertEqual(actual.widths['A'], expected.widths['A'])
        self.assertEqual(actual.outlines['A'], expected.outlines['A'])
        from PIL import Image, ImageDraw
        import io
        size = 200
        reference = ImageFont.truetype(io.BytesIO(data), size, layout_engine=ImageFont.Layout.BASIC)
        shapes = vfx2d_bubbles._letter_rings(['A'], vfx2d_bubbles.Rect(0, 0, 400, 400), actual, size, 0, 0)
        drawn = vfx2d_bubbles._mask((400, 400), vfx2d_bubbles._letter_shapes(shapes))
        expected_image = Image.new('L', (400, 400))
        ImageDraw.Draw(expected_image).text((100, 300), 'A', fill=255, font=reference, anchor='ls')
        self.assertAlmostEqual(sum(drawn.tobytes()) / sum(expected_image.tobytes()), 1, delta=.05)
