import hashlib
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
import bubble_truetype
from bubble_truetype import load_font


def pack(fmt, *values):
    return struct.pack('>' + fmt, *values)


def simple():
    return pack('hhhhhHHH', 1, 0, 0, 100, 100, 2, 0, 0x3133) + bytes([0x27, 100, 100, 100])


def compound(target=1, count=2):
    return pack('hhhhh', -1, 0, 0, 200, 100) + b''.join(
        pack('HHhh', 0x23 if i < count - 1 else 3, target, i * 100, 0) for i in range(count))


def subtable(glyph, fmt, code, array=None):
    if fmt == 12:
        sub = pack('HHIII', 12, 0, 28, 0, 1) + pack('III', code, code, glyph)
    else:
        extra = b'' if array is None else pack('H', array)
        sub = (pack('HHHHHHH', 4, 32 + len(extra), 0, 4, 4, 1, 0) +
               pack('HHH', code, 65535, 0) + pack('HH', code, 65535) +
               pack('HH', (glyph-code) % 65536, 1) +
               pack('HH', 4 if extra else 0, 0) + extra)
    return sub


def font(glyphs, fmt=12, *, code=65, array=None, metrics=None, vertical=None, first_map=b''):
    offsets = [0]
    for glyph in glyphs:
        offsets.append(offsets[-1] + len(glyph))
    head = bytearray(54); struct.pack_into('>H', head, 18, 1000); struct.pack_into('>h', head, 50, 1)
    hhea = bytearray(36)
    struct.pack_into('>hh', hhea, 4, 800, -200)
    wide = len(metrics)//2 - len(glyphs) if metrics else len(glyphs)
    struct.pack_into('>H', hhea, 34, wide)
    maxp = pack('IH', 0x10000, len(glyphs))
    sub = subtable(len(glyphs)-1, fmt, code, array)
    cmap = pack('HH', 0, 2 if first_map else 1)
    if first_map:
        cmap += pack('HHI', 0, 3, 20)
    cmap += pack('HHI', 3, 10 if fmt == 12 else 1, len(cmap)+8+len(first_map))
    cmap += first_map + sub
    tables = {b'head': bytes(head), b'hhea': bytes(hhea), b'maxp': maxp,
              b'hmtx': metrics or pack('Hh', 500, 0) * len(glyphs), b'loca': pack('I' * len(offsets), *offsets),
              b'glyf': b''.join(glyphs), b'cmap': cmap}
    if vertical:
        tables[b'vhea'] = bytes(34) + pack('H', len(glyphs))
        tables[b'vmtx'] = vertical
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

    def test_compound_point_limit(self):
        data = font([b'', simple(), compound()])
        with mock.patch.object(bubble_truetype, 'MAX_POINTS', 5):
            with self.assertRaisesRegex(ValueError, 'point limit'):
                self.read(data)
        with mock.patch.object(bubble_truetype, 'MAX_POINTS', 6):
            self.assertEqual(len(self.read(data).outlines['A']), 2)

    def test_negative_composite_counts(self):
        expected = self.read(font([b'', simple(), compound()]))
        for count in (-2, -32768):
            glyph = pack('h', count) + compound()[2:]
            self.assertEqual(self.read(font([b'', simple(), glyph])).outlines, expected.outlines)

    def test_horizontal_origin(self):
        result = self.read(font([b'', simple()], metrics=pack('HhHh', 400, 0, 500, 20)))
        ring, = result.outlines['A']
        self.assertEqual(ring.start, (20, 0))
        self.assertEqual(ring.steps, ((120, 0), (20, 100), (20, 0)))
        self.assertEqual(result.widths['A'], 500)

    def test_origin_shifts_controls_and_implied_midpoint(self):
        curved = bytearray(simple())
        curved[15:17] = bytes([0x32, 0x26])  # Two consecutive off-curve points.
        result = self.read(font([b'', curved], metrics=pack('HhHh', 400, 0, 500, -15)))
        ring, = result.outlines['A']
        self.assertEqual(ring.start, (-15, 0))
        self.assertEqual(ring.steps, ((85, 0, 35, 50), (-15, 100, -15, 0)))

    def test_padded_components_share_buffer(self):
        padded = simple()[:12] + pack('H', 4096) + bytes(4096) + simple()[14:] + bytes(1024**2)
        data = font([b'', padded, compound(count=16)])
        checked = []
        original = bubble_truetype._slice

        def observe(buffer, at, size):
            part = original(buffer, at, size)
            if size == 4096:
                self.assertIsInstance(part, memoryview)
                checked.append(part.obj)
            return part

        with mock.patch.object(bubble_truetype, '_slice', observe):
            self.assertEqual(len(self.read(data).outlines['A']), 16)
        self.assertEqual(len(checked), 16)
        self.assertTrue(all(obj is checked[0] for obj in checked))

    def test_nested_use_my_metrics(self):
        inner = compound()[:10] + pack('HHhh', 0x223, 1, 0, 0) + compound()[-8:]
        outer = compound()[:10] + pack('HHhh', 0x203, 2, 0, 0)
        metrics = b''.join(pack('Hh', width, bearing) for width, bearing in
                           ((400, 0), (500, 20), (600, 30), (700, -10)))
        for parent, expected, x in ((outer, 500, 20), (compound(2, 1), 700, -10)):
            result = self.read(font([b'', simple(), inner, parent], metrics=metrics))
            self.assertEqual(result.widths['A'], expected)
            self.assertEqual(result.outlines['A'][0].start, (x, 0))

    def test_header_only_space(self):
        for tail in (b'', pack('H', 2) + bytes(2)):
            result = self.read(font([b'', bytes(10) + tail], code=32), ' ')
            self.assertEqual(result.outlines[' '], ())
            self.assertEqual(result.widths[' '], 500)
        for tail in (bytes(1), pack('H', 1)):
            with self.assertRaises(ValueError):
                self.read(font([b'', bytes(10) + tail], code=32), ' ')

    def test_single_unicode_map(self):
        glyphs = [b'', simple()]
        first = subtable(1, 4, 65)
        # Directory order breaks ties, but format 12 takes precedence.
        for fmt, present, missing in ((4, 'A', '0042'), (12, 'B', '0041')):
            with self.subTest(fmt=fmt):
                data = font(glyphs, fmt, code=66, first_map=first)
                self.assertEqual(self.read(data, present).widths[present], 500)
                with self.assertRaisesRegex(ValueError, missing):
                    self.read(data, 'AB')

    def test_zero_entry_blocks_fallback(self):
        data = font([b'', simple()], 4, first_map=subtable(1, 4, 65, array=0))
        with self.assertRaisesRegex(ValueError, 'no character'):
            self.read(data)

    def test_format4_zero(self):
        glyphs = [b'', simple()]
        self.assertEqual(self.read(font(glyphs, 4, code=0), '\0').widths['\0'], 500)
        with self.assertRaisesRegex(ValueError, 'no character'):
            self.read(font(glyphs, 4, code=0, array=0), '\0')

    def test_format4_array_bounds(self):
        glyphs = [b'', simple()]
        # The segment delta maps array value 65 to glyph 1.
        expected = self.read(font(glyphs, 4)).outlines
        self.assertEqual(self.read(font(glyphs, 4, array=65)).outlines, expected)

        for offset, end, entries in (
                (2, 65, (65,)),       # Points into the sentinel's offset word.
                (5, 65, (0, 0x4100)), # Unaligned, but reads 65 within the array.
                (4, 66, (65,))):      # Only the requested A fits, B is missing.
            sub = bytearray(subtable(1, 4, 65))
            sub.extend(pack('H' * len(entries), *entries))
            struct.pack_into('>H', sub, 2, len(sub))
            struct.pack_into('>H', sub, 14, end)
            struct.pack_into('>H', sub, 28, offset)
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, 'damaged font'):
                self.read(font(glyphs, 4, first_map=sub))

    def test_phantom_attachment(self):
        metrics = pack('HhHhHh', 400, 0, 500, 20, 600, 30)
        vertical = pack('HhHhHh', 800, 0, 900, 40, 1000, 60)

        def attach(parent, child):
            glyph = compound()[:-8] + pack('HHHHh', 9, 1, parent, child, 8192)
            return self.read(font([b'', simple(), glyph], metrics=metrics, vertical=vertical))

        for parent, child, start in ((0, 3, (40, 0)), (4, 0, (600, 0)),
                                     (3, 4, (-240, 0)), (5, 6, (30, 540)), (6, 5, (30, -910))):
            with self.subTest(parent=parent, child=child):
                rings = attach(parent, child).outlines['A']
                self.assertEqual(rings[1].start, start)
                self.assertEqual([len(r.steps) for r in rings], [3, 3])
        for args in ((7, 0), (0, 7)):
            with self.assertRaisesRegex(ValueError, 'point index'):
                attach(*args)

    def test_shared_advance_and_synthesized_vertical_phantoms(self):
        metrics = pack('Hhhh', 500, 0, -15, 30)
        for parent, child, expected in ((4, 3, (485, 0)), (5, 6, (30, 1000))):
            glyph = compound()[:-8] + pack('HHHH', 1, 1, parent, child)
            result = self.read(font([b'', simple(), glyph], metrics=metrics))
            self.assertEqual(result.outlines['A'][1].start, expected)

        # Even phantom points cannot anchor the very first component.
        invalid = compound()[:10] + pack('HHHH', 1, 1, 0, 3)
        with self.assertRaises(ValueError):
            self.read(font([b'', simple(), invalid]))

    def test_early_instruction_flag(self):
        glyph = compound()[:10] + pack('HHhh', 0x123, 1, 0, 0) + compound()[-8:]
        for tail in (b'', pack('H', 2) + bytes(1)):
            with self.assertRaises(ValueError):
                self.read(font([b'', simple(), glyph + tail]))
        result = self.read(font([b'', simple(), glyph + pack('H', 2) + bytes(2)]))
        self.assertEqual(len(result.outlines['A']), 2)

    def test_damaged_and_missing(self):
        for data in (b'ttcf' + bytes(20), font([b'', simple()])[:-1], font([b'', compound(1, 1)]), font([b'', simple()[:12]])):
            with self.subTest(data=data[:8]), self.assertRaises(ValueError):
                self.read(data)
        with self.assertRaisesRegex(ValueError, 'U\\+0042'):
            self.read(font([b'', simple()]), 'B')

    def test_conflicting_transform_sizes(self):
        for flags in (0x004B, 0x008B, 0x00C3, 0x00CB):
            with self.subTest(flags=hex(flags)):
                glyph = compound()[:10] + pack('HHhh', flags, 1, 20, 10)
                glyph += pack('h', 8192) if flags & 8 else pack('hh', 8192, 8192)
                with self.assertRaisesRegex(ValueError, 'conflicting transform'):
                    self.read(font([b'', simple(), glyph]))

    def test_component_offset_flags(self):
        for flags, start in ((0, (20, 10)), (0x0800, (10, 5)),
                             (0x1000, (20, 10)), (0x1800, (20, 10))):
            with self.subTest(flags=hex(flags)):
                glyph = compound()[:10] + pack('HHhhh', flags | 0x0B, 1, 20, 10, 8192)
                ring, = self.read(font([b'', simple(), glyph])).outlines['A']
                self.assertEqual(ring.start, start)
                self.assertEqual(ring.steps[0], (start[0] + 50, start[1]))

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

    def test_directory_loads_close_descriptors(self):
        descriptors = pathlib.Path('/proc/self/fd')
        with tempfile.TemporaryDirectory() as folder:
            before = len(list(descriptors.iterdir())) if descriptors.is_dir() else None
            for _ in range(5):
                with self.assertRaises(ValueError):
                    load_font(folder, 'A')
            if before is not None:
                self.assertEqual(len(list(descriptors.iterdir())), before)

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
