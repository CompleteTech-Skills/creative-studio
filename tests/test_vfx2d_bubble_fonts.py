import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageChops, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import bubble_truetype
import vfx2d_bubbles as bubbles


def fixture():
    # Make a deterministic Unicode cmap over real TrueType outlines, without system fonts.
    data = ImageFont.load_default(size=20).font_bytes
    tables = {}
    for i in range(struct.unpack_from('>H', data, 4)[0]):
        tag, checksum, offset, size = struct.unpack_from('>4sIII', data, 12 + 16*i)
        tables[tag] = (checksum, data[offset:offset+size])
    glyphs = bubble_truetype._mapping(tables[b'cmap'][1], set(map(ord, ' Ae')))
    mapping = {' ': glyphs[32], 'é': glyphs[101], 'Ω': glyphs[65], 'Ж': glyphs[65],
               '你': glyphs[65], '好': glyphs[101], '日': glyphs[65], '本': glyphs[101]}
    groups = b''.join(struct.pack('>III', ord(c), ord(c), g) for c, g in sorted(mapping.items()))
    sub = struct.pack('>HHIII', 12, 0, 16 + len(groups), 0, len(mapping)) + groups
    tables[b'cmap'] = (0, struct.pack('>HHHHI', 0, 1, 3, 10, 12) + sub)
    offset = 12 + 16 * len(tables)
    directory, body = b'', b''
    for tag, (checksum, value) in tables.items():
        padding = (-len(value)) % 4
        directory += struct.pack('>4sIII', tag, checksum, offset, len(value))
        body += value + bytes(padding)
        offset += len(value) + padding
    return data[:4] + struct.pack('>HHHH', len(tables), 0, 0, 0) + directory + body


class FontBubbles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'fixture.ttf'
        self.data = fixture()
        self.path.write_bytes(self.data)
        self.options = dict(frame=(320, 200), bubble_rect=(30, 20, 220, 130), speaker_xy=(280, 180))

    def test_render_write_and_cli(self):
        svg, image, record = bubbles.render_bubble('é Ω Ж', font=self.path, **self.options)
        self.assertEqual(image.mode, 'RGBA')
        self.assertEqual(record['font'], {'name': 'fixture.ttf', 'sha256': hashlib.sha256(self.data).hexdigest()})
        self.assertNotIn('<text', svg)
        self.assertNotIn('base64', svg)
        self.assertGreaterEqual(svg.count('<path '), 3)
        dest = Path(self.tmp.name) / 'output'
        bubbles.write_bubble(dest, 'é Ω Ж', font=self.path, **self.options)
        self.assertEqual(json.loads((dest / 'bubble.json').read_text())['font'], record['font'])
        result = subprocess.run([sys.executable, bubbles.__file__, '--text', 'é Ω Ж', '--font', str(self.path),
                                 '--frame', '320x200', '--rect', '30,20,220,130', '--speaker', '280,180',
                                 '--output', str(Path(self.tmp.name) / 'cli')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cjk_wrap_preserves_characters(self):
        text = '你好日本你好日本你好日本'
        _, _, record = bubbles.render_bubble(text, font=self.path, font_size=28, **self.options)
        self.assertGreater(len(record['lines']), 1)
        self.assertEqual(''.join(record['lines']), text)

    def test_refuses_missing_and_shaping(self):
        for text, error in [('Z', r'U\+005A'), ('مرحبا', 'right-to-left|shaping'),
                            ('e\u0301', 'shaping'), ('क', 'shaping')]:
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, error):
                bubbles.render_bubble(text, font=self.path, **self.options)

    def test_rendered_glyphs_match_freetype(self):
        loaded = bubble_truetype.load_font(self.path, 'éΩЖ你好日本 ')
        ref = ImageFont.truetype(io.BytesIO(self.data), 200, layout_engine=ImageFont.Layout.BASIC)
        for char in 'éΩЖ你好日本':
            with self.subTest(char=char):
                rings = bubbles._letter_rings([char], bubbles.Rect(0, 0, 400, 400), loaded, 200, 0, 0)
                actual = bubbles._mask((400, 400), bubbles._letter_shapes(rings))
                expected = Image.new('L', (400, 400))
                ImageDraw.Draw(expected).text((100, 300), char, fill=255, font=ref, anchor='ls')
                self.assertAlmostEqual(loaded.widths[char] * 200 / loaded.unit, ref.getlength(char), delta=2)
                self.assertAlmostEqual(sum(actual.tobytes()) / sum(expected.tobytes()), 1, delta=.05)
                a, b = actual.getbbox(), expected.getbbox()
                self.assertAlmostEqual(a[2] - a[0], b[2] - b[0], delta=2)
                self.assertAlmostEqual(a[3] - a[1], b[3] - b[1], delta=2)
                aligned = Image.new('L', (400, 400))
                aligned.paste(expected.crop(b), a[:2])
                difference = sum(ImageChops.difference(actual, aligned).tobytes())
                self.assertLess(difference / sum(actual.tobytes()), .15)

    def test_default_is_identical_with_explicit_none(self):
        first = bubbles.render_bubble('Hello', **self.options)
        second = bubbles.render_bubble('Hello', font=None, **self.options)
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[1].tobytes(), second[1].tobytes())
        self.assertEqual(first[2], second[2])

    def test_punctuation_and_word_boundaries(self):
        widths = dict.fromkeys('你好日本（） abc', 10)
        lines = bubbles._wrap_selected([['你（好）日本', 'abc']], widths, 30)
        self.assertEqual(lines, ['你', '（好）', '日本', 'abc'])
        self.assertIsNone(bubbles._wrap_selected([['abc']], widths, 20))

    def test_damaged_file_refused(self):
        self.path.write_bytes(self.data[:100])
        with self.assertRaisesRegex(ValueError, 'damaged'):
            bubbles.render_bubble('é', font=self.path, **self.options)
