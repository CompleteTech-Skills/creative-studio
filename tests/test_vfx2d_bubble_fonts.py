import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ElementTree

if __package__:
    from .test_bubble_truetype import font as make_font, pack
else:
    from test_bubble_truetype import font as make_font, pack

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
    mapping.update(dict.fromkeys('スーパー時々一〇年〡〸，！？「」!026word', glyphs[65]))
    mapping['空'] = glyphs[32]  # A mapped character with the same empty outline as space.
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


def polygon(*contours):
    points = [point for contour in contours for point in contour]
    ends, count = [], 0
    for contour in contours:
        count += len(contour)
        ends.append(count - 1)
    data = pack('hhhhh', len(contours), 0, 0, 500, 500)
    data += pack('H' * len(ends), *ends) + pack('H', 0) + bytes([1]) * count
    for axis in zip(*points):
        data += pack('h' * count, *(b - a for a, b in zip((0,) + axis, axis)))
    return data


SQUARE = [(0, 0), (0, 500), (500, 500), (500, 0)]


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

    def test_wrap_after_cjk_closing_punctuation(self):
        for prefix in ('你好，', '「日」', '一日！？', '一日!', '時々'):
            for suffix in ('2026', 'word'):
                with self.subTest(prefix=prefix, suffix=suffix):
                    _, _, record = bubbles.render_bubble(prefix + suffix, font=self.path, font_size=40,
                        frame=(280, 260), bubble_rect=(0, 0, 180, 230), speaker_xy=(250, 230))
                    self.assertEqual(record['lines'], [prefix, suffix])
        text = '一一一日，word'
        self.assertEqual(bubbles._wrap_selected([[text]], dict.fromkeys(text, 10), 40),
                         ['一一一', '日，', 'word'])

    def test_wrap_shared_punctuation_in_mixed_words(self):
        for phrase in ('(2026)', '“word”', '‘word’', '2026!'):
            with self.subTest(phrase=phrase):
                text = '日本' + phrase + 'word'
                self.assertEqual(bubbles._wrap_selected([[text]], dict.fromkeys(text, 10), 60),
                                 ['日本', phrase, 'word'])
        for word in ('20.26', '1,200', 'don’t', '12:30', '‘don’t’'):
            with self.subTest(word=word):
                text = '日本' + word
                self.assertIsNone(bubbles._wrap_selected([[text]], dict.fromkeys(text, 10), (len(word) - 1) * 10))

    def test_wrap_fullwidth_numeric_separators(self):
        for number in ('１２．３４', '１，２００', '１２：３０', '12．３４', '１２:30'):
            with self.subTest(number=number):
                text = '日本' + number
                widths = dict.fromkeys(text, 10)
                self.assertIsNone(bubbles._wrap_selected([[text]], widths, 30))
                self.assertEqual(bubbles._wrap_selected([[text]], widths, 50), ['日本', number])

        for prefix, suffix in (('日本１，', 'word'), ('日本語：', '１２３４')):
            with self.subTest(prefix=prefix, suffix=suffix):
                text = prefix + suffix
                self.assertEqual(bubbles._wrap_selected([[text]], dict.fromkeys(text, 10), 40),
                                 [prefix, suffix])

    def test_wrap_consecutive_ideographic_numerals(self):
        for numeral in '〇〡〸':
            with self.subTest(numeral=numeral):
                text = '一' + numeral * 3 + '年'
                _, _, record = bubbles.render_bubble(text, font=self.path, font_size=40,
                    frame=(200, 260), bubble_rect=(0, 0, 110, 230), speaker_xy=(170, 230))
                self.assertEqual(record['lines'], ['一' + numeral, numeral * 2, '年'])

    def test_refuses_missing_and_shaping(self):
        for text, error in [('Z', r'U\+005A'), ('مرحبا', 'right-to-left|shaping'),
                            ('e\u0301', 'shaping'), ('क', 'shaping')]:
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, error):
                bubbles.render_bubble(text, font=self.path, **self.options)

    def test_refuses_empty_outline_except_for_space(self):
        _, _, record = bubbles.render_bubble('你 好', font=self.path, font_size=28, **self.options)
        self.assertEqual(record['lines'], ['你 好'])
        for text in ('你空', '你 空', '空'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, r'outline.*U\+7A7A'):
                bubbles.render_bubble(text, font=self.path, **self.options)

    def test_refuses_degenerate_outlines(self):
        # Map A to the square and B to a glyph with the same positive advance but no ink.
        cmap = pack('HHIII', 12, 0, 28, 0, 1) + pack('III', ord('A'), ord('B'), 1)
        for contours in (
            ([(0, 0)],),
            ([(0, 0), (250, 250), (500, 500)],),
            ([(0, 0), (500, 0)], [(500, 0), (500, 500)]),
            ([(0, 0), (500, 0), (500, 500), (500, 0)],),
            (SQUARE, SQUARE[::-1]),
        ):
            self.path.write_bytes(make_font([b'', polygon(SQUARE), polygon(*contours)], first_map=cmap))
            for text in ('B', 'ABA'):
                with self.subTest(contours=contours, text=text), self.assertRaisesRegex(ValueError, r'outline.*U\+0042'):
                    bubbles.render_bubble(text, font=self.path, **self.options)

    def test_point_contour_alongside_visible_ink(self):
        # The two lobes of this crossing contour have opposite signed areas.
        crossing = [(0, 0), (500, 500), (0, 500), (500, 0)]
        for outline in (SQUARE, crossing):
            with self.subTest(outline=outline):
                self.path.write_bytes(make_font([b'', polygon([(250, 250)], outline)]))
                _, image, _ = bubbles.render_bubble('A', font=self.path, font_size=40, **self.options)
                self.assertEqual(image.getpixel((125, 70))[:3], (17, 17, 17))

    def test_refuses_mapped_emoji_modifiers_before_font_lookup(self):
        for code in range(0x1F3FB, 0x1F400):
            with self.subTest(code=hex(code)):
                self.path.write_bytes(make_font([b"", polygon(SQUARE)], code=code))
                with mock.patch.object(bubble_truetype, "load_font", wraps=bubble_truetype.load_font) as load:
                    with self.assertRaisesRegex(ValueError, rf"unsupported shaping or symbols .*U\+{code:X}"):
                        bubbles.render_bubble(chr(code), font=self.path, font_size=40, **self.options)
                    load.assert_not_called()

    def test_rendered_glyphs_match_freetype(self):
        loaded = bubble_truetype.load_font(self.path, 'éΩЖ你好日本 ')
        ref = ImageFont.truetype(io.BytesIO(self.data), 200, layout_engine=ImageFont.Layout.BASIC)
        for char in 'éΩЖ你好日本':
            with self.subTest(char=char):
                rings = bubbles._letter_rings([char], bubbles.Rect(0, 0, 400, 400), loaded, 200, 0, 0)
                actual = bubbles._winding_mask((400, 400), rings)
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
        for word in ('20.26', 'don’t', '‘a’bc'):
            self.assertIsNone(bubbles._wrap_selected([[word]], dict.fromkeys(word, 10), 30))

    def test_wrap_before_cjk_opening_punctuation(self):
        for prefix, phrase in (('2026', '「日」'), ('word', '（本）'), ('abc', '『日』')):
            with self.subTest(prefix=prefix, phrase=phrase):
                text = prefix + phrase
                self.assertEqual(bubbles._wrap_selected([[text]], dict.fromkeys(text, 10), 40),
                                 [prefix, phrase])

    def test_adjacent_cjk_quotes_wrap_between_phrases(self):
        for text in ('「日」「本」', '（日）（本）', '『日』『本』', '(日)(本)'):
            with self.subTest(text=text):
                self.assertEqual(bubbles._wrap_selected([[text]], dict.fromkeys(text, 10), 30),
                                 [text[:3], text[3:]])

    def test_tall_glyph_lines_fit_and_remain_separate(self):
        tall = [(0, 0), (0, 1500), (500, 1500), (500, 0)]
        self.path.write_bytes(make_font([b'', polygon(tall)]))
        font = bubble_truetype.load_font(self.path, 'A')
        bounds = bubbles._selected_bounds(font, 'AA')
        paragraphs = [['A'], ['A']]
        area = bubbles.Rect(0, 0, 100, 150)
        size, lines, top, bottom = bubbles._fit(paragraphs, area, font, 40, bounds)
        rings = bubbles._letter_rings(lines, area, font, size, top, bottom, bounds)
        ys = [[y for ring in letter for step in (ring.start, *ring.steps) for y in step[1::2]]
              for letter in rings]
        self.assertGreater(min(ys[1]), max(ys[0]))
        self.assertAlmostEqual((min(ys[0]) + max(ys[1])) / 2, 75)
        with self.assertRaisesRegex(ValueError, 'does not fit'):
            bubbles._fit(paragraphs, bubbles.Rect(0, 0, 100, 120), font, 40, bounds)
        size, lines, top, bottom = bubbles._fit(paragraphs, bubbles.Rect(0, 0, 100, 120), font, None, bounds)
        self.assertLess(size, 40)
        rings = bubbles._letter_rings(lines, bubbles.Rect(0, 0, 100, 120), font, size, top, bottom, bounds)
        self.assertGreater(min(y for ring in rings[1] for step in (ring.start, *ring.steps) for y in step[1::2]),
                           max(y for ring in rings[0] for step in (ring.start, *ring.steps) for y in step[1::2]))

        svg, image, record = bubbles.render_bubble('A\nA', font=self.path, font_size=40,
            frame=(300, 300), bubble_rect=(0, 0, 240, 240), speaker_xy=(280, 280))
        self.assertEqual(record['lines'], ['A', 'A'])
        self.assertEqual(image.getpixel((120, 120))[:3], (255, 255, 255))
        self.assertEqual(image.getpixel((120, 90))[:3], (17, 17, 17))
        self.assertEqual(image.getpixel((120, 150))[:3], (17, 17, 17))
        area = bubbles._BODIES['speech'](bubbles.Rect(3, 3, 237, 237), 234).text
        rings = bubbles._letter_rings(record['lines'], area, font, 40, 1.5, 0, bounds)
        for letter in rings:
            path = bubbles._path([bubbles._round(ring) for ring in letter])
            self.assertIn('d="' + path + '"', svg)

    def test_overhangs_fit_and_center(self):
        options = dict(frame=(180, 180), bubble_rect=(0, 0, 100, 100), speaker_xy=(150, 150))
        for bearing in (-300, 300):
            with self.subTest(bearing=bearing):
                self.path.write_bytes(make_font([b'', polygon(SQUARE)], metrics=pack('HhHh', 500, 0, 500, bearing)))
                with self.assertRaisesRegex(ValueError, 'does not fit'):
                    bubbles.render_bubble('A', font=self.path, font_size=100, **options)
                for size in (70, None):
                    _, image, record = bubbles.render_bubble('A', font=self.path, font_size=size, **options)
                    actual = record['font_size']
                    self.assertLessEqual(actual * .8, 64)
                    xs = [x for x in range(6, 94) if image.getpixel((x, 50))[0] < 128]
                    self.assertAlmostEqual((min(xs) + max(xs) + 1) / 2, 50 + bearing * actual / 2000, delta=1)

    def test_positioned_overhang_forces_line_break(self):
        widths = dict.fromkeys('日本', 500)
        for bounds in ({'日': (-300, 500), '本': (0, 500)},
                       {'日': (0, 500), '本': (0, 800)}):
            self.assertEqual(bubbles._wrap_selected([['日本']], widths, 1000, bounds), ['日', '本'])

    def test_scanline_work_limit(self):
        with mock.patch.object(bubbles, '_MAX_CROSSINGS', 1, create=True):
            with self.assertRaisesRegex(ValueError, 'drawing limit'):
                bubbles.render_bubble('é', font=self.path, **self.options)

    def test_thin_glyph_without_samples_is_refused_before_publication(self):
        thin = [(0, 0), (0, 700), (16, 700), (16, 0)]
        cmap = (pack('HHIII', 12, 0, 40, 0, 2) + pack('III', ord('A'), ord('A'), 1) +
                pack('III', ord('I'), ord('I'), 2))
        metrics = pack('HhHhHh', 500, 0, 500, 0, 500, 242)
        self.path.write_bytes(make_font([b'', polygon(SQUARE), polygon(thin)], code=ord('I'),
                                        first_map=cmap, metrics=metrics))
        for text in ('I', 'AIA'):
            with self.subTest(text=text):
                dest = Path(self.tmp.name) / text
                with self.assertRaisesRegex(ValueError, r'no filled samples.*U\+0049'):
                    bubbles.write_bubble(dest, text, font=self.path, font_size=6, **self.options)
                self.assertFalse(dest.exists())

    def test_opposite_winding_overlapping_letters(self):
        cmap = pack('HHIII', 12, 0, 28, 0, 1) + pack('III', ord('A'), ord('B'), 1)
        glyphs = [b'', polygon(SQUARE), polygon(SQUARE[::-1])]
        # A ends at x=125.5. Even the narrowest overlap must cover that whole pixel
        # when the two letters' samples are combined before downsampling.
        options = dict(self.options, bubble_rect=(30, 20, 221, 130))
        for bearing, last_pixel in ((-500, 124), (-250, 134), (-5, 144)):
            metrics = pack('HhHhHh', 500, 0, 500, 0, 500, bearing)
            self.path.write_bytes(make_font(glyphs, first_map=cmap, metrics=metrics))
            svg, image, _ = bubbles.render_bubble('AB', font=self.path, font_size=40, **options)
            with self.subTest(bearing=bearing, output='PNG'):
                row = image.crop((106, 75, last_pixel + 1, 76))
                self.assertEqual(row.getcolors(), [(row.width, (17, 17, 17, 255))])
            with self.subTest(bearing=bearing, output='SVG'):
                letters = ElementTree.fromstring(svg).findall('{*}path')[2:]
                self.assertEqual(len(letters), 2)
                for letter in letters:
                    self.assertEqual(letter.get('fill'), '#111111')
                    self.assertEqual(letter.get('d').count('M'), 1)

    def test_compound_slash_survives_hole(self):
        box = polygon(SQUARE, [(150, 150), (350, 150), (350, 350), (150, 350)])
        slash = polygon([(0, 0), (0, 120), (380, 500), (500, 500), (500, 380), (120, 0)])
        compound = pack('hhhhh', -1, 0, 0, 500, 500) + pack('HHhhHHhh', 35, 1, 0, 0, 3, 2, 0, 0)
        data = make_font([b'', box, slash, compound], code=ord('Ø'))
        self.path.write_bytes(data)
        ref = ImageFont.truetype(io.BytesIO(data), 160, layout_engine=ImageFont.Layout.BASIC)
        expected = Image.new('L', (200, 200), 255)
        ImageDraw.Draw(expected).text((60, 140), 'Ø', fill=0, font=ref, anchor='ls')
        svg, image, _ = bubbles.render_bubble('Ø', font=self.path, font_size=160, ink='#000000',
            frame=(300, 300), bubble_rect=(0, 0, 200, 200), speaker_xy=(250, 250))
        letter, = ElementTree.fromstring(svg).findall('{*}path')[2:]
        self.assertEqual(letter.get('d').count('M'), 3)
        for point in [(100, 100), (94, 106), (87, 87)]:
            self.assertEqual(image.getpixel(point)[0], expected.getpixel(point))

    def test_japanese_spacing_marks(self):
        text = 'スーパー時々'
        bubbles.render_bubble(text, font=self.path, **self.options)
        self.assertEqual(bubbles._wrap_selected([[text]], dict.fromkeys(text, 10), 30),
                         ['スー', 'パー', '時々'])

    def test_repeated_curves_exceed_budget_before_fit(self):
        rings = bubble_truetype.load_font(self.path, 'é').outlines['é']
        cost = sum(1 + sum(bubbles._CURVE if len(step) == 4 else 1 for step in ring.steps)
                   for ring in rings)
        with mock.patch.object(bubbles, '_MAX_DRAW_POINTS', cost, create=True):
            bubbles.render_bubble('é', font=self.path, **self.options)
            with mock.patch.object(bubbles, '_fit', side_effect=AssertionError), self.assertRaisesRegex(ValueError, 'drawing limit'):
                bubbles.render_bubble('éé', font=self.path, **self.options)

    def test_damaged_file_refused(self):
        self.path.write_bytes(self.data[:100])
        with self.assertRaisesRegex(ValueError, 'damaged'):
            bubbles.render_bubble('é', font=self.path, **self.options)
