"""Piano-roll output uses the native sequence's ticks and track identities."""
import io
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import midi_viz
from test_midi_contracts import meter, note, sequence, track


class PianoRollTest(unittest.TestCase):
    def test_narrow_legend_labels_match_in_svg_and_png(self):
        self.check_narrow_legend()

    @patch.object(ImageFont, 'core', None)
    def test_bitmap_legend_uses_ids_for_unencodable_names(self):
        self.assertIsInstance(ImageFont.load_default(), ImageFont.ImageFont)
        self.check_narrow_legend()

    def check_narrow_legend(self):
        prefix = 'w' * 63
        cases = [
            ('left', 'W' * 60 + 'L', 'left'),
            ('right', 'W' * 60 + 'R', 'right'),
            ('blank', '   ', 'blank'),
            ('first', 'Same', 'first'),
            ('second', ' Same ', 'second'),
            ('third', 'blank', 'third'),
            ('solo', 'Flute', 'Flute'),
            (prefix + 'a', None, '#8 ...wwwwwwwwwa'),
            (prefix + 'b', None, '#9 ...wwwwwwwwwb'),
            ('x' + prefix, None, '#10 ...wwwwwwwww'),
            ('y' + prefix, None, '#11 ...wwwwwwwww'),
            ('extra', '#10 ...wwwwwwwww', 'extra'),
            ('keys', '鍵盤', 'keys 鍵盤'),
            ('organ', 'Orgue é', 'organ Orgue é'),
            (prefix + 'c', '琴', '#15 ...wwwwwwwwc'),
        ]
        tracks = [dict(track(key, note(pitch=60 + i)), name=name)
                  for i, (key, name, _) in enumerate(cases)]
        score = sequence(*tracks, length_ticks=480)
        root = ET.fromstring(midi_viz.render_svg(score, width=256))
        labels = root.findall('.//{*}text')[-len(cases):]
        image = Image.open(io.BytesIO(midi_viz.render_png(score, width=256)))
        for (key, _, expected), label in zip(cases, labels):
            with self.subTest(expected=expected):
                self.assertEqual(label.text, expected)
                x, y = int(label.get('x')), int(label.get('y')) - 11
                reference = Image.new('RGB', (256 - x, 18), 'white')
                draw = ImageDraw.Draw(reference)
                try:
                    bounds = draw.textbbox((0, 0), expected)
                except UnicodeEncodeError:
                    expected = key
                    bounds = draw.textbbox((0, 0), expected)
                self.assertLess(bounds[2], reference.width)
                draw.text((0, 0), expected, fill='black')
                self.assertEqual(image.crop((x, y, 256, y + 18)).tobytes(), reference.tobytes())

    def test_velocity_key_matches_notes_above_track_legend(self):
        score = sequence(track('lead', note(velocity=1), note(480, velocity=127)),
                         length_ticks=960)
        root = ET.fromstring(midi_viz.render_svg(score, width=256))
        notes = root.findall('.//{*}rect[@class="note"]')
        samples = root.findall('.//{*}rect[@class="velocity"]')
        track_key = root.find('.//{*}rect[@class="legend"]')
        labels = root.findall('.//{*}text')[-3:]
        self.assertEqual([label.text for label in labels], ['Velocity 1', 'Velocity 127', 'lead'])
        self.assertEqual([s.get('fill') for s in samples], [n.get('fill') for n in notes])
        self.assertEqual(samples[1].get('fill'), track_key.get('fill'))

        image = Image.open(io.BytesIO(midi_viz.render_png(score, width=256)))
        top = int(samples[0].get('y'))
        self.assertGreater(top, max(int(n.get('y')) + int(n.get('height')) for n in notes))
        self.assertGreaterEqual(int(track_key.get('y')), top + 18)
        reference = Image.new('RGB', (256, 18), 'white')
        draw = ImageDraw.Draw(reference)
        right = 0
        for sample, label in zip(samples, labels):
            x = int(sample.get('x'))
            self.assertGreater(x, right)
            self.assertEqual(int(sample.get('y')), top)
            self.assertEqual(int(label.get('y')), top + 11)
            text_x = int(label.get('x'))
            self.assertGreater(text_x, x + 11)
            right = draw.textbbox((text_x, 0), label.text)[2]
            self.assertLess(right, 256)
            draw.rectangle((x, 0, x + 11, 11), fill=sample.get('fill'))
            draw.text((text_x, 0), label.text, fill='black')
        self.assertEqual(image.crop((0, top, 256, top + 18)).tobytes(), reference.tobytes())

    def test_minimum_velocity_retains_each_track_color(self):
        tracks = [track(f'track{i}', note(0, 1, 60 + i, velocity=1))
                  for i in range(8)]
        score = sequence(*tracks, length_ticks=480)
        root = ET.fromstring(midi_viz.render_svg(score, width=256))
        ns = {'s': 'http://www.w3.org/2000/svg'}
        rects = root.findall('.//s:rect[@class="note"]', ns)
        self.assertEqual(len(rects), 8)
        colors = [tuple(bytes.fromhex(rect.get('fill')[1:])) for rect in rects]
        self.assertEqual(len(set(colors)), 8)
        image = Image.open(io.BytesIO(midi_viz.render_png(score, width=256))).convert('RGB')
        for rect, color in zip(rects, colors):
            self.assertGreaterEqual(255 - min(color), 20)
            self.assertEqual(image.getpixel((int(rect.get('x')), int(rect.get('y')))), color)

    def score(self):
        lead = track('lead', note(0, 1920, 60, velocity=127), note(1920, 479, 62, velocity=20),
                     note(2399, 1, 63, velocity=20))
        lead['name'] = 'Piano & <keys> "one"'
        bass = track('bass', note(0, 960, 64, velocity=80), note(1920, 480, 67, velocity=127))
        bass['name'] = 'Bass & drums'
        return sequence(lead, bass, length_ticks=2400, time_signatures=meter((0, 4, 4), (1920, 3, 4)))

    def test_svg_and_png_agree_on_notes_bars_legend_and_velocity(self):
        score = self.score()
        svg = midi_viz.render_svg(score, width=800)
        root = ET.fromstring(svg)
        ns = {'s': 'http://www.w3.org/2000/svg'}
        bars = root.findall('.//s:line[@class="bar"]', ns)
        notes = root.findall('.//s:rect[@class="note"]', ns)
        legends = root.findall('.//s:rect[@class="legend"]', ns)
        self.assertEqual([int(b.get('data-tick')) for b in bars], [0, 1920])
        self.assertEqual(len(notes), 5)
        self.assertEqual(len(legends), 2)
        self.assertIn('Piano & <keys> "one"', ''.join(root.itertext()))
        self.assertEqual(notes[0].get('data-track'), 'lead')
        self.assertEqual(notes[1].get('data-track'), 'lead')
        self.assertEqual(notes[3].get('data-track'), 'bass')
        self.assertEqual(int(notes[2].get('width')), 1)
        self.assertEqual(int(notes[1].get('x')), int(bars[1].get('x1')))
        self.assertNotEqual(notes[0].get('fill'), notes[1].get('fill'))
        self.assertEqual(notes[0].get('fill'), legends[0].get('fill'))
        self.assertEqual(notes[4].get('fill'), legends[1].get('fill'))
        png = midi_viz.render_png(score, width=800)
        image = Image.open(io.BytesIO(png)).convert('RGB')
        self.assertEqual(image.size, (int(root.get('width')), int(root.get('height'))))
        for n in notes:
            x, y = int(n.get('x')), int(n.get('y'))
            self.assertEqual(image.getpixel((x, y)), tuple(bytes.fromhex(n.get('fill')[1:])))
        self.assertEqual(svg, midi_viz.render_svg(score, width=800))
        self.assertEqual(png, midi_viz.render_png(score, width=800))

    def test_touching_attacks_differ_from_a_held_note(self):
        held = sequence(track('lead', note(0, 960)), length_ticks=960)
        repeated = sequence(track('lead', note(), note(480)), length_ticks=960)
        ns = {'s': 'http://www.w3.org/2000/svg'}
        for score, expected in ((held, []), (repeated, [144])):
            with self.subTest(expected=expected):
                root = ET.fromstring(midi_viz.render_svg(score, width=256))
                edges = root.findall('.//s:rect[@class="onset"]', ns)
                self.assertEqual([int(edge.get('x')) for edge in edges], expected)
                image = Image.open(io.BytesIO(midi_viz.render_png(score, width=256)))
                body = image.crop((143, 25, 144, 37)).tobytes()
                self.assertEqual(image.crop((145, 25, 146, 37)).tobytes(), body)
                self.assertEqual(image.crop((144, 25, 145, 37)).tobytes() != body, bool(expected))
                for edge in edges:
                    self.assertEqual(edge.get('width'), '1')
                    y = int(edge.get('y'))
                    self.assertTrue(25 <= y < y + int(edge.get('height')) <= 37)
                    self.assertNotEqual(image.getpixel((144, y)), image.getpixel((143, y)))
                    self.assertEqual(image.getpixel((144, y)), tuple(bytes.fromhex(edge.get('fill')[1:])))

    def test_consecutive_single_pixel_attacks_keep_their_color(self):
        score = sequence(track('lead', *(note(i, 1) for i in range(3))), length_ticks=192)
        root = ET.fromstring(midi_viz.render_svg(score, width=256))
        edges = root.findall('.//{*}rect[@class="onset"]')
        self.assertEqual([edge.get('x') for edge in edges], ['49', '50'])
        image = Image.open(io.BytesIO(midi_viz.render_png(score, width=256)))
        columns = [tuple(image.getpixel((x, y)) for y in range(25, 37)) for x in range(48, 51)]
        self.assertEqual(len(set(columns)), 3)
        for column in columns:
            self.assertIn(columns[0][0], column)

    def test_overlapping_pixel_intervals_have_visible_lanes(self):
        score = self.score()
        score['tracks'][1]['notes'][1]['pitch'] = 63
        # Adjacent notes in one track can also round to the same pixel.
        score['tracks'][0]['notes'].extend([note(2001, 1, 65, velocity=50),
                                           note(2002, 1, 65, velocity=100)])
        score['tracks'][0]['notes'].sort(key=lambda item: (item['tick'], item['channel'], item['pitch']))
        root = ET.fromstring(midi_viz.render_svg(score, width=800))
        ns = {'s': 'http://www.w3.org/2000/svg'}
        rects = root.findall('.//s:rect[@class="note"]', ns)
        image = Image.open(io.BytesIO(midi_viz.render_png(score, width=800))).convert('RGB')
        for pitch in ('63', '65'):
            pair = [rect for rect in rects if rect.get('data-pitch') == pitch]
            self.assertEqual(len(pair), 2)
            self.assertGreater(int(pair[0].get('height')), 0)
            self.assertGreater(int(pair[1].get('height')), 0)
            self.assertNotEqual(pair[0].get('y'), pair[1].get('y'))
            for rect in pair:
                x, y = int(rect.get('x')), int(rect.get('y'))
                self.assertEqual(image.getpixel((x, y)), tuple(bytes.fromhex(rect.get('fill')[1:])))

    def test_many_overlapping_lanes_obey_image_limits(self):
        score = self.score()
        score['tracks'][0]['notes'] = [note(i, 1, 60) for i in range(1000)]
        score['length_ticks'] = 1000000
        with self.assertRaises(ValueError):
            midi_viz.render_svg(score, width=256)

    def test_bounds_validation_and_xml_characters(self):
        score = self.score()
        score['tracks'][0]['name'] = 'A\ufffe&B'
        root = ET.fromstring(midi_viz.render_svg(score))
        self.assertIn('A\ufffd&B', ''.join(root.itertext()))
        midi_viz.render_png(score)
        for width in (0, 255, 4097, True, 256.0):
            with self.subTest(width=width), self.assertRaises(ValueError):
                midi_viz.render_svg(score, width=width)
        score['tracks'][0]['notes'][0]['velocity'] = 0
        with self.assertRaises(Exception):
            midi_viz.render_png(score)

    def test_excessive_measure_lines_are_rejected(self):
        score = self.score()
        score['ppqn'] = 48
        score['length_ticks'] = 1000000
        score['time_signatures'] = meter((0, 1, 16))
        score['tempo_events'][0]['bpm'] = 1000
        with self.assertRaises(ValueError):
            midi_viz.render_svg(score)


if __name__ == '__main__':
    unittest.main()
