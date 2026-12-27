"""Piano-roll output uses the native sequence's ticks and track identities."""
import io
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import midi_viz
from test_midi_contracts import meter, note, sequence, track


class PianoRollTest(unittest.TestCase):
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
