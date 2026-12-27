"""Offline waveform rendering, alignment and bounded input checks."""
import io
from fractions import Fraction
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audio_timeline_viz as viz


class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.wav = Path(self.tmp.name) / 'audio.wav'

    def make_wav(self, samples, channels=1, rate=100):
        with wave.open(str(self.wav), 'wb') as out:
            out.setnchannels(channels)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes(struct.pack('<' + 'h' * len(samples), *samples))

    def test_stereo_impulse_markers_and_determinism(self):
        samples = [0, 0] * 100
        samples[2 * 37 + 1] = 32767
        self.make_wav(samples, channels=2)
        options = dict(beats=[Fraction(0), Fraction(1, 2), Fraction(1)],
                       shots=[(Fraction(0), '<start & "x">'), (Fraction(1), 'end')],
                       fps=Fraction(30000, 1001), width=360, height=200)
        svg, png = viz.render(self.wav, **options)
        self.assertEqual((svg, png), viz.render(self.wav, **options))
        root = ET.fromstring(svg)
        ns = {'s': 'http://www.w3.org/2000/svg'}
        beats = root.findall('.//s:line[@class="beat"]', ns)
        shots = root.findall('.//s:line[@class="shot"]', ns)
        self.assertEqual(len(beats), 3)
        self.assertEqual(len(shots), 2)
        self.assertEqual([int(b.attrib['x1']) for b in beats], [40, 180, 320])
        self.assertEqual([int(s.attrib['x1']) for s in shots], [40, 320])
        self.assertIn('<start & "x">', [el.text for el in root.findall('.//s:text', ns)])
        self.assertIn('30 frames', [el.text for el in root.findall('.//s:text', ns)])
        image = Image.open(io.BytesIO(png)).convert('RGB')
        for b in beats:
            x = int(b.attrib['x1'])
            self.assertEqual(image.getpixel((x, 55)), viz.BEAT_COLOR)
        for shot in shots:
            x = int(shot.attrib['x1'])
            self.assertEqual(image.getpixel((x, 75)), viz.SHOT_COLOR)
        peak = root.findall('.//s:line[@class="wave"]', ns)
        tall = [p for p in peak if int(p.attrib['y1']) < 100]
        self.assertEqual(len(tall), 1)
        x = int(tall[0].attrib['x1'])
        self.assertLessEqual(abs(x - (40 + 37 * 280 / 100)), 1)
        self.assertEqual(image.getpixel((x, int(tall[0].attrib['y1']))), viz.WAVE_COLOR)

    def test_sparse_mono_columns_are_visible_in_both_formats(self):
        samples = [0] * 100
        samples[37] = 32767
        self.make_wav(samples)
        svg, png = viz.render(self.wav, width=360, height=200)
        root = ET.fromstring(svg)
        lines = root.findall('.//{http://www.w3.org/2000/svg}line[@class="wave"]')
        peak = next(line for line in lines if int(line.attrib['x1']) == 144)
        self.assertEqual(peak.attrib['y1'], peak.attrib['y2'])
        self.assertEqual(peak.attrib.get('stroke-linecap'), 'square')
        baseline = next(line for line in lines if int(line.attrib['x1']) == 40)
        self.assertEqual(baseline.attrib.get('stroke-linecap'), 'square')
        image = Image.open(io.BytesIO(png)).convert('RGB')
        for line in (peak, baseline):
            self.assertEqual(image.getpixel((int(line.attrib['x1']), int(line.attrib['y1']))),
                             viz.WAVE_COLOR)

    def test_endpoint_labels_fit_and_distinguish_names(self):
        self.make_wav([0] * 100)
        images = []
        for name in ('Closing credits A', 'Closing credits B', 'Long name ' * 25):
            svg, png = viz.render(self.wav, shots=[(1, name)], width=360, height=200)
            root = ET.fromstring(svg)
            ns = '{http://www.w3.org/2000/svg}'
            marker = root.find(f'.//{ns}line[@class="shot"]')
            self.assertEqual(marker.attrib['x1'], '320')
            label = root.find(f'.//{ns}text[@class="shot-label"]')
            self.assertIsNotNone(label)
            x = float(label.attrib['x'])
            length = float(label.attrib['textLength'])
            self.assertGreaterEqual(x, 0)
            self.assertLessEqual(x + length, 360)
            if len(name) < 30:
                self.assertEqual(label.text, name)
                self.assertGreater(length, 40)
            images.append(Image.open(io.BytesIO(png)).crop((0, 20, 360, 45)).tobytes())
        self.assertNotEqual(images[0], images[1])

    def test_unicode_labels_are_distinct_in_png_and_preserved_in_svg(self):
        self.make_wav([0] * 100)
        for count, kind in ((1, 'shot-label'), (3, 'shot-key')):
            with self.subTest(kind=kind):
                crops = []
                for name in ('Scene 東', 'Scene 西'):
                    shots = [(1, name)] + [(1, 'Other')] * (count - 1)
                    svg, png = viz.render(self.wav, shots=shots, width=360)
                    label = ET.fromstring(svg).find(f'.//{{*}}text[@class="{kind}"]')
                    self.assertTrue(label.text.endswith(name))
                    x = int(label.get('x'))
                    y = int(label.get('y')) - 10
                    length = int(label.get('textLength'))
                    self.assertLessEqual(x + length, 360)
                    image = Image.open(io.BytesIO(png))
                    crops.append(image.crop((0, y, 360, y + 14)).tobytes())
                self.assertTrue(crops[0] != crops[1], 'PNG labels are identical')

    def test_unicode_fit_keeps_whole_escapes(self):
        self.make_wav([0] * 100)
        svg, png = viz.render(self.wav, shots=[(1, '\\' + '東' * 255)], width=200)
        label = ET.fromstring(svg).find('.//{*}text[@class="shot-label"]')
        self.assertRegex(label.text, r'^\\東+\.\.\.$')
        expected = r'\\' + r'\u6771' * label.text.count('東') + '...'
        row = Image.new('RGB', (200, 14), 'white')
        draw = ImageDraw.Draw(row)
        x = int(label.get('x'))
        self.assertLessEqual(x + draw.textbbox((0, 0), expected)[2], 200)
        draw.text((x, 0), expected, fill='black')
        actual = Image.open(io.BytesIO(png)).crop((0, 24, 200, 38))
        self.assertEqual(actual.tobytes(), row.tobytes())

    def test_total_size_checked_before_wave_open(self):
        self.make_wav([0])
        with self.wav.open('r+b') as stream:
            stream.truncate(34 * 1024 * 1024)
        with patch.object(wave, 'open', wraps=wave.open) as reader:
            with self.assertRaises(ValueError):
                viz.render(self.wav)
            reader.assert_not_called()

    def test_metadata_scan_limit_with_one_frame(self):
        self.make_wav([0])
        original = self.wav.read_bytes()
        for chunks in (b'JUNK' + bytes(4), (b'JUNK' + bytes(4)) * 8192,
                       b'JUNK' + struct.pack('<I', 65536) + bytes(65536)):
            with self.subTest(metadata_bytes=len(chunks)):
                body = original[8:12] + chunks + original[12:]
                self.wav.write_bytes(b'RIFF' + struct.pack('<I', len(body)) + body)
                if len(chunks) == 8:
                    self.assertEqual(viz._read_pcm(self.wav)[0], bytes(2))
                else:
                    with self.assertRaises(ValueError):
                        viz.render(self.wav)

    def assert_label_pixels(self, image, label):
        x = int(label.get('x'))
        y = int(label.get('y')) - 10
        length = int(label.get('textLength'))
        expected = Image.new('RGB', (length, 14), 'white')
        ImageDraw.Draw(expected).text((0, 0), label.text, fill='black')
        actual = image.crop((x, y, x + length, y + 14))
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_adjacent_endpoint_labels_have_separate_rows_and_pointers(self):
        self.make_wav([0] * 100)
        shots = [(0.95, 'Closing credits A'), (1, 'Closing credits B')]
        svg, png = viz.render(self.wav, shots=shots, width=360, height=160)
        root = ET.fromstring(svg)
        image = Image.open(io.BytesIO(png))
        labels = root.findall('.//{*}text[@class="shot-label"]')
        self.assertEqual([label.text for label in labels], [name for _, name in shots])
        self.assertGreaterEqual(abs(int(labels[0].get('y')) - int(labels[1].get('y'))), 14)
        pointers = root.findall('.//{*}polygon[@class="shot-pointer"]')
        self.assertEqual(len(pointers), 2)
        for label, pointer, x in zip(labels, pointers, (306, 320)):
            self.assert_label_pixels(image, label)
            tip = pointer.get('points').split()[-1]
            px, py = map(int, tip.split(','))
            self.assertEqual(px, x)
            self.assertTrue(int(label.get('y')) < py < 50)
            self.assertEqual(image.getpixel((px, py)), viz.SHOT_COLOR)
            self.assertEqual(image.getpixel((px, 75)), viz.SHOT_COLOR)

    def test_crowded_shots_use_bounded_chronological_key(self):
        self.make_wav([0] * 100)
        shots = [(1, 'End'), (0.98, 'A & B'), (0.99, 'Middle')]
        for extra in (0, 20):
            svg, png = viz.render(self.wav, width=200, shots=shots + [(1, 'Tail')] * extra)
            root = ET.fromstring(svg)
            labels = root.findall('.//{*}text[@class="shot-key"]')
            expected = ['1. 0.98 s A & B', '2. 0.99 s Middle',
                        '+21 more' if extra else '3. 1 s End']
            self.assertEqual([label.text for label in labels], expected)
            self.assertEqual(len(root.findall('.//{*}line[@class="shot"]')), 3 + extra)
            image = Image.open(io.BytesIO(png))
            for label in labels:
                self.assert_label_pixels(image, label)

    def test_downsample_preserves_single_sample_peak(self):
        samples = [0] * 1000
        samples[501] = -32768
        self.make_wav(samples, rate=1000)
        svg, _ = viz.render(self.wav, width=360, height=200)
        root = ET.fromstring(svg)
        lines = root.findall('.//{http://www.w3.org/2000/svg}line[@class="wave"]')
        self.assertTrue(any(int(p.attrib['y2']) > 145 for p in lines))

    def test_fractional_frame_rate_and_pcm_widths(self):
        for size, positive, negative in ((1, b'\xff', b'\x00'),
                                         (2, b'\xff\x7f', b'\x00\x80'),
                                         (3, b'\xff\xff\x7f', b'\x00\x00\x80'),
                                         (4, b'\xff\xff\xff\x7f', b'\x00\x00\x00\x80')):
            with self.subTest(size=size):
                with wave.open(str(self.wav), 'wb') as out:
                    out.setnchannels(1)
                    out.setsampwidth(size)
                    out.setframerate(1)
                    out.writeframes(positive + negative * 1000)
                svg, _ = viz.render(self.wav, fps=Fraction(30000, 1001), width=360, height=200)
                root = ET.fromstring(svg)
                labels = [e.text for e in root.findall('.//{http://www.w3.org/2000/svg}text')]
                self.assertIn('30000 frames', labels)
                lines = root.findall('.//{http://www.w3.org/2000/svg}line[@class="wave"]')
                self.assertTrue(any(int(e.attrib['y1']) < 100 for e in lines))
                self.assertTrue(any(int(e.attrib['y2']) > 150 for e in lines))

    def test_limits_before_fraction_expansion(self):
        for value in ('1e-10000', '1E+1_000', '0' * 150 + '1'):
            with self.subTest(value=value), patch.object(viz, 'Fraction', wraps=Fraction) as convert:
                with self.assertRaises(ValueError):
                    viz._fraction(value)
                convert.assert_not_called()

    def test_bounded_timing_inputs(self):
        self.make_wav([0] * 100)
        for value in ('1e-10000', '1E-1_000', '0' * 150 + '1', '1e-100',
                      Fraction(1, 1 << 512), Fraction(1 << 512, (1 << 512) + 1)):
            for options in ({'beats': [value]}, {'shots': [(value, 'cut')]}, {'fps': value}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    viz.render(self.wav, **options)
        self.assertEqual(
            viz.render(self.wav, beats=['1e-2'], shots=[('5E-1', 'cut')], fps='30000/1001'),
            viz.render(self.wav, beats=[0.01], shots=[(0.5, 'cut')], fps=Fraction(30000, 1001)))

    def test_ruler_extremes_at_minimum_width(self):
        for count, rate, fps, seconds, frames in (
                (12, 48000, 24, '0.000250 s', '0 frames'),
                (1, 384000, 24, '0.000003 s', '0 frames'),
                (4000000, 1, 1000, '4000000.000 s', '4000000000 frames')):
            with self.subTest(count=count):
                with wave.open(str(self.wav), 'wb') as out:
                    out.setnchannels(1)
                    out.setsampwidth(1)
                    out.setframerate(rate)
                    out.writeframes(bytes(count))
                svg, png = viz.render(self.wav, fps=fps, width=200, height=160)
                labels = ET.fromstring(svg).findall('.//{*}text')
                image = Image.open(io.BytesIO(png))
                for y, end in ((135, seconds), (150, frames)):
                    start_label, end_label = [e for e in labels if int(e.get('y')) == y]
                    self.assertEqual(end_label.text, end)
                    self.assertEqual(float(start_label.text.split()[0]), 0)
                    boundary = 0
                    for label in (start_label, end_label):
                        x = int(label.get('x'))
                        self.assertGreaterEqual(x, boundary)
                        length = int(label.get('textLength'))
                        self.assertGreaterEqual(length, ImageDraw.Draw(image).textbbox(
                            (0, 0), label.text)[2])
                        self.assertLessEqual(x + length, 200)
                        self.assert_label_pixels(image, label)
                        boundary = x + length + 1

    def test_truncated_audio_and_oversized_header(self):
        self.make_wav([0] * 100)
        data = self.wav.read_bytes()
        self.wav.write_bytes(data[:-1])
        with self.assertRaises(ValueError):
            viz.render(self.wav)
        # Modify the data chunk size to claim more than the frame limit.
        self.wav.write_bytes(data[:40] + struct.pack('<I', 2 * (viz.MAX_FRAMES + 1)) + data[44:])
        with self.assertRaises(ValueError):
            viz.render(self.wav)

    def test_rejects_invalid_inputs_and_limits(self):
        self.make_wav([0] * 100)
        for kwargs in ({'width': 100000}, {'height': 2}, {'fps': Fraction(0)},
                       {'beats': [-1]}, {'shots': [(2, 'late')]},
                       {'shots': [(0, 'bad\x01name')]}, {'beats': [0] * 10001}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                viz.render(self.wav, **kwargs)
        self.wav.write_bytes(b'not wave')
        with self.assertRaises(ValueError):
            viz.render(self.wav)


if __name__ == '__main__':
    unittest.main()
