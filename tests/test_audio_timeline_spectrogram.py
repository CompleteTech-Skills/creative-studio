"""Deterministic log-frequency spectrogram rendering on the audio timeline."""
import io
import math
from fractions import Fraction
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave
import xml.etree.ElementTree as ET

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audio_timeline_viz as viz


NS = {'s': 'http://www.w3.org/2000/svg'}


class SpectrogramTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.wav = Path(self.tmp.name) / 'audio.wav'

    def make_wav(self, samples, *, channels=1, rate=8192):
        with wave.open(str(self.wav), 'wb') as out:
            out.setnchannels(channels)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes(struct.pack('<' + 'h' * len(samples), *samples))

    def render(self, **options):
        height = options.pop('height', 200)
        return viz.render(self.wav, mode='spectrogram', width=360, height=height, **options)

    def cells(self, svg):
        root = ET.fromstring(svg)
        return root, root.findall('.//s:rect[@class="spectrogram-cell"]', NS)

    def strongest_frequency(self, cells, x):
        candidates = [cell for cell in cells
                      if int(cell.get('x')) <= x < int(cell.get('x')) + int(cell.get('width'))]
        self.assertTrue(candidates, f'no spectrogram cells cover x={x}')
        # The color scale is monotone in signal energy. Luminance gives a
        # palette-independent check because the documented heatmap is darker
        # toward the floor and brighter as energy rises.
        def luminance(cell):
            color = cell.get('fill', '').lstrip('#')
            self.assertEqual(len(color), 6)
            red, green, blue = (int(color[i:i + 2], 16) for i in (0, 2, 4))
            return 0.2126 * red + 0.7152 * green + 0.0722 * blue
        return max(candidates, key=luminance)

    def tone(self, frequency, count, amplitude=18000, phase=0):
        return [round(amplitude * math.sin(2 * math.pi * frequency * i / 8192 + phase))
                for i in range(count)]

    def test_silence_is_floor_and_short_impulse_is_visible(self):
        self.make_wav([0] * 512)
        silent_svg, silent_png = self.render()
        _, silent_cells = self.cells(silent_svg)
        self.assertTrue(silent_cells)
        self.assertEqual(len({cell.get('fill') for cell in silent_cells}), 1)
        silence_image = Image.open(io.BytesIO(silent_png)).convert('RGB')

        # The impulse is much shorter than one analysis window and must still
        # contribute energy without inventing an unbounded padded duration.
        samples = [0] * 64
        samples[31] = 32767
        self.make_wav(samples)
        impulse_svg, impulse_png = self.render()
        _, impulse_cells = self.cells(impulse_svg)
        self.assertEqual((impulse_svg, impulse_png), self.render())
        self.assertEqual(len(impulse_cells), len(silent_cells))
        self.assertTrue(any(a.get('fill') != b.get('fill')
                            for a, b in zip(impulse_cells, silent_cells)))
        impulse_image = Image.open(io.BytesIO(impulse_png)).convert('RGB')
        self.assertNotEqual(impulse_image.tobytes(), silence_image.tobytes())

    def test_silent_tail_returns_to_floor_after_tone(self):
        self.make_wav(self.tone(512, 2048) + [0] * 6144)
        svg, _ = self.render()
        _, cells = self.cells(svg)
        tail = [cell for cell in cells if int(cell.get('x')) == 280]
        self.assertEqual(len(tail), viz.SPECTRUM_BANDS)
        self.assertEqual({cell.get('fill') for cell in tail}, {'#121212'})

    def test_full_scale_bin_centered_sine_reaches_zero_db_reference(self):
        self.make_wav(self.tone(512, 4096, amplitude=32767))
        svg, _ = self.render()
        _, cells = self.cells(svg)
        peak = self.strongest_frequency(cells, 180)
        self.assertLess(abs(math.log2(float(peak.get('data-frequency')) / 512)), 0.3)
        self.assertEqual(peak.get('fill'), '#ffffff')

    def test_minimum_spectrogram_height_keeps_all_frequency_bands(self):
        self.make_wav(self.tone(512, 4096))
        svg, png = self.render(height=178)
        _, cells = self.cells(svg)
        self.assertEqual(len(cells), 281 * viz.SPECTRUM_BANDS)
        self.assertEqual(len({cell.get('data-frequency') for cell in cells}),
                         viz.SPECTRUM_BANDS)
        self.assertEqual(Image.open(io.BytesIO(png)).size, (360, 178))
        with self.assertRaisesRegex(ValueError, 'height of at least 178'):
            self.render(height=160)

    def test_alternating_bands_have_expected_log_frequency_peaks(self):
        rate = 8192
        segment = 2048
        low, high = 256, 1024
        samples = self.tone(low, segment) + self.tone(high, segment)
        self.make_wav(samples, rate=rate)
        svg, png = self.render(beats=[Fraction(1, 4)],
                               shots=[(Fraction(3, 8), 'high band')],
                               fps=Fraction(30000, 1001))
        again = self.render(beats=[Fraction(1, 4)],
                            shots=[(Fraction(3, 8), 'high band')],
                            fps=Fraction(30000, 1001))
        self.assertEqual((svg, png), again)
        root, cells = self.cells(svg)
        self.assertTrue(cells)
        # Cell frequency values are the logarithmic bin centers in hertz.
        for cell in cells:
            self.assertGreater(float(cell.get('data-frequency')), 0)
        left, right = 40, 320
        first_x = left + (right - left) // 4
        second_x = left + 3 * (right - left) // 4
        first_peak = self.strongest_frequency(cells, first_x)
        second_peak = self.strongest_frequency(cells, second_x)
        self.assertLess(abs(math.log2(float(first_peak.get('data-frequency')) / low)), 0.3)
        self.assertLess(abs(math.log2(float(second_peak.get('data-frequency')) / high)), 0.3)
        self.assertLess(float(first_peak.get('data-frequency')),
                        float(second_peak.get('data-frequency')))
        image = Image.open(io.BytesIO(png)).convert('RGB')
        for cell in (first_peak, second_peak):
            x, y = int(cell.get('x')), int(cell.get('y'))
            self.assertEqual(image.getpixel((x, y)), tuple(
                int(cell.get('fill')[i:i + 2], 16) for i in (1, 3, 5)))
        beats = root.findall('.//s:line[@class="beat"]', NS)
        shots = root.findall('.//s:line[@class="shot"]', NS)
        self.assertEqual(len(beats), 1)
        self.assertEqual(len(shots), 1)
        expected_beat_x = left + round(Fraction(1, 4) * (right - left) / Fraction(1, 2))
        expected_shot_x = left + round(Fraction(3, 8) * (right - left) / Fraction(1, 2))
        self.assertLessEqual(abs(int(beats[0].get('x1')) - expected_beat_x), 1)
        self.assertLessEqual(abs(int(shots[0].get('x1')) - expected_shot_x), 1)
        self.assertTrue(any(node.tag.endswith('text') and node.text == 'high band'
                            for node in root.iter()))

    def test_opposite_phase_stereo_accumulates_energy(self):
        tone = self.tone(512, 4096)
        stereo = [value for sample in tone for value in (sample, -sample)]
        self.make_wav(stereo, channels=2)
        svg, png = self.render()
        _, cells = self.cells(svg)
        peak = self.strongest_frequency(cells, 180)
        self.assertLess(abs(math.log2(float(peak.get('data-frequency')) / 512)), 0.3)
        # Compare with silence to catch channel averaging that cancels the
        # opposite-phase pair before the spectrum is calculated.
        energy_color = peak.get('fill')
        self.make_wav([0] * len(stereo), channels=2)
        silence_svg, _ = self.render()
        _, silence_cells = self.cells(silence_svg)
        silence = self.strongest_frequency(silence_cells, 180)
        self.assertNotEqual(energy_color, silence.get('fill'))

    def test_many_full_scale_channels_saturate_heatmap(self):
        tone = self.tone(512, 1024, amplitude=32767)
        stereo = [value for sample in tone for value in (sample,) * 8]
        self.make_wav(stereo, channels=8)
        svg, png = self.render()
        _, cells = self.cells(svg)
        self.assertTrue(cells)
        self.assertTrue(all(len(cell.get('fill', '').lstrip('#')) == 6 for cell in cells))
        image = Image.open(io.BytesIO(png)).convert('RGB')
        self.assertEqual(image.size, (360, 200))

    def test_fractional_rate_marker_alignment_svg_and_output_bounds(self):
        samples = self.tone(440, 4096)
        self.make_wav(samples, rate=8192)
        options = dict(beats=[Fraction(1, 8), Fraction(1, 4)],
                       shots=[(Fraction(3, 8), 'cut')],
                       fps=Fraction(24000, 1001))
        svg, png = self.render(**options)
        root, cells = self.cells(svg)
        self.assertTrue(cells)
        self.assertEqual(ET.tostring(root), ET.tostring(ET.fromstring(svg)))
        self.assertLess(len(svg), 4 * 1024 * 1024)
        self.assertLess(len(png), 4 * 1024 * 1024)
        self.assertEqual((svg, png), self.render(**options))
        image = Image.open(io.BytesIO(png))
        self.assertEqual(image.size, (360, 200))
        left, right = 40, 320
        duration = Fraction(4096, 8192)
        for kind, markers in (('beat', options['beats']), ('shot', [v[0] for v in options['shots']])):
            lines = root.findall(f'.//s:line[@class="{kind}"]', NS)
            self.assertEqual(len(lines), len(markers))
            for line, time in zip(lines, markers):
                target = left + round(time * (right - left) / duration)
                self.assertLessEqual(abs(int(line.get('x1')) - target), 1)


if __name__ == '__main__':
    unittest.main()
