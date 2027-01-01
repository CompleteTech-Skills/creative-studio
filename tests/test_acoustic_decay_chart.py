from io import BytesIO
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import acoustic_decay_chart
from PIL import Image


def exponential(rate, rt60, seconds=2.0):
    return [10 ** (-3 * i / rate / rt60) for i in range(round(rate * seconds))]


class AcousticDecayChartTests(unittest.TestCase):
    def test_different_sample_rates_keep_measured_t30_ratio(self):
        series = [
            {'label': 'Short', 'samples': exponential(4000, 0.4), 'sample_rate': 4000},
            {'label': 'Long', 'samples': exponential(8000, 1.0), 'sample_rate': 8000},
        ]
        svg, _ = acoustic_decay_chart.render(series, width=720, height=420)
        root = ET.fromstring(svg)
        metrics = root.findall('.//{*}text[@class="metric"]')
        self.assertEqual(len(metrics), 2)
        t30 = []
        for label in ('Short', 'Long'):
            item = next(node.text for node in metrics if node.get('data-label') == label)
            t30.append(float(item.split('T30 ')[1].split(' s')[0]))
        self.assertAlmostEqual(t30[1] / t30[0], 2.5, delta=0.08)

    def test_svg_is_escaped_and_png_is_deterministic_and_visible(self):
        series = [{'label': 'Hall & <room>', 'samples': exponential(2000, 0.6),
                   'sample_rate': 2000}]
        svg, first = acoustic_decay_chart.render(series, width=640, height=360)
        self.assertEqual(svg, acoustic_decay_chart.render(series, width=640, height=360)[0])
        root = ET.fromstring(svg)
        self.assertIn('Hall & <room>', ''.join(root.itertext()))
        self.assertEqual(first, acoustic_decay_chart.render(series, width=640, height=360)[1])
        image = Image.open(BytesIO(first)).convert('RGB')
        self.assertEqual(image.size, (640, 360))
        self.assertGreater(len(image.getcolors(maxcolors=640 * 360) or []), 3)

    def test_unavailable_silence_and_infinite_clarity_are_reported(self):
        series = [
            {'label': 'Silence', 'samples': [0.0] * 200, 'sample_rate': 1000},
            {'label': 'Impulse', 'samples': [1.0] + [0.0] * 199, 'sample_rate': 1000},
        ]
        svg, _ = acoustic_decay_chart.render(series, width=500, height=300)
        texts = ' '.join(ET.fromstring(svg).itertext())
        self.assertIn('T30 unavailable', texts)
        self.assertIn('C50 unavailable', texts)
        self.assertTrue('C50 inf dB' in texts or 'C50 ∞ dB' in texts)

    def test_dimensions_and_point_count_are_bounded(self):
        series = [{'label': 'Long tail', 'samples': exponential(1000, 10.0, seconds=30),
                   'sample_rate': 1000}]
        with self.assertRaises(ValueError):
            acoustic_decay_chart.render(series, width=100000, height=300)
        svg, _ = acoustic_decay_chart.render(series, width=600, height=320)
        root = ET.fromstring(svg)
        paths = root.findall('.//{*}polyline') + root.findall('.//{*}path')
        self.assertTrue(paths)
        for path in paths:
            points = path.get('points')
            if points:
                self.assertLessEqual(len(points.split()), 2000)


if __name__ == '__main__':
    unittest.main()
