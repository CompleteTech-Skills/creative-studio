import io
import json
from pathlib import Path
import sys
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bridge_2d3d_pixelart import process_frame


class PixelArtTests(unittest.TestCase):
    def test_threshold_hidden_rgb_and_identity_palette(self):
        image = Image.new('RGBA', (3, 1))
        image.putdata([(255, 0, 0, 127), (250, 2, 1, 128), (1, 1, 250, 255)])
        result, receipt = process_frame(image, palette={'red': '#FF0000', 'blue': '#0000ff'}, alpha_threshold=128)
        self.assertEqual(list(result.getdata()), [(0, 0, 0, 0), (255, 0, 0, 255), (0, 0, 255, 255)])
        self.assertEqual(receipt['palette'], ['#ff0000', '#0000ff'])
        self.assertEqual(receipt['alpha_threshold'], 128)
        json.dumps(receipt)

    def test_outline_connectivity_and_edges(self):
        image = Image.new('RGBA', (3, 3))
        image.putpixel((0, 0), (255, 255, 255, 255))
        for connectivity, expected in [(4, {(0, 0), (1, 0), (0, 1)}), (8, {(0, 0), (1, 0), (0, 1), (1, 1)})]:
            result, _ = process_frame(image, palette=['#ffffff', '#000000'], outline_color='#000000', outline_connectivity=connectivity)
            self.assertEqual(result.size, image.size)
            self.assertEqual({(x, y) for y in range(3) for x in range(3) if result.getpixel((x, y))[3]}, expected)
            self.assertEqual(result.getpixel((0, 0)), (255, 255, 255, 255))

    def test_ties_dither_and_repeated_png_bytes(self):
        image = Image.new('RGBA', (8, 8), (128, 128, 128, 255))
        result, _ = process_frame(image, palette=['#000000', '#ffffff'])
        self.assertEqual(result.getpixel((0, 0)), (255, 255, 255, 255))
        image.putpixel((0, 0), (127, 127, 127, 255))
        result, _ = process_frame(image, palette=['#000000', '#fefefe'])
        self.assertEqual(result.getpixel((0, 0)), (0, 0, 0, 255))
        outputs = []
        for _ in range(2):
            result, receipt = process_frame(image, palette=['#000000', '#ffffff'], dither=True)
            data = io.BytesIO()
            result.save(data, format='PNG')
            outputs.append((data.getvalue(), receipt))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual({p[:3] for p in result.getdata()}, {(0, 0, 0), (255, 255, 255)})

    def test_median_cut_ignores_hidden_colors_and_is_deterministic(self):
        image = Image.new('RGBA', (5, 1))
        image.putdata([(10, 20, 30, 255), (200, 210, 220, 255), (50, 60, 70, 255), (255, 0, 255, 0), (0, 255, 0, 0)])
        first, info = process_frame(image, colors=2)
        image.putpixel((3, 0), (5, 6, 7, 0))
        second, other = process_frame(image, colors=2)
        self.assertEqual(first.tobytes(), second.tobytes())
        self.assertEqual(info, other)
        self.assertLessEqual(len(info['palette']), 2)
        self.assertTrue(all(p[3] in (0, 255) for p in first.getdata()))

    def test_zero_threshold_excludes_fully_transparent_pixels(self):
        image = Image.new('RGBA', (3, 1))
        image.putdata([(255, 0, 0, 0), (0, 0, 255, 255), (0, 0, 255, 1)])
        first, info = process_frame(image, colors=1, alpha_threshold=0)
        image.putpixel((0, 0), (0, 255, 0, 0))
        second, other = process_frame(image, colors=1, alpha_threshold=0)
        self.assertEqual(list(first.getdata()), [(0, 0, 0, 0), (0, 0, 255, 255), (0, 0, 255, 255)])
        self.assertEqual(info['palette'], ['#0000ff'])
        self.assertEqual(first.tobytes(), second.tobytes())
        self.assertEqual(info, other)

    def test_invalid_settings_and_empty_frame(self):
        image = Image.new('RGBA', (2, 2))
        result, info = process_frame(image, colors=3)
        self.assertEqual(result.tobytes(), image.tobytes())
        self.assertEqual(info['palette'], [])
        for kwargs in ({'colors': 33}, {'alpha_threshold': -1}, {'palette': []}, {'palette': ['#fff']}, {'palette': ['#000000'], 'outline_color': '#ffffff'}, {'outline_connectivity': 6}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                process_frame(image, **kwargs)


if __name__ == '__main__':
    unittest.main()
