import math
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vfx_flipbook_bake import bake_flipbook


def frame(color, size=(2, 2)):
    return Image.new('RGBA', size, color)


class FlipbookTests(unittest.TestCase):
    def test_grid_padding_gutters_and_normal_alignment(self):
        colors = [frame(c) for c in [(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)]]
        normals = [frame(c) for c in [(255, 128, 128, 255), (128, 255, 128, 255), (128, 128, 255, 255)]]
        color, normal, rects = bake_flipbook(colors, normals, cols=2, rows=2, gutter=1, power_of_two=True)
        self.assertEqual(color.size, (8, 8))
        self.assertEqual(rects, [(1, 1, 3, 3), (5, 1, 7, 3), (1, 5, 3, 7)])
        for i, box in enumerate(rects):
            self.assertEqual(color.crop(box).tobytes(), colors[i].tobytes())
            self.assertEqual(normal.crop(box).tobytes(), normals[i].tobytes())
        for p in [(0, 0), (3, 1), (4, 1), (5, 5), (7, 7)]:
            self.assertEqual(color.getpixel(p), (0, 0, 0, 0))
            self.assertEqual(normal.getpixel(p), (0, 0, 0, 0))
        self.assertEqual(bake_flipbook(colors, normals, cols=3, rows=1)[0].size, (6, 2))

    def test_transparent_pixels_are_black_and_loop_uses_premultiplied_color(self):
        colors = [frame((255, 0, 0, 255)), frame((0, 255, 0, 0)), frame((0, 0, 255, 0)), frame((0, 0, 255, 255))]
        normals = [frame((255, 128, 128, 255)), frame((0, 255, 0, 0)), frame((0, 0, 255, 0)), frame((128, 255, 128, 255))]
        color, normal, rects = bake_flipbook(colors, normals, cols=4, rows=1, loop_blend=True, blend_frames=2)
        first = color.getpixel(rects[0][:2]); last = color.getpixel(rects[-1][:2])
        self.assertLessEqual(max(abs(a-b) for a, b in zip(first, last)) / 255, 0.05)
        self.assertEqual(color.getpixel(rects[1][:2]), (0, 0, 0, 0))
        self.assertEqual(normal.getpixel(rects[1][:2]), (0, 0, 0, 0))
        n = normal.getpixel(rects[0][:2])
        self.assertAlmostEqual(math.sqrt(sum(((v - 127.5) / 127.5) ** 2 for v in n[:3])), 1, delta=0.015)
        self.assertEqual(first[1], 0)

    def test_premultiplied_interpolation_ignores_hidden_rgb(self):
        colors = [frame((255, 0, 0, 255)), frame((0, 255, 0, 0))]
        normals = [frame((128, 128, 255, 255)), frame((255, 0, 0, 0))]
        color, normal, rects = bake_flipbook(colors, normals, cols=2, rows=1, loop_blend=True)
        self.assertEqual(color.getpixel(rects[0][:2]), (255, 0, 0, 128))
        self.assertEqual(color.getpixel(rects[1][:2]), (255, 0, 0, 128))
        self.assertEqual(normal.getpixel(rects[0][:2])[3], 128)

    def test_smooth_loop_fixture(self):
        values = [round(128 + 80 * math.sin(2 * math.pi * i / 12 + 0.2)) for i in range(12)]
        colors = [frame((v, v, v, 255), (1, 1)) for v in values]
        normals = [frame((128, 128, 255, 255), (1, 1)) for _ in values]
        atlas, _, rects = bake_flipbook(colors, normals, cols=4, rows=3,
                                         loop_blend=True, blend_frames=3)
        samples = [atlas.getpixel(rect[:2])[0] for rect in rects]
        self.assertLessEqual(abs(samples[-1] - samples[0]) / 255, 0.05)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(samples, samples[1:])), 50)

    def test_invalid_inputs_and_allocation_limit(self):
        c = frame((1, 2, 3, 255)); n = frame((128, 128, 255, 255))
        for args, kwargs in [(([], []), dict(cols=1, rows=1)), (([c], []), dict(cols=1, rows=1)), (([c, c], [n, n]), dict(cols=1, rows=1)), (([c], [frame((0, 0, 0, 0), (1, 1))]), dict(cols=1, rows=1)), (([c], [n]), dict(cols=1, rows=1, max_bytes=1)), (([c], [n]), dict(cols=0, rows=1)), (([c], [n]), dict(cols=1, rows=1, gutter=-1))]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bake_flipbook(*args, **kwargs)


if __name__ == '__main__':
    unittest.main()
