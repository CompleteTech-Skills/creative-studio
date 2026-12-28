"""Offline 2D title sampling and compositing with caller-supplied masks."""
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from typography_motion import Bar, Glyph, Reveal, render_frame, sample_glyph


class TitleMotionTests(unittest.TestCase):
    def setUp(self):
        self.mask = Image.new('L', (8, 8), 255)
        self.glyphs = [Glyph(self.mask, (8, 8)), Glyph(self.mask, (24, 8))]
        self.reveal = Reveal(stagger=5, duration=10, overshoot=0.25)

    def test_stagger_overshoot_and_settling(self):
        self.assertEqual(sample_glyph(0, 0, self.reveal), (0, 0))
        scale, opacity = sample_glyph(5, 0, self.reveal)
        self.assertGreater(scale, 1)
        self.assertGreater(opacity, 0)
        self.assertEqual(sample_glyph(5, 1, self.reveal), (0, 0))
        self.assertEqual(sample_glyph(20, 1, self.reveal), (1, 1))
        initial = render_frame((48, 32), self.glyphs, 0, self.reveal)
        middle = render_frame((48, 32), self.glyphs, 5, self.reveal)
        settled = render_frame((48, 32), self.glyphs, 20, self.reveal)
        self.assertIsNone(initial.getbbox())
        self.assertGreater(middle.getpixel((11, 11))[3], 0)
        self.assertEqual(middle.getpixel((27, 11))[3], 0)
        self.assertEqual(settled.getpixel((27, 11))[3], 255)

    def test_seeded_flicker_is_independent_of_request_order(self):
        reveal = Reveal(stagger=0, duration=4, seed=73, flicker=0.6)
        first = render_frame((48, 32), self.glyphs, 12, reveal).tobytes()
        render_frame((48, 32), self.glyphs, 18, reveal)
        self.assertEqual(first, render_frame((48, 32), self.glyphs, 12, reveal).tobytes())
        self.assertNotEqual(first, render_frame((48, 32), self.glyphs, 13, reveal).tobytes())
        self.assertNotEqual(first, render_frame((48, 32), self.glyphs, 12,
                                                Reveal(stagger=0, duration=4, seed=74, flicker=0.6)).tobytes())

    def test_clipping_bars_antialias_and_zero_transparent_rgb(self):
        glyph = Glyph(self.mask, (-4, 4), (255, 10, 40, 180))
        bar = Bar((5, 18, 35, 28), (20, 90, 210, 200), radius=4)
        frame = render_frame((48, 36), [glyph], 30, self.reveal, bars=[bar])
        self.assertEqual(frame.mode, 'RGBA')
        self.assertEqual(frame.size, (48, 36))
        self.assertGreater(frame.getpixel((0, 7))[3], 0)
        self.assertTrue(any(0 < p[3] < 200 for p in frame.crop((5, 18, 10, 23)).getdata()))
        for pixel in frame.getdata():
            if pixel[3] == 0:
                self.assertEqual(pixel, (0, 0, 0, 0))
        self.assertEqual(frame.getpixel((47, 35)), (0, 0, 0, 0))
        self.assertEqual(render_frame((48, 36), [Glyph(self.mask, (-30, -30))], 30,
                                      self.reveal).getbbox(), None)

    def test_invalid_frame_dimensions(self):
        for size in [(0, 3), (-1, 2), (2, 0), (1.5, 4), (True, 4), (100000, 100000)]:
            with self.subTest(size=size), self.assertRaises(ValueError):
                render_frame(size, self.glyphs, 0, self.reveal)

    def test_rounded_bar_has_exact_straight_edges(self):
        bar = Bar((8, 4, 27, 27), (10, 20, 30, 255), radius=4)
        alpha = render_frame((32, 32), [], 0, bars=[bar]).getchannel('A')
        for i in range(32):
            self.assertEqual(alpha.getpixel((i, 16)), 255 if 8 <= i <= 27 else 0, i)
            self.assertEqual(alpha.getpixel((16, i)), 255 if 4 <= i <= 27 else 0, i)

    def test_square_bar_uses_inclusive_far_edges(self):
        for rect, size in [((0, 0, 9, 9), (10, 10)),
                           ((-2, -3, 9, 9), (10, 10)),
                           ((0, 0, 0, 0), (1, 1))]:
            with self.subTest(rect=rect, size=size):
                frame = render_frame(size, [], 0, bars=[Bar(rect, (10, 20, 30, 255))])
                self.assertEqual(frame.getchannel('A').getextrema(), (255, 255))

    def test_square_bar_has_exact_coverage_inside_frame(self):
        for rect, bounds in [((5, 5, 5, 5), (5, 5, 5, 5)),
                             ((-2, 3, 2, 7), (0, 3, 2, 7)),
                             ((7, 8, 15, 15), (7, 8, 10, 10))]:
            with self.subTest(rect=rect):
                frame = render_frame((11, 11), [], 0,
                                     bars=[Bar(rect, (10, 20, 30, 255))])
                left, top, right, bottom = bounds
                for y in range(11):
                    for x in range(11):
                        expected = (10, 20, 30, 255) if left <= x <= right and top <= y <= bottom else (0, 0, 0, 0)
                        self.assertEqual(frame.getpixel((x, y)), expected, (x, y))


if __name__ == '__main__':
    unittest.main()
