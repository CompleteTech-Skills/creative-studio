"""Offline outline-to-lower-third acceptance for the built-in alphabet."""
import io
from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from typography_builtin import glyph
from typography_caps import triangulate_rings
from typography_motion import Glyph, Reveal, render_frame


TEXT = 'CREATIVE-08'
SCALE = 100
MASK_SIZE = (60, 70)
ORIGIN = (4, 8)
STEP = 65


def signed_area(ring):
    return math.fsum(x * v - u * y for (x, y), (u, v) in
                     zip(ring, ring[1:] + ring[:1])) / 2


def triangle_area(a, b, c):
    return ((b[0] - a[0]) * (c[1] - a[1]) -
            (b[1] - a[1]) * (c[0] - a[0])) / 2


def remove_collinear(ring):
    # The provider traces grid edges one cell at a time; caps rejects redundant
    # collinear vertices. Keep the original coordinates and all actual corners.
    result = []
    for i, point in enumerate(ring):
        a, b, c = (tuple(map(Fraction, p)) for p in
                   (ring[i - 1], point, ring[(i + 1) % len(ring)]))
        if triangle_area(a, b, c):
            result.append(point)
    return tuple(result)


def mask_from_triangles(vertices, faces):
    mask = Image.new('L', MASK_SIZE, 0)
    draw = ImageDraw.Draw(mask)
    for face in faces:
        draw.polygon([(round(vertices[i][0] * SCALE),
                       round(MASK_SIZE[1] - vertices[i][1] * SCALE))
                      for i in face], fill=255)
    return mask


class TypographyAcceptanceTests(unittest.TestCase):
    def test_builtin_outlines_to_staggered_lower_third(self):
        positioned = []
        for index, char in enumerate(TEXT):
            with self.subTest(char=char, index=index):
                advance, rings = glyph(char)
                self.assertGreater(advance, 0)
                self.assertTrue(rings)
                vertices, faces, _ = triangulate_rings(tuple(remove_collinear(r) for r in rings))
                self.assertTrue(faces)
                areas = [triangle_area(*(vertices[i] for i in face)) for face in faces]
                self.assertTrue(all(area > 0 for area in areas))
                # The provider winds outer rings positively and counters negatively.
                occupied = math.fsum(signed_area(ring) for ring in rings)
                self.assertGreater(occupied, 0)
                self.assertAlmostEqual(math.fsum(areas), occupied, places=9)
                positioned.append(Glyph(mask_from_triangles(vertices, faces),
                                        (ORIGIN[0] + index * STEP, ORIGIN[1])))

        size = (ORIGIN[0] * 2 + STEP * len(TEXT), 90)
        reveal = Reveal(stagger=6, duration=4, overshoot=0)
        initial = render_frame(size, positioned, 0, reveal)
        early = render_frame(size, positioned, 5, reveal)
        settled = render_frame(size, positioned, 100, reveal)
        self.assertIsNone(initial.getbbox())
        # C has ink near its upper left; the following R has not started yet.
        self.assertEqual(early.getpixel((ORIGIN[0] + 5, ORIGIN[1] + 15))[3], 255)
        self.assertEqual(early.getpixel((ORIGIN[0] + STEP + 5, ORIGIN[1] + 15))[3], 0)
        self.assertGreater(settled.getpixel((ORIGIN[0] + STEP + 5, ORIGIN[1] + 15))[3], 0)
        self.assertEqual(settled.getpixel((0, 0)), (0, 0, 0, 0))
        for index, char in enumerate(TEXT):
            x = ORIGIN[0] + index * STEP
            with self.subTest(glyph=char, index=index):
                self.assertIsNotNone(settled.crop((x, ORIGIN[1], x + MASK_SIZE[0],
                                                   ORIGIN[1] + MASK_SIZE[1])).getbbox())
        # Interior samples are well away from rasterized edges: one counter in 0,
        # and the upper and lower counters in 8.
        for char, points in [('0', [(15, 15)]), ('8', [(25, 15), (25, 55)])]:
            x = ORIGIN[0] + TEXT.index(char) * STEP
            for dx, dy in points:
                with self.subTest(counter=char, point=(dx, dy)):
                    self.assertEqual(settled.getpixel((x + dx, ORIGIN[1] + dy)), (0, 0, 0, 0))
                    for stroke_x in (5, 45):
                        self.assertEqual(settled.getpixel((x + stroke_x, ORIGIN[1] + dy))[3], 255)

        def png_bytes(frame):
            output = io.BytesIO()
            frame.save(output, format='PNG')
            return output.getvalue()

        encoded = png_bytes(settled)
        self.assertEqual(encoded, png_bytes(render_frame(size, positioned, 100, reveal)))
        with Image.open(io.BytesIO(encoded)) as decoded:
            self.assertEqual(decoded.mode, 'RGBA')
            self.assertEqual(decoded.size, size)
            self.assertEqual(decoded.tobytes(), settled.tobytes())
            self.assertEqual(png_bytes(decoded), encoded)


if __name__ == '__main__':
    unittest.main()
