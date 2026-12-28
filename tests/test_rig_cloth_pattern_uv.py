import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cloth_pattern_uv import render_weave, sample_weave


class WeaveTests(unittest.TestCase):
    def test_allocation_check_without_checkout_on_import_path(self):
        # Delivery discovers tests without adding the checkout root to sys.path.
        result = subprocess.run(
            [sys.executable, '-I', str(Path(__file__).resolve()),
             'WeaveTests.test_reject_invalid_before_allocating'],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_repeat_renders_and_materials(self):
        outputs = []
        for fabric in ('cotton_twill', 'denim', 'knit_rib', 'ripstop_nylon'):
            maps = render_weave(fabric, (48, 40), (0.012, 0.009), 32)
            again = render_weave(fabric, (48, 40), (0.012, 0.009), 32)
            self.assertEqual(set(maps), {'albedo', 'normal', 'roughness'})
            for name in maps:
                self.assertEqual(maps[name].mode, 'RGBA')
                self.assertEqual(maps[name].tobytes(), again[name].tobytes())
                self.assertEqual(maps[name].size, (48, 40))
            outputs.append(maps['albedo'].tobytes())
        self.assertEqual(len(set(outputs)), 4)

    def test_periodic_in_rotated_physical_coordinates(self):
        for fabric in ('cotton_twill', 'denim', 'knit_rib', 'ripstop_nylon'):
            for angle in (0, 37, 90):
                theta = math.radians(angle)
                warp = (math.cos(theta), math.sin(theta))
                weft = (-warp[1], warp[0])
                x, y = 0.00231, -0.00173
                base = sample_weave(fabric, (x, y), (0.012, 0.009), angle)
                for dx, dy in ((warp[0]*0.012, warp[1]*0.012),
                               (weft[0]*0.009, weft[1]*0.009)):
                    repeated = sample_weave(fabric, (x+dx, y+dy), (0.012, 0.009), angle)
                    for a, b in zip(base, repeated):
                        for av, bv in zip(a, b):
                            self.assertAlmostEqual(av, bv, places=10)

    def test_periodicity_at_position_limit(self):
        for repeat in ((1e-6, 1e-6), (0.012, 0.009), (10., 10.)):
            limit = 1024 * min(repeat)
            for angle in (0, 37, 90):
                c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
                for dx, dy in ((repeat[0] * c, repeat[0] * s),
                               (-repeat[1] * s, repeat[1] * c)):
                    with self.subTest(repeat=repeat, angle=angle, step=(dx, dy)):
                        x, y = math.copysign(limit, dx), math.copysign(limit, dy)
                        edge = sample_weave('ripstop_nylon', (x, y), repeat, angle)
                        inner = sample_weave('ripstop_nylon', (x-dx, y-dy), repeat, angle)
                        for a, b in zip(edge, inner):
                            for av, bv in zip(a, b):
                                self.assertAlmostEqual(av, bv, places=10)

    def test_position_limit_uses_shorter_repeat_on_both_axes(self):
        for repeat in ((1e-6, 1e-6), (1e-6, 10.), (10., 1e-6)):
            outside = math.nextafter(1024 * min(repeat), math.inf)
            for point in ((999999.000002, 0), (999999.000003, 0),
                          (-outside, 0), (0, outside)):
                for angle in (0, 37):
                    with self.subTest(repeat=repeat, point=point, angle=angle):
                        with self.assertRaises(ValueError):
                            sample_weave('ripstop_nylon', point, repeat, angle)

    def test_rotation_and_normal_lengths(self):
        for fabric in ('cotton_twill', 'denim', 'knit_rib', 'ripstop_nylon'):
            a = sample_weave(fabric, (0.0021, 0.0032), (0.012, 0.009), 0)
            b = sample_weave(fabric, (-0.0032, 0.0021), (0.012, 0.009), 90)
            self.assertAlmostEqual(a[0][0], b[0][0])
            self.assertAlmostEqual(a[1][0], b[1][0])
            self.assertAlmostEqual(a[2][0], b[2][1])
            self.assertAlmostEqual(a[2][1], -b[2][0])
            normal = render_weave(fabric, (32, 32), (0.012, 0.009), 17)['normal']
            for pixel in normal.get_flattened_data():
                vector = [(c / 255 * 2 - 1) for c in pixel[:3]]
                self.assertAlmostEqual(sum(c*c for c in vector), 1, delta=0.015)
                self.assertGreater(vector[2], 0)

    def test_render_matches_physical_sample(self):
        width, height = 32, 24
        repeat = (0.012, 0.009)
        angle = 37
        theta = math.radians(angle)
        cosine, sine = math.cos(theta), math.sin(theta)
        maps = render_weave('denim', (width, height), repeat, angle)
        for x, y in ((0, 0), (7, 13), (31, 23)):
            u, v = (x + .5) / width * repeat[0], (y + .5) / height * repeat[1]
            color, roughness, normal = sample_weave(
                'denim', (u * cosine - v * sine, u * sine + v * cosine), repeat, angle)
            for name, values in (('albedo', color), ('roughness', roughness * 3),
                                 ('normal', tuple(n * .5 + .5 for n in normal))):
                for actual, expected in zip(maps[name].getpixel((x, y)), values):
                    self.assertAlmostEqual(actual / 255, expected, delta=1 / 255)

    def test_reject_invalid_before_allocating(self):
        with patch('cloth_pattern_uv.Image.new') as allocate:
            with self.assertRaises(ValueError):
                render_weave('denim', (10, 10), (float('nan'), 1), 0)
            allocate.assert_not_called()
        for size in ((0, 10), (2049, 1), (1025, 1025), (3.0, 4), (True, 4)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                render_weave('denim', size, (0.01, 0.01), 0)
        for repeat in ((0, 1), (-1, 1), (float('nan'), 1), (1, float('inf'))):
            with self.subTest(repeat=repeat), self.assertRaises(ValueError):
                render_weave('denim', (2, 2), repeat, 0)
        for angle in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                render_weave('denim', (2, 2), (1, 1), angle)
        with self.assertRaises(ValueError):
            render_weave('unknown', (2, 2), (1, 1), 0)


if __name__ == '__main__':
    unittest.main()
