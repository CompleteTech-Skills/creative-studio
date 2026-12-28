"""Offline catenary samples in canonical coordinates."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from geonodes_presets_curves import cable_sweep, MAX_SAMPLES


class CableSweepTests(unittest.TestCase):
    def test_analytical_catenary_and_distances(self):
        # a=2, anchors at x=+-2: y=2*cosh(x/2)-2*cosh(1).
        sag = 2 * (math.cosh(1) - 1)
        points, u = cable_sweep((-2, 0, 0), (2, 0, 0), sag, 9)
        self.assertEqual(points[0], [-2, 0, 0])
        self.assertEqual(points[-1], [2, 0, 0])
        for i, point in enumerate(points):
            x = -2 + i / 2
            self.assertAlmostEqual(point[1], 2 * (math.cosh(x / 2) - math.cosh(1)), places=12)
            self.assertAlmostEqual(point[1], points[-1-i][1], places=12)
        lengths = [math.dist(a, b) for a, b in zip(points, points[1:])]
        self.assertEqual((u[0], u[-1]), (0, 1))
        self.assertTrue(all(a < b for a, b in zip(u, u[1:])))
        for i in range(1, len(u)-1):
            self.assertAlmostEqual(u[i], sum(lengths[:i]) / sum(lengths), places=14)

    def test_diagonal_and_straight(self):
        start, end = (1, 3, -2), (4, 3, 2)
        points, u = cable_sweep(start, end, 1, 5)
        self.assertEqual(points[2], [2.5, 2, 0])
        for i, p in enumerate(points):
            self.assertAlmostEqual(p[0], 1 + 3 * i / 4)
            self.assertAlmostEqual(p[2], -2 + i)
            self.assertAlmostEqual(p[1], points[-1-i][1])
        straight, u = cable_sweep(start, end, 0, 5)
        self.assertEqual(straight, [[1+3*i/4, 3, -2+i] for i in range(5)])
        self.assertEqual(u, [0, .25, .5, .75, 1])

    def test_shallow_sag_and_even_samples(self):
        points, u = cable_sweep((0, 0, 0), (10, 0, 0), 1e-10, 11)
        self.assertAlmostEqual(points[5][1], -1e-10, delta=1e-22)
        self.assertAlmostEqual(points[2][1], -1e-10 * (1 - .6**2), delta=1e-21)
        points, u = cable_sweep((0, 0, 0), (10, 0, 0), .5, 4)
        self.assertEqual(len(points), 4)
        self.assertTrue(all(a < b for a, b in zip(u, u[1:])))

    def test_rejects_collapsed_horizontal_steps(self):
        offset = 536870912.0
        next_offset = math.nextafter(offset, math.inf)
        for start, end in [
            ((offset, 0, 0), (next_offset, 0, 0)),
            ((0, 0, offset), (0, 0, next_offset)),
            ((next_offset, 0, next_offset), (offset, 0, offset)),
        ]:
            for sag in (0, 1e-9):
                with self.subTest(start=start, end=end, sag=sag):
                    with self.assertRaises(ValueError):
                        cable_sweep(start, end, sag, 3)

    def test_invalid_and_excessive_requests(self):
        for start, end, sag, samples in [
            ((0, 0, 0), (0, 0, 0), 0, 2),
            ((0, 0, 0), (1, 1, 0), 0, 2),
            ((0, 0, 0), (1, 0, 0), -1, 2),
            ((0, 0, 0), (1, 0, 0), float('nan'), 2),
            ((0, 0, 0), (1, 0, 0), 1001, 2),
            ((0, 0, 0), (1, 0, 0), 0, MAX_SAMPLES+1),
            ((0, 0, 0), (1, 0, 0), 0, 1),
            ((0, 0, 0), (1, 0, 0), 0, True),
            ((0, 0), (1, 0, 0), 0, 2),
            ((0, 0, 0), (float('inf'), 0, 0), 0, 2),
            ((0, 0, 0), (1e-12, 0, 0), 0, 2),
            ((0, 0, 0), (1e20, 0, 0), 0, 2),
            ((0, 1e9, 0), (1, 1e9, 0), 1e-20, 3),
        ]:
            with self.subTest(start=start, end=end, sag=sag, samples=samples):
                with self.assertRaises(ValueError):
                    cable_sweep(start, end, sag, samples)


if __name__ == '__main__':
    unittest.main()
