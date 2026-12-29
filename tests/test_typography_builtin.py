"""Geometry checks for the built-in single-glyph outline provider."""
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from typography_builtin import glyph


def area(ring):
    return sum(x * v - u * y for (x, y), (u, v) in zip(ring, ring[1:] + ring[:1])) / 2


def intersects(a, b, c, d):
    def cross(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    def on(p, q, r):
        return (min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and
                min(p[1], q[1]) <= r[1] <= max(p[1], q[1]))
    ab, ac, cd, ce = cross(a,b,c), cross(a,b,d), cross(c,d,a), cross(c,d,b)
    return ((ab * ac < 0 and cd * ce < 0) or
            (ab == 0 and on(a,b,c)) or (ac == 0 and on(a,b,d)) or
            (cd == 0 and on(c,d,a)) or (ce == 0 and on(c,d,b)))


def contains(ring, p):
    x, y = p
    return sum((a[1] > y) != (b[1] > y) and
               x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]
               for a, b in zip(ring, ring[1:] + ring[:1])) % 2 == 1


class BuiltinTests(unittest.TestCase):
    def test_repertoire_geometry(self):
        for n in range(32, 127):
            with self.subTest(char=chr(n)):
                advance, rings = glyph(chr(n))
                self.assertTrue(math.isfinite(advance) and advance > 0)
                self.assertEqual((advance, rings), glyph(chr(n)))
                self.assertLessEqual(sum(map(len, rings)), 4096)
                self.assertEqual(bool(rings), n != 32)
                for index, ring in enumerate(rings):
                    for other in rings[index + 1:]:
                        for a, b in zip(ring, ring[1:] + ring[:1]):
                            for c, d in zip(other, other[1:] + other[:1]):
                                self.assertFalse(intersects(a, b, c, d))
                    self.assertGreaterEqual(len(ring), 3)
                    self.assertTrue(all(math.isfinite(v) for p in ring for v in p))
                    self.assertNotEqual(area(ring), 0)
                    for i, a in enumerate(ring):
                        b = ring[(i + 1) % len(ring)]
                        self.assertNotEqual(a, b)
                        for j in range(i + 1, len(ring)):
                            if j in (i+1, len(ring)-1 if i == 0 else -1):
                                continue
                            self.assertFalse(intersects(a, b, ring[j], ring[(j+1)%len(ring)]))
                    depth = sum(contains(other, ring[0]) for other in rings if other is not ring)
                    self.assertEqual(area(ring) > 0, depth % 2 == 0)

    def test_holes_and_distinct_shapes(self):
        for char, minimum in [('A', 1), ('B', 2), ('O', 1), ('8', 2), ('&', 1)]:
            with self.subTest(char=char):
                self.assertGreaterEqual(sum(area(r) < 0 for r in glyph(char)[1]), minimum)
        for group in ('ABC', '018', 'ilI', '.,:', 'aeg'):
            shapes = [glyph(c)[1] for c in group]
            self.assertEqual(len({str(s) for s in shapes}), len(group))
        self.assertGreaterEqual(len(glyph('i')[1]), 2)
        self.assertGreaterEqual(len(glyph(':')[1]), 2)

    def test_rejects_outside_repertoire(self):
        for value in ('', 'AA', '\n', '\x7f', 'é', '😀', None, 65):
            with self.subTest(value=value):
                with self.assertRaises((ValueError, TypeError)):
                    glyph(value)


if __name__ == '__main__':
    unittest.main()
