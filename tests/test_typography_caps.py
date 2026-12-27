"""Pure Python cap geometry and outline preservation."""
import collections
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from typography_caps import triangulate_rings, MAX_POINTS


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def inside_triangle(p, a, b, c):
    return all(v > 0 for v in (cross(a,b,p), cross(b,c,p), cross(c,a,p)))


class CapsTest(unittest.TestCase):
    def verify(self, rings, expected, counters=()):
        vertices, faces, boundaries = triangulate_rings(rings)
        self.assertEqual(len(vertices), sum(map(len, rings)))
        self.assertEqual(len(boundaries), len(rings))
        self.assertEqual(len({i for boundary in boundaries for i in boundary}), len(vertices))
        edges = collections.Counter(tuple(sorted((a,b))) for f in faces for a,b in zip(f, f[1:]+f[:1]))
        for source, boundary in zip(rings, boundaries):
            self.assertEqual(set(map(tuple, source)), {vertices[i] for i in boundary})
            for a,b in zip(boundary, boundary[1:]+boundary[:1]):
                self.assertEqual(edges[tuple(sorted((a,b)))], 1)
        self.assertTrue(all(n in (1,2) for n in edges.values()))
        areas = [cross(*(vertices[i] for i in f))/2 for f in faces]
        self.assertTrue(all(a > 0 for a in areas))
        self.assertAlmostEqual(math.fsum(areas), expected)
        for p in counters:
            self.assertFalse(any(inside_triangle(p, *(vertices[i] for i in f)) for f in faces))
        self.assertEqual((vertices, faces, boundaries), triangulate_rings(rings))

    def test_holes_disconnected_and_winding(self):
        outer = [(0,0),(8,0),(8,10),(0,10)]
        h1 = [(1,1),(3,1),(3,4),(1,4)]
        h2 = [(4,6),(7,6),(7,9),(4,9)]
        dot = [(10,0),(12,0),(12,2),(10,2)]
        rings = [h1, dot, outer, h2]
        self.verify(rings, 69, [(1.7,2.1),(5.1,7.2)])
        vertices, _, boundaries = triangulate_rings(rings)
        signed = [sum(vertices[a][0]*vertices[b][1]-vertices[b][0]*vertices[a][1]
                      for a,b in zip(r, r[1:]+r[:1])) for r in boundaries]
        self.assertEqual([v > 0 for v in signed], [False, True, True, False])
        self.verify([list(reversed(r)) for r in (outer,h1)], 74, [(2,2)])

    def test_concave_and_nearly_collinear(self):
        self.verify([[(0,0),(2,1e-12),(4,0),(4,4),(2,2),(0,4)]], 12-2e-12)

    def test_nested_island(self):
        self.verify([[(0,0),(10,0),(10,10),(0,10)], [(2,2),(8,2),(8,8),(2,8)],
                     [(4,4),(6,4),(6,6),(4,6)]], 68, [(3,3)])

    def test_nested_rings_with_equal_rounded_areas(self):
        def square(a, b):
            return [(a,a), (b,a), (b,b), (a,b)]

        # The middle two squares are strictly nested but round to the same area.
        rings = [square(-4, 4), square(-0.24999999999999986, 1),
                 square(-0.24999999999999983, 0.9999999999999999), square(0, 0.5)]
        for indices in ((0, 1, 2, 3), (3, 2, 1, 0)):
            with self.subTest(order=indices):
                sources = [rings[i] for i in indices]
                vertices, _, boundaries = triangulate_rings(sources)
                for depth, boundary in zip(indices, boundaries):
                    turn = cross(*(vertices[i] for i in boundary[:3]))
                    self.assertEqual(turn > 0, depth % 2 == 0)
                self.verify(sources, 63.75, [(0.1, 0.2)])

    def test_invalid_and_budget(self):
        bad = [[(0,0),(2,2),(0,2),(2,0)],
               [(0,0),(1,0),(1,0),(0,1)],
               [(0,0),(2,0),(1,0),(1,1)],
               [(0,0),(float('nan'),0),(0,1)]]
        for ring in bad:
            with self.subTest(ring=ring), self.assertRaises(ValueError): triangulate_rings([ring])
        with self.assertRaises(ValueError):
            triangulate_rings([[(0,0),(4,0),(4,4),(0,4)], [(0,1),(2,1),(2,2),(0,2)]])
        with self.assertRaises(ValueError):
            triangulate_rings([[(0,0),(4,0),(4,4),(0,4)], [(3,1),(5,1),(5,2),(3,2)]])
        with self.assertRaises(ValueError): triangulate_rings([[(i, i*i) for i in range(MAX_POINTS+1)]])


if __name__ == '__main__': unittest.main()
