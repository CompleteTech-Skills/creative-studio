"""Straight solid extrusion topology and metric checks."""
import collections
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from typography_3d import extrude_rings
from typography_builtin import glyph


def signed_volume(vertices, faces):
    total = 0.0
    for face in faces:
        a, b, c = (vertices[i] for i in face)
        total += (a[0]*(b[1]*c[2]-b[2]*c[1])
                  + a[1]*(b[2]*c[0]-b[0]*c[2])
                  + a[2]*(b[0]*c[1]-b[1]*c[0])) / 6
    return total


def area2(ring):
    return sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(ring, ring[1:]+ring[:1]))


def remove_collinear(ring):
    points = list(ring)
    while True:
        keep = [index for index, at in enumerate(points)
                if ((at[0]-points[index-1][0])*(points[(index+1) % len(points)][1]-at[1])
                    - (at[1]-points[index-1][1])*(points[(index+1) % len(points)][0]-at[0])) != 0]
        if len(keep) == len(points):
            return points
        points = [points[index] for index in keep]


class Typography3DExtrusionTests(unittest.TestCase):
    def assert_closed_oriented(self, mesh):
        vertices, faces = mesh['positions'], mesh['faces']
        uses = collections.Counter()
        for face in faces:
            self.assertEqual(len(face), 3)
            for a, b in zip(face, face[1:]+face[:1]):
                uses[(a, b)] += 1
        self.assertTrue(uses)
        for a, b in uses:
            self.assertEqual(uses[(a, b)], 1)
            self.assertEqual(uses[(b, a)], 1)
        self.assertGreater(signed_volume(vertices, faces), 0)

    def verify_solid(self, rings, depth):
        mesh = extrude_rings(rings, depth)
        self.assert_closed_oriented(mesh)
        area = sum(area2(r) for r in rings) / 2
        self.assertAlmostEqual(signed_volume(mesh['positions'], mesh['faces']), area * depth)
        # Canonical z extents are back=0 and front=depth, with finite meter positions.
        self.assertEqual(min(p[2] for p in mesh['positions']), 0)
        self.assertEqual(max(p[2] for p in mesh['positions']), depth)
        self.assertTrue(all(math.isfinite(v) for p in mesh['positions'] for v in p))
        self.assertEqual(len(mesh['normals']), len(mesh['faces']))
        self.assertEqual(len(mesh['uvs']), len(mesh['faces']))
        for face, normal, face_uvs in zip(mesh['faces'], mesh['normals'], mesh['uvs']):
            self.assertAlmostEqual(math.sqrt(sum(x*x for x in normal)), 1)
            a, b, c = (mesh['positions'][i] for i in face)
            ab, ac = ([b[i]-a[i] for i in range(3)], [c[i]-a[i] for i in range(3)])
            geometric = (ab[1]*ac[2]-ab[2]*ac[1], ab[2]*ac[0]-ab[0]*ac[2], ab[0]*ac[1]-ab[1]*ac[0])
            self.assertGreater(sum(x*y for x, y in zip(geometric, normal)), 0)
            self.assertEqual(len(face_uvs), 3)
            self.assertTrue(all(len(uv) == 2 and all(0 <= value <= 1 for value in uv)
                                for uv in face_uvs))
        return mesh

    def test_simple_outline_has_closed_outward_solid(self):
        self.verify_solid([[(0, 0), (.02, 0), (.02, .03), (0, .03)]], .004)

    def test_two_counter_outline_keeps_holes_open_through_solid(self):
        # The built-in B has two counters with boundaries in the opposite winding.
        _, contours = glyph('B')
        rings = [remove_collinear(contour) for contour in contours]
        self.assertEqual(len(rings), 3)
        mesh = self.verify_solid(rings, .006)
        for x, y in ((.2, .2), (.2, .5)):
            self.assertFalse(any(min(mesh['positions'][i][0] for i in f) < x < max(mesh['positions'][i][0] for i in f)
                                 and min(mesh['positions'][i][1] for i in f) < y < max(mesh['positions'][i][1] for i in f)
                                 and min(mesh['positions'][i][2] for i in f) <= .003 <= max(mesh['positions'][i][2] for i in f)
                                 for f in mesh['faces']))

    def test_invalid_depth_and_rings_are_rejected(self):
        square = [(0, 0), (1, 0), (1, 1), (0, 1)]
        for depth in (True, 0, -1, float('nan'), float('inf'), 10**1000):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                extrude_rings([square], depth)
        for rings in ([], [[(0, 0), (1, 0)]], [[(0, 0), (1, 0), (1, 0), (0, 1)]],
                      [[(0, 0), (2, 2), (0, 2), (2, 0)]],
                      [[(0, 0), (4, 0), (4, 4), (0, 4)], [(0, 1), (2, 1), (2, 2), (0, 2)]],
                      [[(index, index * index) for index in range(257)]]):
            with self.subTest(rings=rings), self.assertRaises(ValueError):
                extrude_rings(rings, .1)


if __name__ == '__main__':
    unittest.main()
