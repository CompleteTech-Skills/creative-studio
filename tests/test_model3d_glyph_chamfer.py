"""Straight symmetric glyph chamfers preserve a closed, usable solid."""
import collections
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from typography_3d import extrude_rings
from typography_builtin import glyph


def volume(positions, faces):
    result = 0.0
    for face in faces:
        a, b, c = (positions[index] for index in face)
        result += (a[0] * (b[1] * c[2] - b[2] * c[1])
                   + a[1] * (b[2] * c[0] - b[0] * c[2])
                   + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6
    return result


def remove_collinear(ring):
    points = list(ring)
    while True:
        keep = [index for index, point in enumerate(points)
                if ((point[0] - points[index - 1][0])
                    * (points[(index + 1) % len(points)][1] - point[1])
                    - (point[1] - points[index - 1][1])
                    * (points[(index + 1) % len(points)][0] - point[0])) != 0]
        if len(keep) == len(points):
            return points
        points = [points[index] for index in keep]


def preset(depth=.001, segments=1, miter_limit=2.5):
    return dict(bevel_depth_m=depth, bevel_segments=segments, bevel_profile='chamfer',
                miter_limit=miter_limit)


class GlyphChamferTests(unittest.TestCase):
    def assert_solid(self, mesh):
        positions, faces = mesh['positions'], mesh['faces']
        edges = collections.Counter((a, b) for face in faces
                                    for a, b in zip(face, face[1:] + face[:1]))
        self.assertTrue(edges)
        for a, b in edges:
            self.assertEqual(edges[a, b], 1)
            self.assertEqual(edges[b, a], 1)
        self.assertGreater(volume(positions, faces), 0)
        self.assertEqual(len(mesh['normals']), len(faces))
        self.assertEqual(len(mesh['uvs']), len(faces))
        for face, normal, uvs in zip(faces, mesh['normals'], mesh['uvs']):
            self.assertTrue(all(math.isfinite(value) for value in normal))
            self.assertAlmostEqual(sum(value * value for value in normal), 1.0)
            a, b, c = (positions[index] for index in face)
            ab = [b[i] - a[i] for i in range(3)]
            ac = [c[i] - a[i] for i in range(3)]
            cross = (ab[1] * ac[2] - ab[2] * ac[1],
                     ab[2] * ac[0] - ab[0] * ac[2],
                     ab[0] * ac[1] - ab[1] * ac[0])
            self.assertGreater(sum(value * value for value in cross), 1e-24)
            self.assertEqual(len(uvs), 3)
            self.assertTrue(all(math.isfinite(v) and 0 <= v <= 1 for uv in uvs for v in uv))

    def test_rectangle_has_measured_inset_and_preserves_total_depth(self):
        mesh = extrude_rings([[(0, 0), (.02, 0), (.02, .03), (0, .03)]], .008, preset(segments=2))
        self.assert_solid(mesh)
        self.assertAlmostEqual(min(p[2] for p in mesh['positions']), 0)
        self.assertAlmostEqual(max(p[2] for p in mesh['positions']), .008)
        self.assertEqual({round(p[2], 6) for p in mesh['positions']}, {.0, .0005, .001, .007, .0075, .008})
        front = [p for p in mesh['positions'] if abs(p[2] - .008) < 1e-12]
        self.assertAlmostEqual(min(p[0] for p in front), .001)
        self.assertAlmostEqual(max(p[0] for p in front), .019)
        self.assertAlmostEqual(min(p[1] for p in front), .001)
        self.assertAlmostEqual(max(p[1] for p in front), .029)

    def test_acute_corner_obeys_miter_limit_and_stays_manifold(self):
        acute = [(0, 0), (.02, 0), (.001, .004)]
        mesh = extrude_rings([acute], .01, preset(.0002, miter_limit=2.5))
        self.assert_solid(mesh)
        cap = [point[:2] for point in mesh['positions'] if abs(point[2] - .01) < 1e-12]
        self.assertEqual(len(cap), len(acute))
        self.assertTrue(all(min(math.dist(point, vertex) for vertex in acute) <= .0005 + 1e-12
                            for point in cap))

    def test_two_counter_glyph_keeps_both_holes_through_bevel(self):
        _, contours = glyph('B')
        rings = [remove_collinear(contour) for contour in contours]
        self.assertEqual(len(rings), 3)
        mesh = extrude_rings(rings, .01, preset(.0005))
        self.assert_solid(mesh)
        # Each counter remains a through opening in the bevelled front cap.
        for x, y in ((.2, .2), (.2, .5)):
            self.assertFalse(any(min(mesh['positions'][i][0] for i in face) < x
                                 < max(mesh['positions'][i][0] for i in face)
                                 and min(mesh['positions'][i][1] for i in face) < y
                                 < max(mesh['positions'][i][1] for i in face)
                                 and min(mesh['positions'][i][2] for i in face) <= .005
                                 <= max(mesh['positions'][i][2] for i in face)
                                 for face in mesh['faces']))

    def test_bevel_that_collapses_rectangle_is_rejected(self):
        square = [(0, 0), (.02, 0), (.02, .03), (0, .03)]
        with self.assertRaises(ValueError):
            extrude_rings([square], .04, preset(.011))

    def test_zero_width_is_the_straight_extrusion_regression(self):
        rings = [[(0, 0), (.02, 0), (.02, .03), (0, .03)]]
        straight = extrude_rings(rings, .008)
        zero = extrude_rings(rings, .008, preset(0))
        self.assertEqual(zero, straight)
        self.assert_solid(zero)


if __name__ == '__main__':
    unittest.main()
