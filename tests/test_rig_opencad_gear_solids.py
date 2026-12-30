import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_gears import gear_profile, gear_solid, spur_pair


def signed_volume(vertices, triangles):
    total = 0.0
    for i, j, k in triangles:
        a, b, c = vertices[i], vertices[j], vertices[k]
        total += (a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2]) + a[2]*(b[0]*c[1]-b[1]*c[0])) / 6
    return total


def edge_uses(triangles):
    uses, directions = {}, {}
    for tri in triangles:
        for a, b in zip(tri, tri[1:] + tri[:1]):
            key = tuple(sorted((a, b)))
            uses[key] = uses.get(key, 0) + 1
            directions[key] = directions.get(key, 0) + (1 if a < b else -1)
    return uses, directions


def transform(point, angle, dx=0.0):
    x, y = point
    c, s = math.cos(angle), math.sin(angle)
    return dx+x*c-y*s, x*s+y*c


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def crossing(a, b, c, d):
    return cross(a,b,c)*cross(a,b,d) < -1e-28 and cross(c,d,a)*cross(c,d,b) < -1e-28


def inside(p, polygon):
    x, y = p
    return sum((a[1] > y) != (b[1] > y) and x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]
               for a, b in zip(polygon, polygon[1:]+polygon[:1])) % 2 == 1


class GearSolidTests(unittest.TestCase):
    def test_triangle_budget_includes_both_caps(self):
        args = (0.002, 16, 0.006, 0.004)
        n = len(gear_profile(0.002, 16, samples=2))
        expected = 4 * n * 2
        with patch('opencad_gears.MAX_SOLID_TRIANGLES', expected):
            self.assertEqual(len(gear_solid(*args, samples=2)['triangles']), expected)
        with patch('opencad_gears.MAX_SOLID_TRIANGLES', expected - 1):
            with self.assertRaisesRegex(ValueError, 'triangle limit'):
                gear_solid(*args, samples=2)

    def test_reported_large_solid_exceeds_triangle_budget(self):
        with self.assertRaisesRegex(ValueError, 'triangle limit'):
            gear_solid(0.002, 16, 0.997, 0.004, helix_angle_deg=40)

    def test_dimensions_bore_and_closed_oriented_positive_volume(self):
        width, bore = 0.006, 0.004
        mesh = gear_solid(0.002, 16, width, bore, samples=8)
        vertices, triangles = mesh['vertices'], mesh['triangles']
        self.assertTrue(vertices and triangles)
        self.assertTrue(all(len(t) == 3 and len(set(t)) == 3 for t in triangles))
        self.assertTrue(all(0 <= i < len(vertices) for t in triangles for i in t))
        self.assertAlmostEqual(max(v[2] for v in vertices)-min(v[2] for v in vertices), width)
        self.assertAlmostEqual(min(math.hypot(v[0], v[1]) for v in vertices), bore/2, places=10)
        uses, directions = edge_uses(triangles)
        self.assertTrue(all(count == 2 for count in uses.values()), 'mesh must be closed')
        self.assertTrue(all(value == 0 for value in directions.values()), 'shared edge winding must oppose')
        self.assertGreater(signed_volume(vertices, triangles), 0.0)

    def test_signed_helix_and_zero_helix_planar_outline(self):
        args = (0.002, 16, 0.006, 0.004)
        plain = gear_solid(*args, helix_angle_deg=0, samples=8)
        right = gear_solid(*args, helix_angle_deg=20, samples=8)
        left = gear_solid(*args, helix_angle_deg=-20, samples=8)
        profile = gear_profile(0.002, 16, samples=8)
        n = len(profile)
        bottom_z = min(v[2] for v in plain['vertices'])
        outline = [v[:2] for v in plain['vertices'][:n]
                   if math.isclose(v[2], bottom_z, abs_tol=1e-12)]
        self.assertEqual(len(outline), n)
        for actual, expected in zip(outline, profile):
            self.assertAlmostEqual(actual[0], expected[0], places=12)
            self.assertAlmostEqual(actual[1], expected[1], places=12)
        for mesh, sign in ((right, 1), (left, -1)):
            vertices = mesh['vertices']
            bottom, top = vertices[:n], vertices[2*n:3*n]
            def avg_angle(ring):
                return sum(math.atan2(v[1], v[0]) for v in ring)/n
            delta = math.atan2(math.sin(avg_angle(top)-avg_angle(bottom)), math.cos(avg_angle(top)-avg_angle(bottom)))
            self.assertEqual(math.copysign(1, delta), sign)
            self.assertGreater(abs(delta), 1e-4)
            self.assertAlmostEqual(max(v[2] for v in vertices)-min(v[2] for v in vertices), args[2])

    def test_pair_clearance_over_mesh_cycle(self):
        # Pair uses 0.2 mm total backlash and the phase returned by spur_pair.
        pair = spur_pair(0.002, 16, 32, backlash_m=0.0002, samples=8)
        self.assertAlmostEqual(pair['center_distance_m'], 0.048)
        self.assertEqual(pair['ratio'], -0.5)
        a, b = pair['profiles']
        for step in range(16):
            angle = 2*math.pi*step/16
            x = [transform(p, angle) for p in a]
            y = [transform(p, pair['phase_rad']+angle*pair['ratio'], pair['center_distance_m']) for p in b]
            self.assertFalse(any(inside(p, y) for p in x), f'gear 1 overlaps at step {step}')
            self.assertFalse(any(inside(p, x) for p in y), f'gear 2 overlaps at step {step}')
            self.assertFalse(any(crossing(c,d,e,f) for c,d in zip(x,x[1:]+x[:1]) for e,f in zip(y,y[1:]+y[:1])),
                             f'edge crossing at step {step}')

    def test_invalid_and_bounded_inputs(self):
        for args in ((0.002,16,0,0.004), (0.002,16,0.006,0), (0.002,16,0.006,0.03)):
            with self.subTest(args=args), self.assertRaises(ValueError): gear_solid(*args)
        for kw in ({'helix_angle_deg':90}, {'samples':0}, {'max_twist_step_deg':0},
                   {'helix_angle_deg':20, 'max_twist_step_deg':1e-9}):
            with self.subTest(kw=kw), self.assertRaises(ValueError): gear_solid(0.002,16,0.006,0.004,**kw)


if __name__ == '__main__': unittest.main()
