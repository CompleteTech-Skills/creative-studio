import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_gears import gear_profile, spur_pair


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def crossing(a, b, c, d):
    return cross(a, b, c)*cross(a, b, d) < -1e-28 and cross(c, d, a)*cross(c, d, b) < -1e-28


def inside(p, poly):
    x, y = p
    return sum((a[1] > y) != (b[1] > y) and x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]
               for a, b in zip(poly, poly[1:]+poly[:1])) % 2 == 1


def transform(poly, angle, dx=0):
    c, s = math.cos(angle), math.sin(angle)
    return [(dx+x*c-y*s, x*s+y*c) for x, y in poly]


class GearTests(unittest.TestCase):
    def test_flank_samples_never_create_zero_length_edges(self):
        with self.assertRaises(ValueError):
            gear_profile(0.002, 16, pressure_angle_deg=1e-8, samples=8)
        for module, teeth, angle, samples in [(0.002, 16, 20, 8),
                                               (0.01, 32, 30, 12),
                                               (1e-200, 16, 20, 8)]:
            with self.subTest(module=module, teeth=teeth, angle=angle):
                profile = gear_profile(module, teeth, pressure_angle_deg=angle, samples=samples)
                for a, b in zip(profile, profile[1:] + profile[:1]):
                    self.assertNotEqual(a, b)

    def test_dimensions_winding_symmetry_and_simple_polygon(self):
        p = gear_profile(0.002, 16, samples=8)
        radii = [math.hypot(*v) for v in p]
        self.assertAlmostEqual(min(radii), 0.0135)
        self.assertAlmostEqual(max(radii), 0.018)
        self.assertTrue(any(abs(r-0.016) < 1e-12 for r in radii))
        self.assertGreater(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(p,p[1:]+p[:1])), 0)
        stride = len(p)//16
        for a, b in zip(transform(p[:stride], 2*math.pi/16), p[stride:2*stride]):
            self.assertAlmostEqual(a[0], b[0]); self.assertAlmostEqual(a[1], b[1])
        edges = list(zip(p, p[1:]+p[:1]))
        for i, (a,b) in enumerate(edges):
            for j in range(i+2, len(edges)):
                if i == 0 and j == len(edges)-1: continue
                self.assertFalse(crossing(a,b,*edges[j]))

    def test_pair_sweep(self):
        pair = spur_pair(0.002, 16, 32, backlash_m=0.0002, samples=8)
        self.assertAlmostEqual(pair['center_distance_m'], 0.048)
        self.assertEqual(pair['ratio'], -0.5)
        a, b = pair['profiles']
        for step in range(8):
            angle = 2*math.pi*step/(16*8)
            x = transform(a, angle)
            y = transform(b, pair['phase_rad'] + angle*pair['ratio'], pair['center_distance_m'])
            self.assertFalse(any(inside(p, y) for p in x))
            self.assertFalse(any(inside(p, x) for p in y))
            for c, d in zip(y, y[1:]+y[:1]):
                for e, f in zip(x, x[1:]+x[:1]):
                    self.assertFalse(crossing(c,d,e,f))

    def test_invalid_and_bounded(self):
        for args in [(0,16), (float('nan'),16), (0.002,2), (0.002, 1000000)]:
            with self.assertRaises(ValueError): gear_profile(*args)
        for kw in [dict(samples=1000000), dict(samples=1), dict(pressure_angle_deg=90), dict(backlash_m=1)]:
            with self.assertRaises(ValueError): gear_profile(0.002,16,**kw)

if __name__ == '__main__': unittest.main()
