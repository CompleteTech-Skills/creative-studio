"""Offline tests for explicitly supplied optical interfaces."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import optics_raytrace

HAS_NUMPY = importlib.util.find_spec('numpy') is not None


@unittest.skipUnless(HAS_NUMPY, 'optional numpy is not installed')
class RayTraceTests(unittest.TestCase):
    def test_normal_incidence_and_fresnel(self):
        result = optics_raytrace.trace([[0, 0, -1]], [[0, 0, 2]], [
            dict(z=0, radius=None, aperture=2, n_before=1, n_after=1.5)])
        self.assertEqual(result['status'].tolist(), ['ok'])
        self.assertAlmostEqual(result['directions'][0, 2], 1)
        self.assertAlmostEqual(result['weight'][0], .96)

    def test_tir_and_aperture_are_distinct(self):
        result = optics_raytrace.trace([[0, 0, -1], [4, 0, -1]],
            [[math.sin(math.radians(50)), 0, math.cos(math.radians(50))], [0, 0, 1]],
            [dict(z=0, radius=None, aperture=2, n_before=1.5, n_after=1)])
        self.assertEqual(result['status'].tolist(), ['tir', 'miss'])

    def test_sphere_forward_cap_and_miss(self):
        result = optics_raytrace.trace([[0, 0, -4], [3, 0, -4], [0, 0, 6]],
            [[0, 0, 1]] * 3,
            [dict(z=0, radius=5, aperture=2, n_before=1, n_after=1.5)])
        self.assertEqual(result['status'].tolist(), ['ok', 'miss', 'miss'])
        self.assertAlmostEqual(result['origins'][0, 2], 0)

    def test_paraxial_thick_lens(self):
        # Vertices at 0 and 5, radii +50 and -50, n=1.5.
        lens = [dict(z=0, radius=50, aperture=10, n_before=1, n_after=1.5),
                dict(z=5, radius=-50, aperture=10, n_before=1.5, n_after=1)]
        result = optics_raytrace.trace([[.01, 0, -5]], [[0, 0, 1]], lens)
        self.assertEqual(result['status'].tolist(), ['ok'])
        p, d = result['origins'][0], result['directions'][0]
        back_focus = -p[0] / d[0] * d[2]
        efl = 1 / ((1.5 - 1) * (1/50 - 1/-50 + (1.5 - 1)*5/(1.5*50*-50)))
        expected_bfl = efl * (1 - (1.5 - 1)*5/(1.5*50))
        self.assertLess(abs(back_focus / expected_bfl - 1), .005)
        self.assertAlmostEqual(sum(d*d), 1)

    def test_indices_per_ray(self):
        result = optics_raytrace.trace([[0, 0, -1]] * 2, [[.1, 0, 1]] * 2,
            [dict(z=0, radius=None, aperture=2, n_before=1, n_after=[1.5, 1.6])])
        self.assertGreater(result['directions'][0, 0], result['directions'][1, 0])
        self.assertGreater(result['weight'][0], result['weight'][1])

    def test_invalid_inputs(self):
        surface = dict(z=0, radius=None, aperture=2, n_before=1, n_after=1.5)
        for direction in ([0, 0, 0], [float('nan'), 0, 1]):
            with self.assertRaises(ValueError):
                optics_raytrace.trace([[0, 0, -1]], [direction], [surface])
        with self.assertRaises(ValueError):
            optics_raytrace.trace([[0, 0, -1]], [[0, 0, 1]], [dict(surface, n_after=0)])


if __name__ == '__main__':
    unittest.main()
