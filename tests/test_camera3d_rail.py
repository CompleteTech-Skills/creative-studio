"""Numerical contract tests for reusable camera3d path sampling."""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from camera3d_rail import RailSampler


def close_vector(test, actual, expected, places=7):
    test.assertEqual(len(actual), len(expected))
    for a, b in zip(actual, expected):
        test.assertAlmostEqual(a, b, places=places)


def distance(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))


class Camera3DRailTests(unittest.TestCase):
    def test_linear_parameter_and_distance_sampling_are_distinct(self):
        rail = RailSampler({'interpolation': 'linear', 'closed': False,
                            'control_points_m': [[0, 0, 0], [1, 0, 0], [10, 0, 0]]})
        parameter = rail.sample(0.5, mode='parameter')
        uniform_distance = rail.sample(0.5, mode='distance')
        close_vector(self, parameter['position'], [1, 0, 0])
        close_vector(self, uniform_distance['position'], [5, 0, 0])
        self.assertAlmostEqual(rail.length, 10)
        self.assertAlmostEqual(parameter['length'], 1)
        close_vector(self, parameter['tangent'], [1, 0, 0])
        self.assertAlmostEqual(parameter['curvature'], 0)

    def test_cubic_bezier_and_curvature(self):
        rail = RailSampler({'interpolation': 'bezier', 'closed': False,
                            'control_points_m': [[0, 0, 0], [0, 2, 0], [2, 2, 0], [2, 0, 0]]})
        result = rail.sample(0.5, mode='parameter')
        close_vector(self, result['position'], [1, 1.5, 0])
        close_vector(self, result['tangent'], [1, 0, 0])
        self.assertAlmostEqual(result['curvature'], 4/3, places=6)
        self.assertAlmostEqual(rail.length, 4, places=7)

    def test_catmull_rom_interpolates_knots_and_tangent(self):
        rail = RailSampler({'interpolation': 'catmull-rom', 'closed': False,
                            'control_points_m': [[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 0]]})
        start = rail.sample(0, mode='parameter')
        knot = rail.sample(0.5, mode='parameter')
        close_vector(self, start['position'], [0, 0, 0])
        close_vector(self, knot['position'], [1.5, 0.5, 0])
        self.assertAlmostEqual(distance(start['position'], rail.sample(1e-5, mode='parameter')['position']) / 1e-5,
                               1.5, delta=0.02)

    def test_curved_distance_samples_match_independent_dense_reference(self):
        points = [[0, 0, 0], [0, 3, 0], [3, 3, 0], [3, 0, 0]]
        rail = RailSampler({'interpolation': 'bezier', 'closed': False, 'control_points_m': points}, tolerance=1e-9)
        # Composite Simpson integration of the analytic Bezier derivative, independent of sampler internals.
        def speed(t):
            u = 1-t
            dx = 3*u*u*(points[1][0]-points[0][0]) + 6*u*t*(points[2][0]-points[1][0]) + 3*t*t*(points[3][0]-points[2][0])
            dy = 3*u*u*(points[1][1]-points[0][1]) + 6*u*t*(points[2][1]-points[1][1]) + 3*t*t*(points[3][1]-points[2][1])
            return math.hypot(dx, dy)
        n = 20000
        h = 1/n
        ref_length = h/3*(speed(0)+speed(1)+4*sum(speed(i*h) for i in range(1,n,2))+2*sum(speed(i*h) for i in range(2,n,2)))
        self.assertAlmostEqual(rail.length, ref_length, delta=2e-5)
        samples = [rail.sample(i/10, mode='distance') for i in range(11)]
        increments = [distance(a['position'], b['position']) for a,b in zip(samples, samples[1:])]
        self.assertLess(max(increments)-min(increments), 0.02)
        for item in samples:
            self.assertAlmostEqual(item['length'], rail.length*item['fraction'], delta=2e-6)

    def test_closed_seam_wraps_distance_and_parameter(self):
        rail = RailSampler({'interpolation': 'linear', 'closed': True,
                            'control_points_m': [[0, 0, 0], [1, 0, 0], [1, 1, 0]]})
        close_vector(self, rail.sample(0, mode='parameter')['position'], [0, 0, 0])
        close_vector(self, rail.sample(1, mode='parameter')['position'], [0, 0, 0])
        close_vector(self, rail.sample(0, mode='distance')['position'], [0, 0, 0])
        close_vector(self, rail.sample(1, mode='distance')['position'], [0, 0, 0])
        self.assertAlmostEqual(rail.length, 2+math.sqrt(2))

    def test_zero_length_is_defined_and_has_no_tangent_or_curvature(self):
        rail = RailSampler({'interpolation': 'linear', 'closed': False,
                            'control_points_m': [[2, 3, 4], [2, 3, 4]]})
        result = rail.sample(0.4, mode='distance')
        self.assertEqual(rail.length, 0)
        close_vector(self, result['position'], [2, 3, 4])
        self.assertIsNone(result['tangent'])
        self.assertIsNone(result['curvature'])

    def test_adaptive_integration_and_inversion_budget_fail_explicitly(self):
        path = {'interpolation': 'bezier', 'closed': False,
                'control_points_m': [[0, 0, 0], [0, 100, 0], [100, -100, 0], [100, 0, 0]]}
        with self.assertRaisesRegex(ValueError, 'tolerance|budget'):
            RailSampler(path, tolerance=1e-14, max_depth=0)
        rail = RailSampler(path)
        with self.assertRaisesRegex(ValueError, 'tolerance|budget'):
            rail.sample(0.37, mode='distance', max_iterations=0)

    def test_results_do_not_depend_on_request_order(self):
        rail = RailSampler({'interpolation': 'bezier', 'closed': False,
                            'control_points_m': [[0, 0, 0], [0, 2, 0], [2, 2, 0], [2, 0, 0]]})
        first = {t: rail.sample(t, mode='distance') for t in (0.1, 0.5, 0.9)}
        second = {t: rail.sample(t, mode='distance') for t in (0.9, 0.1, 0.5)}
        for t in first:
            close_vector(self, first[t]['position'], second[t]['position'], places=12)
            close_vector(self, first[t]['tangent'], second[t]['tangent'], places=12)


if __name__ == '__main__':
    unittest.main()
