"""Numeric scalar curves can be evaluated without a timeline document."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from animation3d_math import bezier
from nla_curves import evaluate_bezier, compute_auto_clamped_handles
from rig_errors import RigError


class CurveTests(unittest.TestCase):
    def test_known_parameters_and_endpoints(self):
        for points in ([(0, 2), (.1, 5), (.8, -1), (1, 4)],
                       [(0, 0), (1, 1), (0, 2), (1, 3)],
                       [(0, 0), (0, 1), (0, 2), (1, 3)]):
            for u in (0, .01, .1, .25, .5, .75, .99, 1):
                time, value = bezier(*points, u)
                self.assertAlmostEqual(evaluate_bezier(points, time), value, delta=1e-7)
        self.assertEqual(evaluate_bezier([(0, 9), (0, 2), (0, 3), (1, 8)], 0), 9)

    def test_almost_stationary_time(self):
        points = [(0, 0), (0, 1), (0, 2), (1, 3)]
        for u in (1e-5, .0001, .001):
            self.assertAlmostEqual(evaluate_bezier(points, u**3), 3*u, delta=1e-9)

    def test_linear_ramp_and_continuity(self):
        keys = [(0, 1), (.01, 1.02), (3, 7), (10, 21)]
        handles = compute_auto_clamped_handles(keys)
        for i in range(len(keys)-1):
            points = [keys[i], handles[i][1], handles[i+1][0], keys[i+1]]
            for j in range(11):
                t = keys[i][0] + (keys[i+1][0]-keys[i][0])*j/10
                self.assertAlmostEqual(evaluate_bezier(points, t), 2*t+1, delta=1e-10)
        for i in range(1, len(keys)-1):
            left, right = handles[i]
            self.assertAlmostEqual((keys[i][1]-left[1])/(keys[i][0]-left[0]),
                                   (right[1]-keys[i][1])/(right[0]-keys[i][0]), places=10)

    def test_extrema_plateau_and_uneven_spacing(self):
        for keys in ([(0, 0), (1, 1), (2, 1)],
                     [(0, 0), (.01, 10), (2, 10.01), (100, -4), (101, 0)]):
            handles = compute_auto_clamped_handles(keys)
            for i in range(len(keys)-1):
                points = [keys[i], handles[i][1], handles[i+1][0], keys[i+1]]
                lo, hi = sorted((keys[i][1], keys[i+1][1]))
                for j in range(101):
                    value = bezier(*points, j/100)[1]
                    self.assertGreaterEqual(value, lo-1e-12)
                    self.assertLessEqual(value, hi+1e-12)
            for i in range(1, len(keys)-1):
                if (keys[i][1]-keys[i-1][1])*(keys[i+1][1]-keys[i][1]) <= 0:
                    self.assertEqual(handles[i][0][1], keys[i][1])
                    self.assertEqual(handles[i][1][1], keys[i][1])

    def test_invalid_inputs(self):
        for points, time in (([(0, 0), (1, 1), (-1, 2), (1, 3)], .5),
                             ([(1, 0), (1, 1), (1, 2), (1, 3)], 1),
                             ([(0, 0), (0, 1), (0, 2)], .5),
                             ([(0, 0), (0, math.nan), (0, 2), (1, 3)], .5),
                             ([(0, 0), (0, 1), (0, 2), (1, 3)], float('inf')),
                             ([(0, 0), (0, 1), (0, 2), (1, 3)], -1)):
            with self.subTest(points=points, time=time), self.assertRaises((RigError, ValueError)):
                evaluate_bezier(points, time)
        for keys in ([], [(0, 0)], [(0, 0), (0, 1)], [(1, 0), (0, 1)],
                     [(0, 0), (1, float('inf'))], [(0, 0), (1, 1e10)], [[0], [1]]):
            with self.subTest(keys=keys), self.assertRaises((RigError, ValueError)):
                compute_auto_clamped_handles(keys)


if __name__ == '__main__':
    unittest.main()
