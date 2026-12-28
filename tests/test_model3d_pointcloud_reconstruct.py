"""Tests for the bounded oriented-point MLS field."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pointcloud_reconstruct import evaluate_mls_field, MAX_POINTS


class FieldTests(unittest.TestCase):
    def test_plane_offsets_and_unsupported(self):
        points = np.array([[x, y, 0.] for x in (-.5, 0, .5) for y in (-.5, 0, .5)])
        normals = np.tile([0., 0., 4.], (len(points), 1))
        field = evaluate_mls_field(points, normals, ((0, 0, -.5), (2, 0, .5)), (3, 1, 3), .8)
        np.testing.assert_allclose(field[0, 0], [-.5, 0, .5], atol=1e-14)
        self.assertTrue(np.isnan(field[2]).all())
        self.assertEqual(field[0, 0, 1], 0)

    def test_sphere_sign_error_flip_and_repeat(self):
        n = 800
        z = 1 - 2 * (np.arange(n) + .5) / n
        theta = np.arange(n) * (np.pi * (3 - np.sqrt(5)))
        points = np.column_stack((np.sqrt(1-z*z)*np.cos(theta), np.sqrt(1-z*z)*np.sin(theta), z))
        bounds = ((.8, 0, 0), (1.2, 0, 0))
        args = (points, points, bounds, (5, 1, 1), .35)
        field = evaluate_mls_field(*args)
        self.assertTrue(np.isfinite(field).all())
        self.assertLess(field[0, 0, 0], 0)
        self.assertGreater(field[-1, 0, 0], 0)
        np.testing.assert_allclose(field[:, 0, 0], np.linspace(-.2, .2, 5), atol=.04)
        np.testing.assert_array_equal(field, evaluate_mls_field(*args))
        np.testing.assert_allclose(evaluate_mls_field(points, -points, bounds, (5, 1, 1), .35), -field)

    def test_input_limits(self):
        p = np.array([[0., 0., 0.]])
        n = np.array([[0., 0., 1.]])
        def call(points=p, normals=n, bounds=((0, 0, 0), (1, 1, 1)), shape=(2, 2, 2), radius=1., **kw):
            return evaluate_mls_field(points, normals, bounds, shape, radius, **kw)
        for kwargs in (dict(points=[]), dict(points=np.full((MAX_POINTS+1, 3), 0.)),
                       dict(normals=[[0, 0, 0]]), dict(normals=[[0, np.nan, 1]]),
                       dict(points=[[np.inf, 0, 0]]), dict(shape=(129, 1, 1)),
                       dict(shape=(2, 0, 1)), dict(shape=(2.5, 1, 1)),
                       dict(radius=0), dict(radius=np.inf),
                       dict(bounds=((0, 0, 0), (1, np.nan, 1))),
                       dict(bounds=((1, 0, 0), (0, 0, 0))), dict(max_work=1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                call(**kwargs)

    def test_sparse_grid_rejected_before_bin_search(self):
        with patch('pointcloud_reconstruct.product', side_effect=AssertionError('started traversal')):
            with self.assertRaisesRegex(ValueError, 'work budget'):
                evaluate_mls_field([[1000]*3], [[1, 0, 0]], ((0,)*3, (127,)*3),
                                   (128,)*3, 1., max_work=1)

    def test_shared_bin_work_budget(self):
        # One preflight visit, two evaluation visits and two candidate checks.
        args = ([[0, 0, 0]], [[1, 0, 0]], ((0, 0, 0), (.5, 0, 0)), (2, 1, 1), 1.)
        budget = 3 * (1 + 125) + 2
        with self.assertRaisesRegex(ValueError, 'work budget'):
            evaluate_mls_field(*args, max_work=budget - 1)
        field = evaluate_mls_field(*args, max_work=budget)
        np.testing.assert_allclose(field[:, 0, 0], [0., .5])

    def test_rounded_bin_boundary_and_budget(self):
        p = [[-.3, 0., 0.]]
        n = [[1., 0., 0.]]
        bounds = ((-1., 0., 0.), (-.2, 0., 0.))
        field = evaluate_mls_field(p, n, bounds, (2, 1, 1), .1)
        self.assertAlmostEqual(field[1, 0, 0], .1)
        # The endpoint's two-bin-away candidate must also count in preflight.
        with self.assertRaises(ValueError):
            evaluate_mls_field(p * 2, n * 2, bounds, (2, 1, 1), .1, max_work=4 * 126 + 1)

    def test_oversized_inputs_rejected_before_conversion(self):
        huge = np.broadcast_to(np.float32(0), (100_000_000, 3))
        p = [[0., 0., 0.]]
        bounds = ((0., 0., 0.), (0., 0., 0.))
        asarray = np.asarray
        def guarded_asarray(value, *args, **kwargs):
            if value is huge:
                self.fail('oversized input reached dtype conversion')
            return asarray(value, *args, **kwargs)
        for args in ((huge, p, bounds), (p, huge, bounds), (p, p, huge)):
            with self.subTest(which=next(i for i, x in enumerate(args) if x is huge)):
                with patch('pointcloud_reconstruct.np.asarray', side_effect=guarded_asarray):
                    with self.assertRaises(ValueError):
                        evaluate_mls_field(*args, (1, 1, 1), 1.)

    def test_large_radius_preserves_small_signed_distance(self):
        field = evaluate_mls_field([[0., 0., 0.]], [[1., 0., 0.]],
                                   ((1e-30, 0., 0.), (1e-30, 0., 0.)),
                                   (1, 1, 1), 1e300)
        self.assertEqual(field[0, 0, 0], 1e-30)

    def test_radius_cutoff_and_budget_counts_candidates(self):
        p = np.array([[0., 0., 0.], [.9, .9, .9]])
        n = np.array([[0., 0., 1.], [0., 0., -1.]])
        field = evaluate_mls_field(p, n, ((0, 0, 0), (0, 0, 0)), (1, 1, 1), 1.)
        self.assertEqual(field[0, 0, 0], 0.)
        with self.assertRaises(ValueError):
            evaluate_mls_field(p, n, ((0, 0, 0), (0, 0, 0)), (1, 1, 1), 1., max_work=2 * 126 + 1)

    def test_radius_cutoff_rounding(self):
        for y, expected in ((480., 31.), (np.nextafter(480., np.inf), np.nan)):
            with self.subTest(y=y):
                bounds = ((31., y, 0.), (31., y, 0.))
                value = evaluate_mls_field([[0., 0., 0.]], [[1., 0., 0.]],
                                           bounds, (1, 1, 1), 481.)[0, 0, 0]
                if np.isnan(expected):
                    self.assertTrue(np.isnan(value))
                else:
                    self.assertEqual(value, expected)

    def test_shape_rejects_long_iterator_without_exhausting_it(self):
        def axes():
            yield from (1, 1, 1, 1)
            self.fail('shape validation requested a fifth item')

        with self.assertRaises(ValueError):
            evaluate_mls_field([[0., 0., 0.]], [[1., 0., 0.]],
                               ((0., 0., 0.), (0., 0., 0.)), axes(), 1.)


if __name__ == '__main__':
    unittest.main()
