"""Tests for the bounded oriented-point MLS field."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pointcloud_reconstruct import evaluate_mls_field, MAX_POINTS


class FieldTests(unittest.TestCase):
    def test_projection_just_above_half_smallest_subnormal(self):
        tiny = np.nextafter(0., 1.)
        h = 2.**-200
        sample = [0., 2.**-875, tiny]
        # In units of tiny, (1/2 + h) / sqrt(1 + 2*h*h) exceeds 1/2.
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                normal = [sign, sign*h, sign*h]
                value = evaluate_mls_field([[0., 0., 0.]], [normal],
                                           [sample] * 2, (1, 1, 1), 1.).item()
                self.assertEqual(value, sign * tiny)

    def test_normal_projection_can_have_subnormal_mean(self):
        smallest_normal = np.finfo(float).tiny
        tiny = np.nextafter(0., 1.)
        origin = [0., 0., 0.]
        points = [[-smallest_normal - tiny, 0., 0.], [0., 2 * smallest_normal, 0.]]
        # Equal weights would give a midpoint. The nonzero projection is nearer.
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                value = evaluate_mls_field(points, [[sign, 0., 0.]] * 2,
                                           [origin] * 2, (1, 1, 1), 1.).item()
                self.assertEqual(value, sign * (smallest_normal / 2 + tiny))

    def test_unequal_weights_round_below_subnormal_midpoint(self):
        tiny = np.nextafter(0., 1.)
        origin = [0., 0., 0.]
        points = [[-tiny, 0., 0.], origin]
        # The nonzero projection has strictly less weight than the zero one.
        for sign in (1., -1.):
            for radius in (1., 1e300):
                with self.subTest(sign=sign, radius=radius):
                    value = evaluate_mls_field(points, [[sign, 0., 0.]] * 2,
                                               [origin] * 2, (1, 1, 1), radius).item()
                    self.assertEqual(value, 0.)

    def test_equal_weights_round_subnormal_midpoint_to_even(self):
        tiny = np.nextafter(0., 1.)
        origin = [0., 0., 0.]
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                value = evaluate_mls_field([[-tiny, 0., 0.], [tiny, 0., 0.]],
                                           [[sign, 0., 0.], [0., 1., 0.]],
                                           [origin] * 2, (1, 1, 1), 1.).item()
                self.assertEqual(value, 0.)

    def test_common_midpoint_at_different_distances_rounds_to_even(self):
        tiny = np.nextafter(0., 1.)
        origin = [0., 0., 0.]
        points = [[-3 * tiny, 0., 0.]] * 2 + [[-3 * tiny, 0., .5]] * 2
        # Each pair averages 1.5 units of tiny in magnitude, regardless of
        # its Gaussian weight. The zero projection can have any normal length.
        for sign in (1., -1.):
            for tangent in ([0., 1., 0.], [0., 1., 1.]):
                with self.subTest(sign=sign, tangent=tangent):
                    normals = [[sign, 0., 0.], tangent, [sign, 0., 0.], [0., 1., 0.]]
                    value = evaluate_mls_field(points, normals, [origin] * 2,
                                               (1, 1, 1), 1.).item()
                    self.assertEqual(value, sign * 2 * tiny)

    def test_grid_span_overflows_before_radius_scaling(self):
        bounds = ((-1e308, 0., 0.), (1e308, 0., 0.))
        with np.errstate(over='raise', invalid='raise'):
            field = evaluate_mls_field([[0., 0., 0.]], [[1., 0., 0.]],
                                       bounds, (3, 1, 1), 1e308)
        np.testing.assert_array_equal(field[:, 0, 0], [-1e308, 0., 1e308])

    def test_point_and_axis_bins_across_overflowing_span(self):
        # The upper endpoint is four bins from the lower corner.
        bounds = ((0., -1e308, 0.), (0., 1e308, 0.))
        with np.errstate(over='raise', invalid='raise'):
            field = evaluate_mls_field([[0., 1e308, 0.]], [[0., 1., 0.]],
                                       bounds, (1, 5, 1), 5e307)
        np.testing.assert_array_equal(field[0, :, 0], [np.nan, np.nan, np.nan, -5e307, 0.])

    def test_overflowing_candidate_distance_is_outside_radius(self):
        # Both bins fit directly, but the second sample is two radii away.
        bounds = ((0., 0., 0.), (0., 0., 1e308))
        with np.errstate(over='raise', invalid='raise'):
            field = evaluate_mls_field([[0., 0., -1e308]], [[0., 0., 1.]],
                                       bounds, (1, 1, 2), 1e308)
        np.testing.assert_array_equal(field[0, 0, :], [1e308, np.nan])

    def test_overflowing_span_still_checks_bin_limit(self):
        lower = [-1e308, 0., 0.]
        upper = [1e308, 0., 0.]
        for point, end in ((lower, upper), (upper, lower)):
            with self.subTest(point=point), self.assertRaisesRegex(ValueError, 'coordinate range'):
                evaluate_mls_field([point], [[1., 0., 0.]], [lower, end], (1, 1, 1), 1e296)

    def test_subnormal_grid_stays_bounded_and_supported(self):
        t = np.nextafter(0., 1.)
        # A single tangent plane through the origin returns the axis coordinate.
        for axis, expected in enumerate(([0, 1, 1, 2, 2, 3], [-3, -2, -2, -1, -1, 0],
                                         [-1, 0, 0, 0, 1])):
            with self.subTest(axis=axis):
                normal = np.eye(3)[axis]
                bounds = [expected[0] * t * normal, expected[-1] * t * normal]
                shape = [1, 1, 1]
                shape[axis] = len(expected)
                values = evaluate_mls_field([[0., 0., 0.]], [normal], bounds, shape, 3*t).ravel()
                self.assertTrue(np.isfinite(values).all())
                self.assertTrue(np.all(values[1:] >= values[:-1]))
                np.testing.assert_array_equal(values, np.array(expected) * t)

    def test_symmetric_grid_includes_both_radius_endpoints(self):
        radius = 1 / 3
        field = evaluate_mls_field([[0., 0., 0.]], [[1., 0., 0.]],
                                   ((-1., 0., 0.), (1., 0., 0.)), (7, 1, 1), radius)
        np.testing.assert_array_equal(field[2:5, 0, 0], [-radius, 0., radius])

    def test_projection_cancellation_preserves_original_difference(self):
        sample = [1e16, 1e16, 0.]
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                value = evaluate_mls_field([[1., 0., 0.]], [[sign, -sign, 0.]],
                                           [sample] * 2, (1, 1, 1), 2e16).item()
                self.assertAlmostEqual(value, -sign / np.sqrt(2), places=14)

    def test_weighted_cancellation_preserves_original_differences(self):
        sample = [1e16, 1e16, 0.]
        points = [[1., 0., 0.], [0., 1., 0.]]
        # Equal distances give equal weights. Only the first x offset loses 1.
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                value = evaluate_mls_field(points, [[sign, 0., 0.], [-sign, 0., 0.]],
                                           [sample] * 2, (1, 1, 1), 2e16).item()
                self.assertEqual(value, -sign / 2)

    def test_weighted_cancellation_preserves_normal_products(self):
        # The large x products cancel, leaving the common y contribution.
        sample = [1e16, 1., 0.]
        value = evaluate_mls_field([[0., 0., 0.]] * 2, [[3., 4., 0.], [-3., 4., 0.]],
                                   [sample] * 2, (1, 1, 1), 2e16).item()
        self.assertEqual(value, .8)

    def test_weighted_cancellation_preserves_normal_lengths(self):
        # For a y component h, the first unit x component is 1/sqrt(1+h*h).
        # The mean is -x*h*h/4 to within float64 precision, even when h*h
        # underflows. The second case spans over 600 decimal places.
        for x, h in ((2.**54, 2.**-27), (2.**1000, 2.**-1000)):
            with self.subTest(x=x):
                sample = [x, 0., 0.]
                value = evaluate_mls_field([[0., 0., 0.]] * 2, [[1., h, 0.], [-1., 0., 0.]],
                                           [sample] * 2, (1, 1, 1), 2*x).item()
                self.assertEqual(value, -x*h*h/4)

    def test_weighted_cancellation_preserves_weight_difference(self):
        # The nearer point's weight is larger by a factor of exp(2e-16 - 1e-32).
        # This shifts the equal-weight mean of -0.5 by almost exactly one.
        sample = [1e16, 0., 0.]
        value = evaluate_mls_field([[1., 0., 0.], [0., 0., 0.]], [[1., 0., 0.], [-1., 0., 0.]],
                                   [sample] * 2, (1, 1, 1), 2e16).item()
        self.assertAlmostEqual(value, .5, places=14)

    def test_weighted_cancellation_rounds_subnormals_once(self):
        tiny = np.nextafter(0., 1.)
        sample = [2 * tiny, 0., 0.]
        # In units of tiny, the mean is 1/sqrt(101) - 1/sqrt(2).
        value = evaluate_mls_field([[0., 0., 0.]] * 2, [[1., 10., 0.], [-1., 1., 0.]],
                                   [sample] * 2, (1, 1, 1), 1.).item()
        self.assertEqual(value, -tiny)

    def test_weighted_cancellation_preserves_small_distance(self):
        sample = [1e200, 1e-200, 0.]
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                value = evaluate_mls_field([[0., 0., 0.]] * 3,
                                           [[1., 0., 0.], [-1., 0., 0.],
                                            [0., sign, 0.]],
                                           [sample] * 2, (1, 1, 1), 2e200).item()
                self.assertAlmostEqual(value / 1e-200, sign / 3, places=14)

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

    def test_normal_component_survives_normalization_underflow(self):
        sample = [1e300, 0., 0.]
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                value = evaluate_mls_field([[0., 0., 0.]] * 2,
                                           [[sign * 1e-100, 1e300, 0.]] * 2,
                                           [sample] * 2, (1, 1, 1), 1e300).item()
                self.assertAlmostEqual(value / 1e-100, sign, places=14)

    def test_surviving_subnormal_normal_component(self):
        sample = [1e308, 0., 0.]
        for x in (2.5e-16, -2.5e-16):
            with self.subTest(x=x):
                value = evaluate_mls_field([[0., 0., 0.]], [[x, 1e308, 0.]],
                                           [sample] * 2, (1, 1, 1), 1e308).item()
                self.assertAlmostEqual(value / x, 1., places=14)

    def test_projection_near_float64_limit(self):
        sample = [1.791483468172981e308, 1.4929028901441509e307, 0.]
        limit = np.finfo(float).max
        for sign in (1., -1.):
            for z in (0., np.nextafter(0., 1.)):
                with self.subTest(sign=sign, z=z), np.errstate(over='raise', invalid='raise'):
                    normal = [12 * sign, sign, z]
                    value = evaluate_mls_field([[0., 0., 0.]], [normal],
                                               [sample] * 2, (1, 1, 1), limit).item()
                    self.assertTrue(np.isfinite(value))
                    self.assertAlmostEqual(value / limit, sign, places=14)

    def test_projection_rounds_subnormal_sum_once(self):
        tiny = np.nextafter(0., 1.)
        sample = [tiny] * 3
        value = evaluate_mls_field([[0., 0., 0.]], [[1., 1., 1.]],
                                   [sample] * 2, (1, 1, 1), 1.).item()
        self.assertEqual(value, 2 * tiny)

    def test_normal_underflow_with_cancelling_large_products(self):
        sample = [5e299, 5e299, 1e299]
        value = evaluate_mls_field([[0., 0., 0.]], [[1e300, -1e300, 1e-100]],
                                   [sample] * 2, (1, 1, 1), 1e300).item()
        self.assertAlmostEqual(value / 1e-101, 1 / np.sqrt(2), places=14)

    def test_weighted_mean_preserves_extreme_equal_distances(self):
        for distance, radius, count in ((np.finfo(float).max, np.finfo(float).max, 9),
                                         (np.nextafter(0., 1.), 1e300, 2)):
            for sign in (1., -1.):
                with self.subTest(distance=distance, sign=sign):
                    sample = [distance, 0., 0.]
                    value = evaluate_mls_field([[0., 0., 0.]] * count,
                                               [[sign, 0., 0.]] * count,
                                               [sample] * 2, (1, 1, 1), radius).item()
                    self.assertEqual(value, sign * distance)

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

    def test_lossy_float64_inputs(self):
        origin = [0, 0, 0]
        normal = [[1, 0, 0]]
        x = 2**53
        for row in ([x + 1, 0., 0], np.array([x + 1, 0, 0], dtype=np.int64),
                    np.array([x + 1, 0, 0], dtype=np.uint64)):
            matrix = [row] if isinstance(row, list) else row[None, :]
            bounds = [row, row] if isinstance(row, list) else np.stack([row, row])
            for points, limits in ((matrix, [[x, 0, 0]] * 2), ([[x, 0, 0]], bounds)):
                with self.subTest(points=points, bounds=limits), self.assertRaises(ValueError):
                    evaluate_mls_field(points, normal, limits, (1, 1, 1), .5)
        for kwargs in (dict(radius=x + 3), dict(normals=[[1, x + 1, 0]])):
            args = dict(points=[origin], normals=normal, bounds=[origin] * 2,
                        shape=(1, 1, 1), radius=1)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                evaluate_mls_field(**(args | kwargs))
        value = evaluate_mls_field([[x + 2, 0, 0]], normal, [[x, 0, 0]] * 2,
                                   (1, 1, 1), 2)
        self.assertEqual(value.item(), -2)

    @unittest.skipUnless(np.finfo(np.longdouble).nmant > 52, 'no extended precision')
    def test_extended_precision_coordinates(self):
        x = np.nextafter(np.longdouble(1), np.longdouble(2))
        for points in ([[x, 0, 0]], np.array([[x, 0, 0]], dtype=np.longdouble)):
            with self.subTest(points=points), self.assertRaises(ValueError):
                evaluate_mls_field(points, [[1, 0, 0]], [[1, 0, 0]] * 2, (1, 1, 1), 1.)

    def test_outside_radius_rounds_to_boundary(self):
        for point, sample, radius in (([0, 0, 0], [100000000, 1, 0], 100000000),
                                      ([-2.**-54, 0, 0], [1, 0, 0], 1)):
            with self.subTest(point=point):
                field = evaluate_mls_field([point], [[1, 0, 0]], [sample] * 2,
                                           (1, 1, 1), radius)
                self.assertTrue(np.isnan(field.item()))

    def test_shape_rejects_long_iterator_without_exhausting_it(self):
        def axes():
            yield from (1, 1, 1, 1)
            self.fail('shape validation requested a fifth item')

        with self.assertRaises(ValueError):
            evaluate_mls_field([[0., 0., 0.]], [[1., 0., 0.]],
                               ((0., 0., 0.), (0., 0., 0.)), axes(), 1.)


if __name__ == '__main__':
    unittest.main()
