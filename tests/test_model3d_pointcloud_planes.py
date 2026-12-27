"""Plane fitting on PLY positions, with noise, outliers and degeneracies."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_ply import parse_ply
from pointcloud_fit import fit_plane


class PlaneTests(unittest.TestCase):
    def cloud(self):
        rng = np.random.default_rng(23)
        xy = rng.uniform(-2, 2, (300, 2))
        normal = np.array([.3, -.4, 1.])
        normal /= np.linalg.norm(normal)
        points = np.column_stack((xy, .7 - .3 * xy[:, 0] + .4 * xy[:, 1]))
        points += rng.normal(0, .001, (300, 1)) * normal
        outliers = rng.uniform(-2, 2, (20, 3)) + [0, 0, 8]
        return np.vstack((points, outliers)), normal

    def test_noisy_plane_and_translation(self):
        points, normal = self.cloud()
        for translation in (np.zeros(3), np.array([10000., -20000., 30000.])):
            with self.subTest(translation=translation):
                translated = points + translation
                original = translated.copy()
                normals = np.tile(-normal, (len(points), 1))
                original_normals = normals.copy()
                result = fit_plane(translated, normals=normals, threshold_m=.005, seed=42, iterations=200)
                again = fit_plane(translated, normals=normals, threshold_m=.005, seed=42, iterations=200)
                np.testing.assert_array_equal(translated, original)
                np.testing.assert_array_equal(normals, original_normals)
                np.testing.assert_array_equal(result.inlier_mask, again.inlier_mask)
                np.testing.assert_array_equal(result.normal, again.normal)
                self.assertAlmostEqual(np.linalg.norm(result.normal), 1.)
                self.assertGreater(np.dot(result.normal, -normal), np.cos(np.deg2rad(1)))
                self.assertGreaterEqual(result.inlier_mask[:300].sum(), 298)
                self.assertFalse(result.inlier_mask[300:].any())
                distances = np.abs(translated @ result.normal + result.offset)
                np.testing.assert_array_equal(result.inlier_mask, distances <= .005)
                residuals = distances[result.inlier_mask]
                self.assertAlmostEqual(result.residuals['mean'], residuals.mean(), places=9)
                self.assertAlmostEqual(result.residuals['rms'], np.sqrt(np.mean(residuals**2)), places=9)
                self.assertAlmostEqual(result.residuals['max'], residuals.max(), places=9)
                self.assertAlmostEqual(result.residuals['p95'], np.percentile(residuals, 95), places=9)

    def test_distant_first_outlier_preserves_patch(self):
        corners = [[x, y, 1/64] for x in (0, 1) for y in (0, 1)]
        for outlier in ([0, 0, 2**48], [2**56] * 3):
            with self.subTest(outlier=outlier):
                points = np.array([outlier, *corners])
                result = fit_plane(points)
                np.testing.assert_array_equal(result.inlier_mask, [False] + [True] * 4)
                distances = np.abs(points @ result.normal + result.offset)
                np.testing.assert_array_equal(result.inlier_mask, distances <= .01)
                self.assertAlmostEqual(result.offset, -1/64)
                np.testing.assert_allclose(distances[1:], 0, atol=1e-12)
                for name in ('mean', 'rms', 'p95', 'max'):
                    self.assertAlmostEqual(result.residuals[name], 0, places=12)

    def test_large_cross_product_cannot_outvote_patch(self):
        corners = [[x, y, 0.] for x in (0, 2) for y in (0, 2)]
        with patch("pointcloud_fit.np.random.default_rng") as rng:
            rng.return_value.choice.side_effect = [[0, 1, 2], [0, 2, 4]]
            result = fit_plane([*corners, [0, 0, 1e154]], iterations=2)
        np.testing.assert_array_equal(result.inlier_mask, [True] * 4 + [False])

    def test_extreme_patch_scales(self):
        for low, high in ((0, 1e-200), (0, 1e200), (0, 1e308), (-1e308, 1e308)):
            with self.subTest(low=low, high=high), np.errstate(over='raise', invalid='raise'):
                points = [[x, y, 0.] for x in (low, high) for y in (low, high)]
                result = fit_plane(points, iterations=1)
                np.testing.assert_allclose(result.normal, [0, 0, 1], atol=1e-12)
                self.assertTrue(result.inlier_mask.all())
                self.assertEqual(result.offset, 0.)
                self.assertEqual(result.residuals['max'], 0.)

    def test_scaling_cannot_erase_patch_height(self):
        height = np.finfo(float).smallest_subnormal
        points = [[x, y, height] for x in (0, 1e308) for y in (0, 1e308)]
        with self.assertRaisesRegex(ValueError, 'precision'):
            fit_plane(points, iterations=1)

    def test_large_refined_inliers_and_residual_mean(self):
        # The lowest layer drops out. Both rank checks and the sum of
        # the twelve remaining residuals would overflow without scaling.
        points = [[x, y, z] for z in (0, 4e307, 4e307, -4e307)
                  for x in (0, 1e308) for y in (0, 1e308)]
        with patch('pointcloud_fit.np.random.default_rng') as rng, np.errstate(over='raise', invalid='raise'):
            rng.return_value.choice.return_value = [0, 1, 2]
            result = fit_plane(points, threshold_m=4.5e307, iterations=1,
                               normals=[[0, 0, 2]] * len(points))
        np.testing.assert_array_equal(result.inlier_mask, [True] * 12 + [False] * 4)
        self.assertAlmostEqual(result.offset / 1e307, -1.)
        self.assertAlmostEqual(result.residuals['mean'] / 1e307, 7/3)

    def test_large_distance_tie_and_rms(self):
        # Both samples have eight votes. The second pair of layers is closer.
        points = np.array([[x, y, z] for z in (0, 3, 8, 10)
                           for x in (0, 8) for y in (0, 8)]) * 1e154
        with patch("pointcloud_fit.np.random.default_rng") as rng:
            rng.return_value.choice.side_effect = [[0, 1, 2], [8, 9, 10]]
            result = fit_plane(points, iterations=2, threshold_m=3.5e154)
        np.testing.assert_array_equal(result.inlier_mask, [False] * 8 + [True] * 8)
        self.assertAlmostEqual(result.residuals["rms"] / 1e154, 1.)

    def test_distant_sample_cannot_outvote_patch(self):
        d = 2**58
        points = np.array([[d, 0, d], [d, d, d], [0, 0, 5], [1, 2, 5],
                           [2, -1, 5], [3, 1, 5]], dtype=float)
        # Relative to the first point all four corners appear to have x == z.
        distant, local = [0, 1, 2], [2, 3, 4]
        # A wider cutoff keeps the suspect votes in both frames, but their
        # distances still disagree. Also exercise the default seeded draws.
        for draws, cutoff in (((distant, local), .01), ((local, distant), .01),
                              ((distant, local), 4.)):
            with self.subTest(draws=draws, cutoff=cutoff), patch('pointcloud_fit.np.random.default_rng') as rng:
                rng.return_value.choice.side_effect = draws
                result = fit_plane(points, iterations=2, threshold_m=cutoff)
                np.testing.assert_array_equal(result.inlier_mask, [False, False] + [True] * 4)
                np.testing.assert_allclose(result.normal, [0, 0, 1], atol=1e-12)
                self.assertAlmostEqual(result.offset, -5)
        np.testing.assert_array_equal(fit_plane(points).inlier_mask, [False, False] + [True] * 4)

    def test_ply_repeated_samples_and_canonical_sign(self):
        rows = ['0 0 2', '1 0 2', '0 1 2', '1 1 2'] * 5
        data = ('ply\nformat ascii 1.0\nelement vertex 20\nproperty float x\n'
                'property float y\nproperty float z\nend_header\n' + '\n'.join(rows) + '\n').encode()
        model = parse_ply(data)
        result = fit_plane(model.mesh.positions, threshold_m=.001, seed=7, iterations=100)
        np.testing.assert_allclose(result.normal, [0, 0, 1], atol=1e-12)
        self.assertAlmostEqual(result.offset, -2)
        self.assertTrue(result.inlier_mask.all())

    def test_cancelling_normals_use_canonical_sign(self):
        points = np.array([[x, y, 2.] for x in (0, 1) for y in (0, 1)])
        a = np.array([np.sqrt(.99), 0., -.1])
        b = np.array([0., np.sqrt(.96), -.2])
        normals = np.array([a, b, -a, -b])
        for order in ([0, 1, 2, 3], [0, 2, 1, 3]):
            with self.subTest(order=order):
                result = fit_plane(points[order], normals=normals[order], iterations=1)
                np.testing.assert_allclose(result.normal, [0, 0, 1], atol=1e-12)
                self.assertAlmostEqual(result.offset, -2)

    def test_orientation_tolerance_scales_with_normals(self):
        points = [[x, y, 2.] for x in (0, 1) for y in (0, 1)]
        for scale in (1e-100, 1., 1e100):
            for delta, sign in ((np.finfo(float).eps, 1), (1e-10, -1)):
                with self.subTest(scale=scale, delta=delta):
                    normals = np.array([[0., 0., z] for z in (-1, -1, 1, 1 - delta)])
                    result = fit_plane(points, normals=scale * normals, iterations=1)
                    np.testing.assert_allclose(result.normal, [0, 0, sign], atol=1e-12)
                    self.assertAlmostEqual(result.offset, -2 * sign)

    def test_orientation_uses_refined_inliers(self):
        corners = np.array([[x, y] for x in (-.5, .5) for y in (-.5, .5)])
        points = np.vstack([np.column_stack((corners, np.full(4, z)))
                            for z in (0, .009, .009, -.009)])
        normals = np.tile([0., 0., -1.], (16, 1))
        normals[4:12, 2] = 1
        normals[4, 2] = -1
        result = fit_plane(points, normals=normals, threshold_m=.01, seed=0)
        np.testing.assert_array_equal(result.inlier_mask, [True] * 12 + [False] * 4)
        self.assertGreater(np.dot(result.normal, normals[result.inlier_mask].sum(axis=0)), 0)
        self.assertAlmostEqual(result.offset, -.00225)

    def test_unrepresentable_refined_plane(self):
        # At the larger translation the rounded height changes membership
        # at .009 and only distances at .011. At the smaller translation
        # the error is within distance tolerance but crosses the cutoff.
        step = 1/128 + 2**-36
        cases = [(2**45 + 1, 1/128, .009), (2**45 + 1, 1/128, .011),
                 (2**16 + 1, step, 1.25 * step - 2**-39)]
        for base, dz, threshold in cases:
            points = np.array([[x, y, base + z] for z in (0, dz, dz, -dz)
                               for x in (-.5, .5) for y in (-.5, .5)])
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, 'precision'):
                fit_plane(points, threshold_m=threshold)

    def test_refinement_rejects_collinear_inliers(self):
        line = np.repeat([[1., 0., .009], [-1., 0., -.009]], 48, axis=0)
        corners = np.repeat([[x, y, 0.] for x in (-2., 2.) for y in (-1., 1.)], 3, axis=0)
        with self.assertRaisesRegex(ValueError, 'collinear'):
            fit_plane(np.vstack((line, corners)), threshold_m=.01, seed=4)

    def test_conversion_cannot_turn_a_line_into_a_triangle(self):
        # Rounding x and y independently gives edges (0, 2) and (2, 4).
        base = 2**53
        line = [(base + i, base + i + 1, 0) for i in range(3)]
        cases = [np.array(line, dtype=np.uint64), -np.array(line, dtype=np.int64),
                 np.array(line, dtype=object), [(x, y, 0.) for x, y, _ in line]]
        dtypes = [np.int64]
        if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
            dtypes.append(np.longdouble)
        for dtype in dtypes:
            numeric = np.array(line, dtype=dtype)
            wrapped = np.empty(numeric.shape, dtype=object)
            for index, value in np.ndenumerate(numeric):
                wrapped[index] = np.array(value)
            cases.extend([numeric, wrapped])
        for points in cases:
            with self.subTest(points=points), self.assertRaisesRegex(ValueError, 'precision'):
                fit_plane(points, iterations=1)

    def test_exact_large_integer_positions(self):
        for base, dtype in ((-2**63, np.int64), (2**63, np.uint64)):
            with self.subTest(base=base):
                points = np.array([[base, 0, 0], [base + 2048, 0, 0],
                                   [base, 2048, 0]], dtype=dtype)
                result = fit_plane(points, iterations=1)
                np.testing.assert_allclose(result.normal, [0, 0, 1], atol=1e-12)
                self.assertTrue(result.inlier_mask.all())

    def test_lossy_integer_conversion(self):
        points = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        for value in (np.int64(2**63 - 1), np.uint64(2**64 - 1), 2**70 + 1):
            cases = [([[x, y, value] for x, y, _ in points], {}),
                     (points, {'normals': [[0, 0, value]] * 3}),
                     (points, {'threshold_m': value})]
            for positions, options in cases:
                with self.subTest(value=value, options=options):
                    with self.assertRaisesRegex(ValueError, 'precision'):
                        fit_plane(positions, iterations=1, **options)

    def test_wrapped_normal_precision(self):
        points = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        normals = np.zeros((3, 3), dtype=object)
        normals[0, 2] = np.array(2**63 + 1, dtype=np.uint64)
        with self.assertRaisesRegex(ValueError, 'precision'):
            fit_plane(points, normals=normals, iterations=1)
        normals[0, 2] = np.array(-2**63, dtype=np.int64)
        result = fit_plane(points, normals=normals, iterations=1)
        np.testing.assert_allclose(result.normal, [0, 0, -1], atol=1e-12)
        self.assertIsInstance(normals[0, 2], np.ndarray)

    def test_collinear_and_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit_plane([[i, 2*i, 3*i] for i in range(20)], threshold_m=.01, seed=0, iterations=100)
        for points, options in [([[0, 0, 0]] * 2, {}), ([[0, 0, 0]] * 3, {'threshold_m': 0}),
                                ([[0, 0, float('nan')]] * 3, {}),
                                ([[0, 0, 0]] * 3, {'iterations': 0}),
                                ([[0, 0, 0]] * 3, {'normals': [[0, 0, 1]]})]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                fit_plane(points, **options)

    def test_numeric_conversion_rejects_invalid_values(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        normals = np.tile([0., 0., 1.], (3, 1))
        complex_points = points.astype(complex)
        complex_points[0, 2] = 1j
        complex_normals = normals.astype(complex)
        complex_normals[0, 0] = 1j
        huge = 10**400
        cases = [
            (complex_points, {}),
            (complex_points.astype(object), {}),
            ({'points': points}, {}),
            ([[0, 0, huge], [1, 0, 0], [0, 1, 0]], {}),
            (points, {'normals': complex_normals}),
            (points, {'normals': complex_normals.astype(object)}),
            (points, {'normals': {'values': normals}}),
            (points, {'normals': [[0, 0, huge]] * 3}),
            (points, {'threshold_m': huge}),
            (points, {'threshold_m': 'invalid'}),
            (points, {'threshold_m': np.complex128(0.01 + 1j)}),
        ]
        for invalid_points, options in cases:
            with self.subTest(options=options, positions_type=type(invalid_points)), self.assertRaises(ValueError):
                fit_plane(invalid_points, **options)


if __name__ == '__main__':
    unittest.main()
