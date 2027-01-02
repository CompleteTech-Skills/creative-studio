"""Seeded cylinder fitting with partial scans, outliers and input failures."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pointcloud_fit import fit_cylinder


def cylinder_cloud():
    """A translated, tilted partial cylinder with source-order clutter."""
    rng = np.random.default_rng(1907)
    axis = np.array([.31, -.47, .826])
    axis /= np.linalg.norm(axis)
    helper = np.array([0., 0., 1.])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    origin = np.array([12.5, -8.25, 3.75])
    radius = .42
    angles = rng.uniform(-1.85, 2.35, 380)
    heights = rng.uniform(-1.4, 1.2, len(angles))
    radial = np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v
    surface = origin + heights[:, None] * axis + radius * radial
    normals = radial.copy()
    # A small amount of meter-space surface noise stays inside the fit cutoff.
    surface += rng.normal(0, .00025, surface.shape)
    outlier_count = 20  # exactly five percent of the complete cloud
    outliers = rng.uniform(-2, 2, (outlier_count, 3)) + origin + [0, 0, 5]
    outlier_normals = rng.normal(size=(outlier_count, 3))
    outlier_normals /= np.linalg.norm(outlier_normals, axis=1)[:, None]
    return (np.vstack((surface, outliers)), np.vstack((normals, outlier_normals)),
            axis, origin, radius, heights)


class CylinderTests(unittest.TestCase):
    def test_partial_tilted_cylinder_with_outliers_and_repeat_seed(self):
        points, normals, expected_axis, origin, radius, heights = cylinder_cloud()
        original_points, original_normals = points.copy(), normals.copy()
        result = fit_cylinder(points, normals=normals, threshold_m=.003,
                              seed=37, iterations=700)
        repeated = fit_cylinder(points, normals=normals, threshold_m=.003,
                                seed=37, iterations=700)

        np.testing.assert_array_equal(points, original_points)
        np.testing.assert_array_equal(normals, original_normals)
        np.testing.assert_array_equal(result.inlier_mask, repeated.inlier_mask)
        np.testing.assert_array_equal(result.axis_dir, repeated.axis_dir)
        np.testing.assert_array_equal(result.axis_origin, repeated.axis_origin)
        self.assertEqual(result.radius_m, repeated.radius_m)
        self.assertAlmostEqual(np.linalg.norm(result.axis_dir), 1., places=12)
        self.assertGreater(abs(np.dot(result.axis_dir, expected_axis)), np.cos(np.deg2rad(1)))
        self.assertLess(abs(result.radius_m / radius - 1), .01)
        self.assertGreaterEqual(int(result.inlier_mask[:len(heights)].sum()), len(heights) - 2)
        self.assertFalse(result.inlier_mask[len(heights):].any())
        self.assertEqual(result.inlier_mask.shape, (len(points),))

        # The reported interval is measured from the returned axis origin.
        # Its endpoints must agree with the known partial scan extents.
        measured = np.sort(np.asarray(result.height_interval_m, dtype=float))
        expected = np.sort(np.array([heights.min(), heights.max()])
                           + np.dot(origin - result.axis_origin, expected_axis))
        np.testing.assert_allclose(measured, expected, atol=.01)
        radial = points[result.inlier_mask] - result.axis_origin
        radial -= (radial @ result.axis_dir)[:, None] * result.axis_dir
        np.testing.assert_allclose(np.median(np.linalg.norm(radial, axis=1)), result.radius_m,
                                   atol=.002)

    def test_normals_orient_bores_inward_and_bosses_outward(self):
        points, normals, expected_axis, _, _, _ = cylinder_cloud()
        fits = []
        for sign in (1., -1.):
            with self.subTest(normal_sign=sign):
                result = fit_cylinder(points, normals=sign * normals, threshold_m=.003,
                                      seed=37, iterations=700)
                self.assertGreater(abs(np.dot(result.axis_dir, expected_axis)), .999)
                self.assertAlmostEqual(result.radius_m, .42, delta=.0042)
                self.assertGreaterEqual(int(result.inlier_mask[:380].sum()), 378)
                fits.append(result)
        self.assertAlmostEqual(fits[0].radius_m, fits[1].radius_m, delta=1e-8)
        np.testing.assert_allclose(np.abs(fits[0].axis_dir), np.abs(fits[1].axis_dir), atol=1e-8)

    def test_plane_and_nearly_parallel_normals_are_rejected(self):
        rng = np.random.default_rng(4)
        plane = np.column_stack((rng.uniform(-1, 1, (120, 2)), np.zeros(120)))
        plane_normals = np.tile([0., 0., 1.], (len(plane), 1))
        with self.assertRaisesRegex(ValueError, 'cylinder|support|fit'):
            fit_cylinder(plane, normals=plane_normals, threshold_m=.01,
                         seed=2, iterations=100)

        points, _, _, _, _, _ = cylinder_cloud()
        almost_parallel = np.tile([1., 0., 0.], (len(points), 1))
        with self.assertRaisesRegex(ValueError, 'normal|condition|degenerate|cylinder'):
            fit_cylinder(points, normals=almost_parallel, threshold_m=.003,
                         seed=2, iterations=100)

    def test_invalid_nonfinite_and_insufficient_support_inputs(self):
        points, normals, *_ = cylinder_cloud()
        invalid_points = points.copy()
        invalid_points[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite|positions'):
            fit_cylinder(invalid_points, normals=normals)
        invalid_normals = normals.copy()
        invalid_normals[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, 'finite|normals'):
            fit_cylinder(points, normals=invalid_normals)
        with self.assertRaisesRegex(ValueError, 'support|inlier|cylinder|fit'):
            fit_cylinder(points[:2], normals=normals[:2], iterations=10)


if __name__ == '__main__':
    unittest.main()
