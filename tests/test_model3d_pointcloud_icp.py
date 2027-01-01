"""Offline point-to-point and point-to-plane registration tests."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import pointcloud_icp

HAS_NUMPY = importlib.util.find_spec('numpy') is not None
if HAS_NUMPY:
    import numpy as np


@unittest.skipUnless(HAS_NUMPY, 'NumPy is optional')
class PointCloudICPTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(192)
        self.source = rng.normal(size=(240, 3)) * [0.7, 0.4, 0.2] + [0.2, -0.1, 0.3]
        angle = 0.09
        self.rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                                  [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        self.translation = np.array([0.035, -0.025, 0.02])
        self.target = self.source @ self.rotation.T + self.translation

    def assert_registration(self, result, tolerance):
        transform = result.transform
        np.testing.assert_allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(transform[:3, :3]), 1, places=12)
        error = self.source @ transform[:3, :3].T + transform[:3, 3] - self.target
        self.assertLess(np.sqrt(np.mean(np.sum(error * error, axis=1))), tolerance)
        self.assertTrue(result.converged)
        self.assertGreater(len(result.rmse_history), 0)
        self.assertLess(result.rmse_history[-1], tolerance)

    def test_clean_and_outliers_with_start(self):
        self.assert_registration(pointcloud_icp.register(self.source, self.target), 1e-4)
        rng = np.random.default_rng(9)
        contaminated = self.source.copy()
        contaminated[:24] = rng.uniform(3, 5, (24, 3))
        self.assertEqual(contaminated.shape, self.source.shape)
        self.assertEqual(np.count_nonzero(np.any(contaminated != self.source, axis=1)), 24)
        initial = np.eye(4)
        initial[:3, 3] = [0.01, -0.01, 0.005]
        result = pointcloud_icp.register(contaminated, self.target, initial_transform=initial, trim_quantile=0.9)
        self.assert_registration(result, 2e-3)
        self.assertAlmostEqual(result.inlier_ratio, 216 / 240)
        repeat = pointcloud_icp.register(contaminated, self.target, initial_transform=initial, trim_quantile=0.9)
        np.testing.assert_array_equal(result.transform, repeat.transform)
        self.assertEqual(result.rmse_history, repeat.rmse_history)

    def test_offset_line_is_degenerate(self):
        line = np.array([[x, 999999.9999999998, 0.] for x in (-2**-16, 0., 2**-16)])
        with self.assertRaisesRegex(ValueError, "degenerate correspondences"):
            pointcloud_icp.register(line, line, max_iterations=1)

    def test_initial_pose_cannot_give_a_line_rank_two(self):
        line = np.array([[x, 0., 0.] for x in (0., 2**-17, 2**-16)])
        initial = np.eye(4)
        initial[:2, :2] = [[0.8, -0.6], [0.6, 0.8]]
        initial[:2, 3] = 900000.
        target = line @ initial[:3, :3].T + initial[:3, 3]
        with self.assertRaisesRegex(ValueError, "degenerate correspondences"):
            pointcloud_icp.register(line, target, initial_transform=initial, max_iterations=1)

    def test_degenerate_and_invalid_inputs(self):
        line = np.column_stack((np.arange(8), np.zeros((8, 2))))
        for source, target in [(line, line), (np.ones((4, 3)), np.ones((4, 3))),
                               (self.source[:2], self.target), (self.source * np.nan, self.target)]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                pointcloud_icp.register(source, target)
        for kwargs in ({'trim_quantile': 0}, {'max_iterations': 0},
                       {'initial_transform': np.diag([-1, 1, 1, 1])}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                pointcloud_icp.register(self.source, self.target, **kwargs)

    def test_iteration_limit_and_tie_break(self):
        result = pointcloud_icp.register(self.source, self.target, max_iterations=1, tolerance=0)
        self.assertFalse(result.converged)
        indices, distances = pointcloud_icp._nearest(np.array([[0., 0, 0]]),
                                                      np.array([[1., 0, 0], [-1., 0, 0]]))
        np.testing.assert_array_equal(indices, [0])
        np.testing.assert_array_equal(distances, [1])

    @staticmethod
    def curved_surface(seed=731, count=320):
        """Asymmetric curved graph and its analytic, consistently oriented normals."""
        rng = np.random.default_rng(seed)
        xy = rng.uniform([-0.9, -0.6], [0.8, 0.7], size=(count, 2))
        x, y = xy.T
        z = 5 * (0.21 * x * x + 0.13 * x * y + 0.08 * y * y + 0.04 * x)
        dz_dx = 5 * (0.42 * x + 0.13 * y + 0.04)
        dz_dy = 5 * (0.13 * x + 0.16 * y)
        normals = np.column_stack((-dz_dx, -dz_dy, np.ones(count)))
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        return np.column_stack((x, y, z)), normals

    @staticmethod
    def apply_pose(points, rotation, translation):
        return points @ rotation.T + translation

    def assert_proper_pose(self, transform):
        rotation = transform[:3, :3]
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0, places=10)

    def test_point_to_plane_curved_surface_recovers_clean_motion(self):
        source, source_normals = self.curved_surface()
        angle = np.deg2rad(8.0)
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                             [np.sin(angle), np.cos(angle), 0.0],
                             [0.0, 0.0, 1.0]])
        translation = np.array([0.018, -0.014, 0.012])
        target = self.apply_pose(source, rotation, translation)
        target_normals = source_normals @ rotation.T

        result = pointcloud_icp.register(source, target, point_to_plane=True,
                                         target_normals=target_normals)
        error = self.apply_pose(source, result.transform[:3, :3],
                                result.transform[:3, 3]) - target
        actual_rmse = np.sqrt(np.mean(np.sum(error * error, axis=1)))
        self.assertLess(actual_rmse, 1e-4)
        self.assertTrue(result.converged)
        self.assert_proper_pose(result.transform)

        repeated = pointcloud_icp.register(source, target, point_to_plane=True,
                                           target_normals=target_normals)
        np.testing.assert_array_equal(result.transform, repeated.transform)
        self.assertEqual(result.rmse_history, repeated.rmse_history)

    def test_point_to_plane_noisy_surface_with_ten_percent_clutter(self):
        clean_source, source_normals = self.curved_surface(seed=931, count=300)
        angle = np.deg2rad(6.0)
        rotation = np.array([[np.cos(angle), 0.0, np.sin(angle)],
                             [0.0, 1.0, 0.0],
                             [-np.sin(angle), 0.0, np.cos(angle)]])
        translation = np.array([0.012, -0.009, 0.015])
        rng = np.random.default_rng(77)
        target = self.apply_pose(clean_source, rotation, translation)
        target += rng.normal(0.0, 0.0002, target.shape)
        target_normals = source_normals @ rotation.T
        contaminated = clean_source.copy()
        contaminated[:30] = rng.uniform([-1.5, -1.5, 1.0], [1.5, 1.5, 2.0], (30, 3))

        result = pointcloud_icp.register(contaminated, target, point_to_plane=True,
                                         target_normals=target_normals,
                                         trim_quantile=0.9)
        recovered = self.apply_pose(clean_source[30:], result.transform[:3, :3],
                                    result.transform[:3, 3])
        actual_rmse = np.sqrt(np.mean(np.sum((recovered - target[30:]) ** 2, axis=1)))
        self.assertLess(actual_rmse, 2e-3)
        self.assertTrue(result.converged)
        self.assertEqual(result.inlier_ratio, 0.9)
        self.assert_proper_pose(result.transform)

        repeated = pointcloud_icp.register(contaminated, target, point_to_plane=True,
                                           target_normals=target_normals,
                                           trim_quantile=0.9)
        np.testing.assert_array_equal(result.transform, repeated.transform)
        self.assertEqual(result.rmse_history, repeated.rmse_history)

    def test_point_to_plane_rejects_invalid_normals_and_respects_iteration_limit(self):
        source, normals = self.curved_surface(seed=413, count=80)
        target = source + [0.01, -0.005, 0.008]
        for bad_normals in (np.zeros_like(normals), normals[:-1],
                            np.full_like(normals, np.nan),
                            np.column_stack((normals[:, :2], np.full(len(normals), np.inf)))):
            with self.subTest(shape=bad_normals.shape), self.assertRaises(ValueError):
                pointcloud_icp.register(source, target, point_to_plane=True,
                                        target_normals=bad_normals)
        limited = pointcloud_icp.register(source, target, point_to_plane=True,
                                          target_normals=normals, max_iterations=1)
        self.assertFalse(limited.converged)
        self.assertEqual(len(limited.rmse_history), 1)
        self.assert_proper_pose(limited.transform)

    def test_point_to_plane_single_plane_is_underconstrained(self):
        xy = np.array([(x, y) for x in (-0.7, -0.2, 0.3, 0.8)
                       for y in (-0.6, -0.1, 0.4, 0.9)])
        plane = np.column_stack((xy, np.zeros(len(xy))))
        normals = np.tile([0.0, 0.0, 1.0], (len(plane), 1))
        with self.assertRaisesRegex(ValueError, "underconstrained"):
            pointcloud_icp.register(plane, plane + [0.03, -0.02, 0.0],
                                    point_to_plane=True, target_normals=normals)

    def test_complex_controls_are_rejected(self):
        triangle = np.eye(3)
        for name, real in (('trim_quantile', 1.), ('tolerance', 0.01)):
            for imaginary in (0., 2., float('inf')):
                scalar = np.complex128(complex(real, imaginary))
                for value in (scalar, np.array(scalar, dtype=object)):
                    with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                        pointcloud_icp.register(triangle, triangle, **{name: value})

    def test_complex_clouds_and_initial_transforms_are_rejected(self):
        triangle = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        for imaginary in (0., float('inf')):
            for object_array in (False, True):
                cloud = triangle.astype(complex)
                cloud[0, 0] = complex(0, imaginary)
                initial = np.eye(4, dtype=complex)
                initial[0, 3] = complex(0, imaginary)
                if object_array:
                    cloud = triangle.astype(object)
                    initial = np.eye(4).astype(object)
                    cloud[0, 0] = np.complex128(complex(0, imaginary))
                    initial[0, 3] = np.complex128(complex(0, imaginary))
                for source, target, kwargs in ((cloud, triangle, {}),
                                               (triangle, cloud, {}),
                                               (triangle, triangle, {'initial_transform': initial})):
                    with self.subTest(imaginary=imaginary, object_array=object_array,
                                      complex_input=('transform' if kwargs else
                                                     'source' if source is cloud else 'target')):
                        with self.assertRaises(ValueError):
                            pointcloud_icp.register(source, target, **kwargs)

    def test_near_homogeneous_start_does_not_distort_transform(self):
        source = np.array([[x, y, 0.] for x in (-10000., 10000.)
                           for y in (-10000., 10000.)])
        target = source + [0, 0, 1000000.]
        initial = np.eye(4)
        initial[3, 0] = 5e-11
        result = pointcloud_icp.register(source, target, initial_transform=initial,
                                         max_iterations=1)
        error = source @ result.transform[:3, :3].T + result.transform[:3, 3] - target
        actual_rmse = np.sqrt(np.mean(np.sum(error * error, axis=1)))
        self.assertAlmostEqual(actual_rmse, result.rmse_history[0], places=9)
        np.testing.assert_array_equal(result.transform[3], [0, 0, 0, 1])
        self.assertEqual(initial[3, 0], 5e-11)


if __name__ == '__main__':
    unittest.main()
