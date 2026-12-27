"""Plane fitting on PLY positions, with noise, outliers and degeneracies."""
from pathlib import Path
import sys
import unittest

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

    def test_ply_repeated_samples_and_canonical_sign(self):
        rows = ['0 0 2', '1 0 2', '0 1 2', '1 1 2'] * 5
        data = ('ply\nformat ascii 1.0\nelement vertex 20\nproperty float x\n'
                'property float y\nproperty float z\nend_header\n' + '\n'.join(rows) + '\n').encode()
        model = parse_ply(data)
        result = fit_plane(model.mesh.positions, threshold_m=.001, seed=7, iterations=100)
        np.testing.assert_allclose(result.normal, [0, 0, 1], atol=1e-12)
        self.assertAlmostEqual(result.offset, -2)
        self.assertTrue(result.inlier_mask.all())

    def test_collinear_and_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit_plane([[i, 2*i, 3*i] for i in range(20)], threshold_m=.01, seed=0, iterations=100)
        for points, options in [([[0, 0, 0]] * 2, {}), ([[0, 0, 0]] * 3, {'threshold_m': 0}),
                                ([[0, 0, float('nan')]] * 3, {}),
                                ([[0, 0, 0]] * 3, {'iterations': 0}),
                                ([[0, 0, 0]] * 3, {'normals': [[0, 0, 1]]})]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                fit_plane(points, **options)


if __name__ == '__main__':
    unittest.main()
