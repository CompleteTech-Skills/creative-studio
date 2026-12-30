"""End-to-end acceptance for native point-cloud voxel and ICP stages."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pointcloud_fit import fit_plane
from pointcloud_icp import register
from pointcloud_normals import voxel_downsample
from rig_models import Mesh


def scan_points():
    """An asymmetric cylinder with a broad top flange and an off-axis lug."""
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    heights = np.linspace(0, .24, 12)
    wall = np.array([[.055 * np.cos(a), .055 * np.sin(a), z]
                     for z in heights for a in angles])
    flange_angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    radii = np.linspace(.056, .105, 5)
    flange = np.array([[r * np.cos(a), r * np.sin(a), .24]
                       for r in radii for a in flange_angles])
    # A short raised lug at a non-cardinal angle breaks the flange symmetry.
    lug_angles = np.linspace(.31, .72, 12)
    lug = np.array([[.082 * np.cos(a), .082 * np.sin(a), z]
                    for z in np.linspace(.24, .27, 5) for a in lug_angles])
    return np.vstack((wall, flange, lug))


class PointCloudAcceptanceTests(unittest.TestCase):
    def test_seeded_scan_registration_and_plane(self):
        clean_native = scan_points()
        # The points and the voxel size are explicitly in meters.
        scan = Mesh('seeded-cylinder-flange', clean_native,
                    np.empty((0, 3), dtype=np.int64), name='seeded-cylinder-flange')
        clean = voxel_downsample(scan, .004).positions

        angle = np.deg2rad(2.2)
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1.]])
        translation = np.array([.006, -.004, .003])
        target = clean @ rotation.T + translation

        rng = np.random.default_rng(731)
        contaminated = clean.copy()
        outlier_count = int(round(.05 * len(contaminated)))
        outlier_indices = rng.choice(len(contaminated), outlier_count, replace=False)
        contaminated[outlier_indices] = rng.uniform([-.2, -.2, -.1], [.2, .2, .4],
                                                    (outlier_count, 3))
        start = np.eye(4)
        start_angle = np.deg2rad(1.8)
        start[:3, :3] = [[np.cos(start_angle), -np.sin(start_angle), 0],
                         [np.sin(start_angle), np.cos(start_angle), 0], [0, 0, 1.]]
        start[:3, 3] = [.005, -.003, .002]
        result = register(contaminated, target, initial_transform=start, trim_quantile=.95)
        recovered = result.transform
        self.assertTrue(result.converged)
        np.testing.assert_allclose(recovered[:3, :3].T @ recovered[:3, :3], np.eye(3), atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(recovered[:3, :3]), 1., places=10)
        aligned = clean @ recovered[:3, :3].T + recovered[:3, 3]
        expected = clean @ rotation.T + translation
        rms = np.sqrt(np.mean(np.sum((aligned - expected) ** 2, axis=1)))
        start_aligned = clean @ start[:3, :3].T + start[:3, 3]
        start_rms = np.sqrt(np.mean(np.sum((start_aligned - expected) ** 2, axis=1)))
        self.assertLess(start_rms, .002)  # Prove the initial pose would pass the old bound.
        self.assertGreater(start_rms, .0005)  # Prove it fails the repaired bound.
        self.assertLess(rms, start_rms * .25)
        self.assertLess(rms, .0005)
        recovered_angle = np.arctan2(recovered[1, 0], recovered[0, 0])
        self.assertAlmostEqual(recovered_angle, angle, delta=np.deg2rad(.1))
        np.testing.assert_allclose(recovered[:3, 3], translation, atol=.0009, rtol=0)
        self.assertAlmostEqual(result.inlier_ratio,
                               int(.95 * len(contaminated)) / len(contaminated))

        # Fit the analytic flange plane from its clean, pre-transform samples.
        flange_points = clean_native[(clean_native[:, 2] == .24)]
        plane = fit_plane(flange_points, threshold_m=1e-8, seed=731, iterations=100)
        repeat_plane = fit_plane(flange_points, threshold_m=1e-8, seed=731, iterations=100)
        np.testing.assert_allclose(plane.normal, [0, 0, 1], atol=1e-10)
        self.assertAlmostEqual(plane.offset, -.24, places=10)
        np.testing.assert_array_equal(plane.normal, repeat_plane.normal)
        self.assertEqual(plane.offset, repeat_plane.offset)

        repeated = register(contaminated, target, initial_transform=start, trim_quantile=.95)
        np.testing.assert_array_equal(recovered, repeated.transform)
        self.assertEqual(result.rmse_history, repeated.rmse_history)

        poor_start = np.eye(4)
        poor_start[:3, 3] = [.15, -.12, .08]
        poor = register(contaminated, target, initial_transform=poor_start,
                        trim_quantile=.95, max_iterations=4)
        poor_aligned = clean @ poor.transform[:3, :3].T + poor.transform[:3, 3]
        poor_rms = np.sqrt(np.mean(np.sum((poor_aligned - expected) ** 2, axis=1)))
        self.assertGreater(poor_rms, .002)


if __name__ == '__main__':
    unittest.main()
