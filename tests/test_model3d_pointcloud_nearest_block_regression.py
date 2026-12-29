"""Regression coverage for point-cloud correspondence block boundaries."""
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
class PointCloudNearestBlockRegressionTests(unittest.TestCase):
    def test_nearest_is_correct_and_deterministic_across_both_block_boundaries(self):
        # The source array crosses its own 256-point chunk boundary. Target
        # entries 255 and 256 are equally near source 0; index 255 must win.
        source = np.zeros((257, 3), dtype=np.float64)
        source[1:] = np.column_stack((np.arange(1, 257), np.zeros((256, 2))))
        source[0] = [0.0, 0.0, 0.0]
        target = np.column_stack((np.arange(512, dtype=np.float64) + 1000,
                                  np.zeros(512), np.zeros(512)))
        target[255] = [-1.0, 0.0, 0.0]
        target[256] = [1.0, 0.0, 0.0]
        # A source in the later source block has its unique closest target in
        # the later target block, exercising cross-block minimum replacement.
        source[256] = [300.0, 0.0, 0.0]
        target[400] = [300.5, 0.0, 0.0]

        expected_indices = np.empty(len(source), dtype=np.int64)
        expected_squared = np.empty(len(source), dtype=np.float64)
        for i, point in enumerate(source):
            squared = np.sum((target - point) ** 2, axis=1)
            expected_indices[i] = int(np.argmin(squared))
            expected_squared[i] = squared[expected_indices[i]]

        indices, distances = pointcloud_icp._nearest(source, target)
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_array_equal(distances, expected_squared)
        self.assertEqual(indices[0], 255)
        self.assertEqual(distances[0], 1.0)
        self.assertEqual(indices[256], 400)
        self.assertEqual(distances[256], 0.25)

        repeated_indices, repeated_distances = pointcloud_icp._nearest(source, target)
        np.testing.assert_array_equal(repeated_indices, indices)
        np.testing.assert_array_equal(repeated_distances, distances)


if __name__ == '__main__':
    unittest.main()
