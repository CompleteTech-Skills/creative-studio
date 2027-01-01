"""Exact stereo boundary cases for partitioned acoustic convolution."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from acoustic_convolve import convolve


class AcousticPartitionRegressionTests(unittest.TestCase):
    def test_stereo_partition_boundaries_match_full_direct_convolution(self):
        dry = np.array([
            [1.0, -0.5],
            [0.25, 2.0],
            [-1.5, 0.75],
            [2.25, -1.0],
            [0.5, 1.25],
        ])
        # Every path differs. Taps at indices around boundaries for block
        # sizes 3 and 4 are all nonzero, including the boundary itself.
        impulse = np.array([
            [
                [0.5, -0.25, 1.0, 0.75, -0.5, 1.25, -0.75, 0.2, 0.4, -0.1],
                [-0.3, 0.6, 0.2, -1.0, 0.35, 0.8, 0.15, -0.45, 0.7, 0.25],
            ],
            [
                [0.9, 0.1, -0.4, 0.55, 1.1, -0.2, 0.65, 0.3, -0.8, 0.45],
                [-0.7, 0.5, 0.85, -0.15, 0.25, 0.95, -0.35, 0.6, 0.1, -0.5],
            ],
        ])
        dry_before = dry.copy()
        impulse_before = impulse.copy()
        expected = np.stack([
            sum(np.convolve(dry[:, input_channel],
                            impulse[output_channel, input_channel])
                for input_channel in range(2))
            for output_channel in range(2)
        ], axis=1)

        for block_size in (1, 3, 4):
            with self.subTest(block_size=block_size):
                result = convolve(dry, impulse, block_size=block_size)
                repeated = convolve(dry, impulse, block_size=block_size)
                self.assertEqual(result.shape, (len(dry) + impulse.shape[-1] - 1, 2))
                np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(repeated, result)
                np.testing.assert_array_equal(dry, dry_before)
                np.testing.assert_array_equal(impulse, impulse_before)


if __name__ == '__main__':
    unittest.main()
