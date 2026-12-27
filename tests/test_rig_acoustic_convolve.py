"""Array convolution against independent direct linear references."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from acoustic_convolve import convolve


class AcousticConvolveTests(unittest.TestCase):
    def test_fft_workspace_rejected_before_transform(self):
        with patch('numpy.fft.rfft') as rfft:
            with self.assertRaisesRegex(ValueError, 'working storage'):
                convolve([1.0], [1.0], block_size=1500007)
            rfft.assert_not_called()

    def test_prime_block_matches_reference(self):
        self.assert_reference(np.arange(51.0), np.arange(23.0), 17)

    def assert_reference(self, dry, rir, block):
        result = convolve(dry, rir, block_size=block)
        if dry.ndim == 1:
            expected = np.convolve(dry, rir)
        else:
            expected = np.stack([
                sum(np.convolve(dry[:, i], rir[o, i]) for i in range(2))
                for o in range(2)
            ], axis=1)
        self.assertEqual(result.shape, expected.shape)
        self.assertLessEqual(np.max(np.abs(result - expected)), 1e-5)

    def test_mono_random_partial_long_response_and_zero(self):
        rng = np.random.default_rng(42)
        for n, m, b in [(19, 53, 8), (65, 7, 16), (1, 1, 8), (97, 101, 32)]:
            with self.subTest(n=n, m=m, b=b):
                self.assert_reference(rng.normal(size=n), rng.normal(size=m), b)
                self.assert_reference(np.zeros(n), np.zeros(m), b)

    def test_delays_and_asymmetric_stereo_crossfeed(self):
        dry = np.zeros((39, 2)); dry[7, 0] = 1; dry[16, 1] = -2
        rir = np.zeros((2, 2, 50))
        rir[0, 0, 16] = 1; rir[0, 1, 17] = .3
        rir[1, 0, 31] = -.7; rir[1, 1, 32] = .4
        self.assert_reference(dry, rir, 16)

    def test_multisecond_against_direct(self):
        rng = np.random.default_rng(17)
        dry = rng.normal(0, .1, (24000, 2))
        rir = rng.normal(0, .01, (2, 2, 5000))
        self.assert_reference(dry, rir, 256)

    def test_invalid_inputs_and_partition_bounds(self):
        for dry, rir in [(np.array([]), np.ones(1)), (np.ones(1), np.array([])),
                         (np.array([np.nan]), np.ones(1)), (np.ones(1), np.array([np.inf])),
                         (np.ones((2, 2)), np.ones((2, 3, 1))),
                         (np.ones(2, dtype=complex), np.ones(2))]:
            with self.subTest(dry=dry, rir=rir), self.assertRaises(ValueError):
                convolve(dry, rir)
        for block in [0, -1, 1.5, True]:
            with self.subTest(block=block), self.assertRaises(ValueError):
                convolve(np.ones(2), np.ones(2), block_size=block)
        with self.assertRaises(ValueError):
            convolve(np.ones(1), np.ones(33), block_size=8, max_partitions=4)
        with self.assertRaises(ValueError):
            convolve(np.ones(1), np.ones(1), block_size=100000000)
        with self.assertRaises(ValueError):
            convolve(np.ones(1), np.ones(1), max_partitions=4097)
        with self.assertRaises(ValueError):
            convolve(np.array([1e308]), np.array([1e308]), block_size=2)


if __name__ == '__main__':
    unittest.main()
