"""Acceptance checks for offline mono-to-stereo spatial mirror symmetry."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from audio_spatial_3d import HEAD_RADIUS, SPEED_OF_SOUND, render_stereo


class SpatialMirrorRegressionTests(unittest.TestCase):
    def test_stationary_sources_mirror_and_center_symmetrically(self):
        sample_rate = 8000
        sample_count = 4096
        signal = np.ones(sample_count, dtype=float)
        source = np.array([0.5, 0.0, 1.0])
        positive_positions = np.tile(source, (sample_count, 1))
        negative_positions = positive_positions.copy()
        negative_positions[:, 0] *= -1
        centered_positions = np.tile([0.0, 0.0, 1.0], (sample_count, 1))

        positive = render_stereo(signal, sample_rate, positive_positions)
        negative = render_stereo(signal, sample_rate, negative_positions)
        centered = render_stereo(signal, sample_rate, centered_positions)

        # The ear locations are +/- HEAD_RADIUS on X in the documented listener frame.
        positive_near_distance = np.linalg.norm(source - [HEAD_RADIUS, 0.0, 0.0])
        centered_ear_distance = np.linalg.norm(np.array([0.0, 0.0, 1.0]) - np.array([HEAD_RADIUS, 0.0, 0.0]))
        positive_first_arrival = positive_near_distance / SPEED_OF_SOUND
        centered_first_arrival = centered_ear_distance / SPEED_OF_SOUND
        positive_pre_arrival_samples = int(np.ceil(positive_first_arrival * sample_rate))
        centered_pre_arrival_samples = int(np.ceil(centered_first_arrival * sample_rate))

        self.assertGreater(positive_pre_arrival_samples, 0)
        self.assertGreater(centered_pre_arrival_samples, 0)
        self.assertTrue(np.all(positive[:positive_pre_arrival_samples] == 0.0))
        self.assertTrue(np.all(negative[:positive_pre_arrival_samples] == 0.0))
        self.assertTrue(np.all(centered[:centered_pre_arrival_samples] == 0.0))

        np.testing.assert_allclose(positive, negative[:, ::-1], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(centered[:, 0], centered[:, 1], rtol=1e-12, atol=1e-12)

        # Positive X places the right ear nearer; compare received energy after arrival.
        positive_energy = np.sum(positive**2, axis=0)
        self.assertGreater(positive_energy[1], positive_energy[0])
        self.assertGreater(positive_energy[0], 0.0)
        self.assertGreater(positive_energy[1], 0.0)
