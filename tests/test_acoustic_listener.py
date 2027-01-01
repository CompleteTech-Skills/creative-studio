"""Offline tests for camera-relative moving-source previews."""
from fractions import Fraction
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from acoustic_listener import render_preview


def camera_pose(*, position=(0.0, 0.0, 0.0), yaw=0.0):
    """Return a rigid Y-up camera world matrix."""
    c, s = np.cos(yaw), np.sin(yaw)
    matrix = np.eye(4)
    matrix[:3, :3] = ((c, 0, s), (0, 1, 0), (-s, 0, c))
    matrix[:3, 3] = position
    return matrix


class AcousticListenerTests(unittest.TestCase):
    def test_distance_ratio_falls_with_shared_inverse_square_gain(self):
        # One pose per sample keeps each measured ratio tied to its exact
        # source distance. The reference is an amplitude level.
        samples = np.ones(3)
        result = render_preview(
            [(0, 0, 1), (0, 0, 2), (0, 0, 4)],
            [camera_pose()] * 3,
            [Fraction(0), Fraction(1, 8), Fraction(1, 4)],
            8, samples, 0.25,
        )
        levels = result['direct_to_reverberant_db']
        expected = 20 * np.log10(np.array([1.0, 0.25, 0.0625]) / 0.25)
        np.testing.assert_allclose(levels, expected, atol=1e-10)
        self.assertTrue(np.all(np.diff(levels) < 0))

    def test_camera_rotation_reverses_listener_stereo_direction(self):
        # +X in world space is right of the first camera and left after a
        # half-turn. Short synthetic impulses avoid any source material.
        rate = 8000
        count = 512
        impulse = np.zeros(count * 2)
        impulse[0] = impulse[count] = 1.0
        source = [(2, 0, 1)] * 4
        result = render_preview(
            source,
            [camera_pose(), camera_pose(),
             camera_pose(yaw=np.pi), camera_pose(yaw=np.pi)],
            [0, Fraction(count - 1, rate), Fraction(count, rate),
             Fraction(2 * count - 1, rate)], rate, impulse, 0.1,
            shot_ids=[0, 0, 1, 1],
        )
        stereo = result['stereo']
        self.assertEqual(stereo.shape, (count * 2, 2))
        first = np.sum(stereo[:count, 1] ** 2) / np.sum(stereo[:count, 0] ** 2)
        second = np.sum(stereo[count:, 1] ** 2) / np.sum(stereo[count:, 0] ** 2)
        self.assertGreater(first, 1.0)
        self.assertLess(second, 1.0)

    def test_fractional_frame_boundaries_and_coincident_positions(self):
        rate = 12
        times = [Fraction(0), Fraction(1, 3), Fraction(2, 3), Fraction(1)]
        source = [(0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 0, 3)]
        samples = np.zeros(rate + 1)
        samples[0] = samples[4] = samples[8] = samples[12] = 1
        result = render_preview(
            source, [camera_pose()] * 4, times, rate, samples, 0.5,
        )
        self.assertEqual(result['positions'].shape, (len(samples), 3))
        self.assertTrue(np.isfinite(result['positions']).all())
        self.assertEqual(result['positions'][0].tolist(), [0.0, 0.0, 0.0])
        self.assertAlmostEqual(result['positions'][4, 2], 1.0)
        self.assertAlmostEqual(result['positions'][8, 2], 2.0)
        self.assertAlmostEqual(result['positions'][12, 2], 3.0)
        self.assertAlmostEqual(result['direct_to_reverberant_db'][0],
                               20 * np.log10(1 / 0.5))
        self.assertTrue(np.isfinite(result['stereo']).all())

    def test_cut_keeps_each_shot_separate(self):
        # The large position jump is a cut, not a fast trajectory. The two
        # stereo renders must not share interpolation or arrival state.
        rate = 8000
        count = 256
        samples = np.zeros(count * 2)
        samples[0] = samples[count] = 1.0
        result = render_preview(
            [(2, 0, 1), (2, 0, 1), (-2, 0, 1), (-2, 0, 1)],
            [camera_pose()] * 4,
            [0, Fraction(count - 1, rate), Fraction(count, rate),
             Fraction(2 * count - 1, rate)],
            rate, samples, 0.1, shot_ids=[0, 0, 1, 1],
        )
        self.assertEqual(result['stereo'].shape, (2 * count, 2))
        first = result['stereo'][:count]
        second = result['stereo'][count:]
        self.assertGreater(np.sum(first[:, 1] ** 2), np.sum(first[:, 0] ** 2))
        self.assertGreater(np.sum(second[:, 0] ** 2), np.sum(second[:, 1] ** 2))


if __name__ == '__main__':
    unittest.main()
