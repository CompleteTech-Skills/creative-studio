"""Offline physical Camera3D jib-crane transforms."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import camera3d_math
import camera3d_rigs as rigs
import rig_math

FPS = {'numerator': 24, 'denominator': 1}


def times(count):
    return [{'frame': index, 'subframe_ticks': 0} for index in range(count)]


def pedestal(positions, sample_times=None):
    sample_times = times(len(positions)) if sample_times is None else sample_times
    return [dict(time=t, translation=list(p), rotation=[0, 0, 0, 1])
            for t, p in zip(sample_times, positions)]


def scalar(values, sample_times=None):
    sample_times = times(len(values)) if sample_times is None else sample_times
    return [dict(time=t, value=value) for t, value in zip(sample_times, values)]


def crane(pedestal_track, yaw, pitch, pan=None, tilt=None, aim=None, length=2.0):
    n = len(pedestal_track)
    return rigs.jib_crane(
        pedestal_track, FPS, length, scalar(yaw), scalar(pitch),
        scalar([0.0] * n if pan is None else pan),
        scalar([0.0] * n if tilt is None else tilt),
        None if aim is None else pedestal(aim))


class JibCraneTests(unittest.TestCase):
    def test_fixed_radius_and_standard_sample_shape(self):
        bases = [[1, 2, 3], [-2, 1, 4], [0, -1, 2]]
        result = crane(pedestal(bases), [0.1, 0.8, -0.4], [0.2, -0.3, 0.7])
        self.assertEqual(len(result), len(bases))
        for sample, base in zip(result, bases):
            self.assertEqual(set(sample), {'time', 'translation', 'rotation'})
            self.assertAlmostEqual(np.linalg.norm(np.array(sample['translation']) - base), 2.0, places=8)
            self.assertAlmostEqual(np.linalg.norm(sample['rotation']), 1.0, places=8)

    def test_yaw_quarter_turn_positions_and_pitch(self):
        base = pedestal([[3, 2, -1]] * 3)
        result = crane(base, [0, np.pi / 2, 0], [0, 0, np.pi / 2])
        np.testing.assert_allclose(result[0]['translation'], [3, 2, 1], atol=1e-8)
        np.testing.assert_allclose(result[1]['translation'], [5, 2, -1], atol=1e-8)
        np.testing.assert_allclose(result[2]['translation'], [3, 4, -1], atol=1e-8)

    def test_head_aim_is_level_and_roll_free(self):
        result = crane(pedestal([[0, 0, 0]] * 3), [0, 0.2, 0.4], [0, 0, 0],
                       aim=[[0, 0, 0], [1, 0, -1], [2, 0, -1]])
        for sample in result:
            matrix = rig_math.qmatrix(sample['rotation'])
            # The camera's local +X (world right) stays horizontal.
            self.assertAlmostEqual(matrix[1, 0], 0.0, places=7)
            self.assertAlmostEqual(np.linalg.norm(matrix[:, 0]), 1.0, places=7)

    def test_pan_tilt_can_aim_without_changing_arm_radius(self):
        result = crane(pedestal([[0, 0, 0]] * 2), [0, 0], [0, 0],
                       pan=[0, np.pi / 2], tilt=[0, 0], length=3.0)
        for sample in result:
            self.assertAlmostEqual(np.linalg.norm(sample['translation']), 3.0, places=8)
        np.testing.assert_allclose(rig_math.qmatrix(result[0]['rotation'])[:, 2], [0, 0, 1], atol=1e-7)

    def test_yaw_wrap_preserves_quaternion_sign_continuity(self):
        result = crane(pedestal([[0, 0, 0]] * 4), [np.pi - .01, np.pi + .01, -np.pi + .01, -np.pi - .01], [0] * 4)
        dots = [float(np.dot(a['rotation'], b['rotation'])) for a, b in zip(result, result[1:])]
        self.assertTrue(all(dot >= -1e-12 for dot in dots))

    def test_vertical_and_coincident_aim_singularities_stay_defined(self):
        # A singular aim holds the most recent valid head orientation.
        result = crane(pedestal([[0, 0, 0]] * 3), [0] * 3, [0] * 3,
                       aim=[[0, 0, 0], [0, 10, 2], [0, 0, 2]])
        for sample in result:
            self.assertTrue(np.isfinite(sample['rotation']).all())
            self.assertAlmostEqual(np.linalg.norm(sample['rotation']), 1.0, places=8)
        self.assertGreaterEqual(float(np.dot(result[0]['rotation'], result[1]['rotation'])), 0.0)

    def test_invalid_length_and_mismatched_track_counts_or_times_reject(self):
        base = pedestal([[0, 0, 0], [1, 0, 0]])
        for length in (0, -1, float('nan'), float('inf'), True):
            with self.subTest(length=length), self.assertRaises(ValueError):
                rigs.jib_crane(base, FPS, length, scalar([0, 0]), scalar([0, 0]))
        with self.assertRaises(ValueError):
            rigs.jib_crane(base, FPS, 2, scalar([0]), scalar([0, 0]))
        with self.assertRaises(ValueError):
            rigs.jib_crane(base, FPS, 2, scalar([0, 0], times(2)[::-1]), scalar([0, 0]))


if __name__ == '__main__':
    unittest.main()
