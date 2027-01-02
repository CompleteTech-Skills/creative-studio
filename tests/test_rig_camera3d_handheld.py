"""Offline seeded handheld IMU rotational motion for Camera3D samples."""
import math
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import camera3d_rigs as rigs
import rig_math

FPS = {'numerator': 24, 'denominator': 1}
FPS_48 = {'numerator': 48, 'denominator': 1}


def make_samples(count, position=(1.0, 2.0, -3.0), rotation=(0.0, 0.0, 0.0, 1.0)):
    return [
        {
            'time': {'frame': i, 'subframe_ticks': 0},
            'translation': list(position),
            'rotation': list(rotation),
        }
        for i in range(count)
    ]


def angle_between(q_a, q_b):
    dot = abs(float(np.clip(np.dot(q_a, q_b), -1.0, 1.0)))
    return 2.0 * math.acos(dot)


class HandheldImuTests(unittest.TestCase):
    def test_exact_replay_same_seed(self):
        base = make_samples(25)
        first = rigs.handheld_imu(base, FPS, seed=42)
        second = rigs.handheld_imu(base, FPS, seed=42)
        self.assertEqual(first, second)

    def test_different_seeds_produce_different_rotations(self):
        base = make_samples(25)
        first = rigs.handheld_imu(base, FPS, seed=1)
        second = rigs.handheld_imu(base, FPS, seed=2)
        self.assertEqual([s['translation'] for s in first], [s['translation'] for s in second])
        self.assertEqual([s['time'] for s in first], [s['time'] for s in second])
        diffs = [angle_between(a['rotation'], b['rotation']) for a, b in zip(first, second)]
        self.assertGreater(max(diffs), 1e-4)

    def test_zero_amplitude_preserves_base_samples(self):
        turned = rig_math.axis_angle([0.0, 1.0, 0.0], 0.7).tolist()
        base = make_samples(12, position=(3.5, -1.2, 4.0), rotation=turned)
        result = rigs.handheld_imu(
            base, FPS, seed=7,
            breathing_amplitude_rad=0.0,
            tremor_amplitude_rad=0.0,
        )
        self.assertEqual(len(result), len(base))
        for src, dst in zip(base, result):
            self.assertEqual(set(dst), {'time', 'translation', 'rotation'})
            self.assertEqual(dst['time'], src['time'])
            self.assertEqual(dst['translation'], src['translation'])
            np.testing.assert_allclose(dst['rotation'], src['rotation'], atol=1e-12)

    def test_turned_base_camera_composes_in_local_space(self):
        base_rot = rig_math.axis_angle([0.0, 1.0, 0.0], math.pi / 2.0).tolist()
        base_identity = make_samples(24, position=(0.0, 1.5, 5.0), rotation=(0.0, 0.0, 0.0, 1.0))
        base_turned = make_samples(24, position=(2.0, 1.5, -4.0), rotation=base_rot)

        out_identity = rigs.handheld_imu(
            base_identity, FPS, seed=19,
            breathing_amplitude_rad=0.08, tremor_amplitude_rad=0.02,
        )
        out_turned = rigs.handheld_imu(
            base_turned, FPS, seed=19,
            breathing_amplitude_rad=0.08, tremor_amplitude_rad=0.02,
        )

        r_base = rig_math.qmatrix(base_rot)
        for src, ident, turned in zip(base_turned, out_identity, out_turned):
            self.assertEqual(turned['translation'], src['translation'])
            local_ident = rig_math.qmatrix(ident['rotation'])
            local_turned = r_base.T @ rig_math.qmatrix(turned['rotation'])
            np.testing.assert_allclose(local_turned, local_ident, atol=1e-9)
            r_out = rig_math.qmatrix(turned['rotation'])
            np.testing.assert_allclose(r_out.T @ r_out, np.eye(3), atol=1e-9)
            self.assertAlmostEqual(float(np.linalg.det(r_out)), 1.0, places=9)

    def test_consistent_motion_at_shared_sample_times_for_compatible_rates(self):
        base_24 = make_samples(25)
        base_48 = make_samples(49)
        out_24 = rigs.handheld_imu(
            base_24, FPS, seed=123,
            breathing_amplitude_rad=0.02, breathing_hz=0.3,
            tremor_amplitude_rad=0.01, tremor_hz=4.0,
        )
        out_48 = rigs.handheld_imu(
            base_48, FPS_48, seed=123,
            breathing_amplitude_rad=0.02, breathing_hz=0.3,
            tremor_amplitude_rad=0.01, tremor_hz=4.0,
        )
        for idx in range(25):
            np.testing.assert_allclose(
                out_24[idx]['rotation'],
                out_48[idx * 2]['rotation'],
                atol=1e-12,
            )

    def test_isolation_from_global_random_state(self):
        base = make_samples(16)
        random.seed(999)
        np.random.seed(888)
        py_state_before = random.getstate()
        np_state_before = np.random.get_state()

        first = rigs.handheld_imu(base, FPS, seed=55)
        self.assertEqual(random.getstate(), py_state_before)
        self.assertEqual(np_state_before[0], np.random.get_state()[0])
        np.testing.assert_array_equal(np_state_before[1], np.random.get_state()[1])
        self.assertEqual(np_state_before[2:], np.random.get_state()[2:])

        random.seed(123456)
        np.random.seed(654321)
        second = rigs.handheld_imu(base, FPS, seed=55)
        self.assertEqual(first, second)

    def test_bounded_offsets_and_continuous_unit_quaternions(self):
        breath_amp = 0.05
        tremor_amp = 0.02
        base_rot = rig_math.axis_angle([0.0, 0.0, 1.0], 0.4).tolist()
        base = make_samples(120, rotation=base_rot)
        result = rigs.handheld_imu(
            base, FPS, seed=31,
            breathing_amplitude_rad=breath_amp, breathing_hz=0.35,
            tremor_amplitude_rad=tremor_amp, tremor_hz=5.0,
        )
        max_bound = math.sqrt(3.0) * (breath_amp + tremor_amp) + 1e-6
        for sample in result:
            self.assertAlmostEqual(float(np.linalg.norm(sample['rotation'])), 1.0, places=9)
            self.assertLessEqual(angle_between(base_rot, sample['rotation']), max_bound)
        dots = [float(np.dot(a['rotation'], b['rotation'])) for a, b in zip(result, result[1:])]
        self.assertTrue(all(dot >= -1e-12 for dot in dots))

    def test_breathing_and_tremor_components_are_separate(self):
        base = make_samples(48)
        breath_only = rigs.handheld_imu(
            base, FPS, seed=9,
            breathing_amplitude_rad=0.05, breathing_hz=0.25,
            tremor_amplitude_rad=0.0, tremor_hz=4.0,
        )
        tremor_only = rigs.handheld_imu(
            base, FPS, seed=9,
            breathing_amplitude_rad=0.0, breathing_hz=0.25,
            tremor_amplitude_rad=0.05, tremor_hz=4.0,
        )
        max_step_breath = max(
            angle_between(a['rotation'], b['rotation'])
            for a, b in zip(breath_only, breath_only[1:])
        )
        max_step_tremor = max(
            angle_between(a['rotation'], b['rotation'])
            for a, b in zip(tremor_only, tremor_only[1:])
        )
        self.assertGreater(max_step_breath, 0.0)
        self.assertGreater(max_step_tremor, max_step_breath * 4.0)

    def test_rejects_invalid_settings(self):
        base = make_samples(4)
        for bad_seed in (True, False, 1.5, 'seed', None):
            with self.subTest(seed=bad_seed), self.assertRaises(ValueError):
                rigs.handheld_imu(base, FPS, seed=bad_seed)
        for bad_amp in (-0.01, float('nan'), float('inf'), True, math.pi):
            with self.subTest(breathing_amp=bad_amp), self.assertRaises(ValueError):
                rigs.handheld_imu(base, FPS, breathing_amplitude_rad=bad_amp)
            with self.subTest(tremor_amp=bad_amp), self.assertRaises(ValueError):
                rigs.handheld_imu(base, FPS, tremor_amplitude_rad=bad_amp)
        for bad_hz in (0.0, -1.0, float('nan'), float('inf'), True, 12.0, 20.0):
            with self.subTest(tremor_hz=bad_hz), self.assertRaises(ValueError):
                rigs.handheld_imu(base, FPS, breathing_hz=0.25, tremor_hz=bad_hz)
        for bad_hz in (0.0, -0.5, float('nan'), float('inf'), True, 4.0, 12.0):
            with self.subTest(breathing_hz=bad_hz), self.assertRaises(ValueError):
                rigs.handheld_imu(base, FPS, breathing_hz=bad_hz, tremor_hz=4.0)
        with self.assertRaises(ValueError):
            rigs.handheld_imu([], FPS)
        with self.assertRaises(ValueError):
            rigs.handheld_imu(make_samples(rigs.MAX_SAMPLES + 1), FPS)
        with self.assertRaises(ValueError):
            rigs.handheld_imu([{'time': {'frame': 0, 'subframe_ticks': 0}, 'translation': [0, 0, 0]}], FPS)
        with self.assertRaises(ValueError):
            rigs.handheld_imu(make_samples(2, rotation=(0.0, 0.0, 0.0, 2.0)), FPS)
        with self.assertRaises(ValueError):
            rigs.handheld_imu(make_samples(2, rotation=(0.0, 0.0, 0.0, 0.0)), FPS)
        non_monotonic = make_samples(2)
        non_monotonic[1]['time'] = {'frame': 0, 'subframe_ticks': 0}
        with self.assertRaises(ValueError):
            rigs.handheld_imu(non_monotonic, FPS)


if __name__ == '__main__':
    unittest.main()
