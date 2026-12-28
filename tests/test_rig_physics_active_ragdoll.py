import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_active_ragdoll import PDConfig, track_joint


class ActiveRagdollTests(unittest.TestCase):
    def test_tiny_rotation_error_can_saturate_torque(self):
        cfg = PDConfig(1e6, 0, 5e-10, 1e-6, 1, 1)
        result = track_joint([[5e-16, 0, 0, 1]], [0, 0, 0, 1], [0, 0, 0], cfg)
        np.testing.assert_array_equal(result['torques'][0], [5e-10, 0, 0])
        self.assertTrue(result['saturated'][0])
        np.testing.assert_allclose(result['angular_velocities'][1], [5e-4, 0, 0], atol=0)

    def test_tiny_angular_velocity_advances_rotation(self):
        cfg = PDConfig(0, 0, 0, 1, 1, 1)
        result = track_joint([[0, 0, 0, 1]], [0, 0, 0, 1], [0, -2e-200, 0], cfg)
        np.testing.assert_allclose(result['rotations'][1], [0, -1e-200, 0, 1], atol=0)

    def test_subnormal_cap_limits_two_axis_torque(self):
        cap = math.ulp(0.0)
        cfg = PDConfig(0, 1, cap, 1e-6, 1, 1)
        for speed in (1., cap):
            with self.subTest(speed=speed):
                result = track_joint([[0, 0, 0, 1]], [0, 0, 0, 1], [speed, speed, 0], cfg)
                self.assertTrue(result['saturated'][0])
                self.assertLessEqual(math.hypot(*(result['torques'][0] / cap)), 1.)

    def test_subnormal_cap_limits_three_axis_torque(self):
        cap = 5e-324
        cfg = PDConfig(0, 1, cap, 1, .01, 1)
        result = track_joint([[0, 0, 0, 1]], [0, 0, 0, 1], [1, 1, 1], cfg)
        self.assertTrue(result['saturated'][0])
        self.assertLessEqual(math.hypot(*result['torques'][0]), cap)

    def test_subnormal_cap_limits_large_requested_torque(self):
        cap = 3e-312
        cfg = PDConfig(0, 1e6, cap, 1, .01, 1)
        result = track_joint([[0, 0, 0, 1]], [0, 0, 0, 1], [1e6, 0, 0], cfg)
        self.assertTrue(result['saturated'][0])
        self.assertLessEqual(abs(result['torques'][0, 0]), cap)
        self.assertEqual(result['torques'][0, 0], -cap)
        np.testing.assert_array_equal(result['torques'][0, 1:], [0, 0])

    def test_float16_config_keeps_stationary_joint_at_rest(self):
        cfg = PDConfig(np.float16(1), np.float16(1), np.float16(1),
                       np.float16(2**-17), np.float16(1), np.float16(1))
        for name in ('kp', 'kd', 'max_torque', 'inertia', 'dt', 'alpha'):
            self.assertIs(type(getattr(cfg, name)), float)
        result = track_joint([[0, 0, 0, 1]], [0, 0, 0, 1], [0, 0, 0], cfg)
        np.testing.assert_array_equal(result['rotations'], [[0, 0, 0, 1]] * 2)
        np.testing.assert_array_equal(result['angular_velocities'], [[0, 0, 0]] * 2)

    def test_tiny_torque_obeys_zero_and_nonzero_caps(self):
        for cap in (0., 1e-200):
            with self.subTest(cap=cap):
                cfg = PDConfig(1, 0, cap, 1, .01, 1e-200)
                result = track_joint([[1, 0, 0, 0]], [0, 0, 0, 1], [0, 0, 0], cfg)
                self.assertTrue(result['saturated'][0])
                self.assertEqual(result['torques'][0, 0], cap)
                np.testing.assert_array_equal(result['torques'][0, 1:], [0, 0])

    def test_impulse_recovery_and_determinism(self):
        targets = np.tile([0., 0., 0., 1.], (600, 1))
        cfg = PDConfig(kp=25, kd=10, max_torque=20, inertia=1, dt=.01, alpha=1)
        a = track_joint(targets, [0, 0, 0, 1], [2, 0, 0], cfg)
        b = track_joint(targets, [0, 0, 0, 1], [2, 0, 0], cfg)
        self.assertGreater(np.max(np.abs(a['rotations'][:, 0])), .01)
        self.assertLess(abs(a['rotations'][-1, 0]), 1e-5)
        self.assertLess(np.linalg.norm(a['angular_velocities'][-1]), 1e-4)
        np.testing.assert_allclose(np.linalg.norm(a['rotations'], axis=1), 1, atol=1e-12)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    def test_signs_and_half_turn(self):
        cfg = PDConfig(8, 2, 5, 1, .01, 1)
        target = np.tile([1., 0., 0., 0.], (20, 1))
        a = track_joint(target, [0, 0, 0, 1], [0, 0, 0], cfg)
        b = track_joint(-target, [0, 0, 0, -1], [0, 0, 0], cfg)
        np.testing.assert_allclose(a['torques'], b['torques'], atol=1e-12)
        np.testing.assert_allclose(a['rotations'], -b['rotations'], atol=1e-12)

    def test_zero_influence_and_clamp(self):
        targets = [[0, 0, 1, 0]] * 10
        zero = track_joint(targets, [0, 0, 0, 1], [0, 0, 0], PDConfig(10, 2, 1, 1, .01, 0))
        np.testing.assert_array_equal(zero['torques'], np.zeros((10, 3)))
        np.testing.assert_array_equal(zero['rotations'], np.tile([0, 0, 0, 1], (11, 1)))
        result = track_joint(targets, [0, 0, 0, 1], [0, 0, 0], PDConfig(10, 2, 1, 1, .01, 1))
        self.assertTrue(result['saturated'][0])
        self.assertTrue(np.all(np.linalg.norm(result['torques'], axis=1) <= 1 + 1e-12))

    def test_sampled_targets_and_blend(self):
        targets = [[0, 0, 0, 1], [0, 0, 1, 0]]
        full = track_joint(targets, [0, 0, 0, 1], [0, 0, 0], PDConfig(2, 0, 100, 1, .01, 1))
        half = track_joint(targets, [0, 0, 0, 1], [0, 0, 0], PDConfig(2, 0, 100, 1, .01, .5))
        np.testing.assert_allclose(full['torques'][0], 0)
        np.testing.assert_allclose(half['torques'][1], full['torques'][1] * .5)
        self.assertGreater(full['rotations'][-1, 2], 0)
        self.assertFalse(full['saturated'].any())

    def test_invalid_inputs(self):
        defaults = dict(kp=1, kd=1, max_torque=1, inertia=1, dt=.01, alpha=1)
        for key, value in [('kp', -1), ('kd', -1), ('max_torque', -1), ('inertia', 0), ('dt', 0), ('alpha', 1.1), ('kp', float('nan')), ('dt', float('inf'))]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                PDConfig(**(defaults | {key: value}))
        cfg = PDConfig(**defaults)
        for targets, q, w in [([], [0,0,0,1], [0,0,0]), ([[0,0,0,0]], [0,0,0,1], [0,0,0]), ([[0,0,0,1]], [0,0,0,0], [0,0,0]), ([[0,0,0,1]], [0,0,0,1], [float('nan'),0,0])]:
            with self.subTest(targets=targets, q=q, w=w), self.assertRaises(ValueError):
                track_joint(targets, q, w, cfg)


if __name__ == '__main__':
    unittest.main()
