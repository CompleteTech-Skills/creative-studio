"""Independent analytical acceptance checks for one active-ragdoll PD step."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_active_ragdoll import PDConfig, track_joint


class ActiveRagdollStepAcceptanceTests(unittest.TestCase):
    def test_quarter_turn_step_matches_analytical_parent_frame_update(self):
        target = np.array([0., 0., math.sqrt(.5), math.sqrt(.5)])
        config = PDConfig(kp=4, kd=0, max_torque=10, inertia=2, dt=.1, alpha=1)
        result = track_joint([target], [0, 0, 0, 1], [0, 0, 0], config)

        expected_torque = np.array([0., 0., 2 * math.pi])
        expected_velocity = expected_torque * (.1 / 2)
        expected_rotation = np.array([0., 0., math.sin(expected_velocity[2] * .1 / 2),
                                      math.cos(expected_velocity[2] * .1 / 2)])
        self.assertEqual(result['rotations'].shape, (2, 4))
        self.assertEqual(result['angular_velocities'].shape, (2, 3))
        self.assertEqual(result['torques'].shape, (1, 3))
        self.assertEqual(result['saturated'].shape, (1,))
        np.testing.assert_array_equal(result['rotations'][0], [0, 0, 0, 1])
        np.testing.assert_array_equal(result['angular_velocities'][0], [0, 0, 0])
        np.testing.assert_allclose(result['torques'][0], expected_torque, rtol=0, atol=1e-12)
        np.testing.assert_allclose(result['angular_velocities'][1], expected_velocity, rtol=0, atol=1e-12)
        np.testing.assert_allclose(result['rotations'][1], expected_rotation, rtol=0, atol=1e-12)
        self.assertFalse(result['saturated'][0])

    def test_multiaxis_damping_is_capped_euclideanly(self):
        config = PDConfig(kp=0, kd=2, max_torque=5, inertia=2, dt=.2, alpha=1)
        initial_velocity = np.array([3., 4., 0.])
        result = track_joint([[0, 0, 0, 1]], [0, 0, 0, 1], initial_velocity, config)
        expected_torque = np.array([-3., -4., 0.])
        expected_velocity = initial_velocity + expected_torque * (.2 / 2)
        np.testing.assert_allclose(result['torques'][0], expected_torque, rtol=0, atol=1e-12)
        self.assertTrue(result['saturated'][0])
        self.assertAlmostEqual(np.linalg.norm(result['torques'][0]), 5., places=12)
        np.testing.assert_allclose(result['angular_velocities'][1], expected_velocity, rtol=0, atol=1e-12)

    def test_target_sign_reversal_preserves_physical_step(self):
        config = PDConfig(kp=3, kd=1, max_torque=10, inertia=1, dt=.05, alpha=1)
        target = np.array([0., math.sqrt(.5), 0., math.sqrt(.5)])
        args = ([0, 0, 0, 1], [0, 0, 0])
        positive = track_joint([target], *args, config)
        negative = track_joint([-target], *args, config)
        np.testing.assert_allclose(positive['torques'], negative['torques'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(positive['angular_velocities'], negative['angular_velocities'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(positive['rotations'][-1], negative['rotations'][-1], rtol=0, atol=1e-12)
        self.assertAlmostEqual(abs(float(np.dot(positive['rotations'][-1], negative['rotations'][-1]))), 1., places=12)


if __name__ == '__main__':
    unittest.main()
