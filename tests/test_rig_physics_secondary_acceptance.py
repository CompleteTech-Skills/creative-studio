"""Offline interaction of capped joint recovery and an attached spring chain."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_active_ragdoll import PDConfig, track_joint
from physics_spring_chain import solve_chain


def simulate(targets, initial_velocity, config, offset, segments):
    joint = track_joint(targets, [0., 0., 0., 1.], initial_velocity, config)
    # q * offset * conjugate(q), with XYZW quaternions. Each state includes
    # the initial sample, so both solvers receive the same N+1 timestamps.
    q = joint['rotations']
    twice_cross = 2 * np.cross(q[:, :3], offset)
    roots = offset + q[:, 3, None] * twice_cross + np.cross(q[:, :3], twice_cross)
    chain = solve_chain(roots, segments, fps=1 / config.dt, substeps=4,
                        stiffness=40., drag=1., damping=5.,
                        max_angle_rad=.65, gravity=(0., 0., 0.))
    return joint, roots, chain


class SecondaryAcceptanceTests(unittest.TestCase):
    def test_periodic_joint_impulse_and_attached_chain_recover_deterministically(self):
        fps = 60
        # Two one-second cycles, followed by six seconds at the identity target.
        times = np.arange(2 * fps) / fps
        angles = .25 * np.sin(2 * math.pi * times)
        targets = np.column_stack((np.zeros((len(times), 2)),
                                   np.sin(angles / 2), np.cos(angles / 2)))
        targets = np.vstack((targets, np.tile([0., 0., 0., 1.], (6 * fps, 1))))
        config = PDConfig(kp=25, kd=10, max_torque=20, inertia=1, dt=1 / fps, alpha=1)
        # An ideal 1000 N pulse, perpendicular to a 0.2 m lever for 0.02 s:
        # delta angular momentum = (r x F) * duration; delta omega = L / I.
        force = np.array([0., 1000., 0.])
        lever = np.array([.2, 0., 0.])
        duration = .02
        impulse_velocity = np.cross(lever, force) * duration / config.inertia
        np.testing.assert_allclose(impulse_velocity, [0., 0., 4.], rtol=0, atol=1e-15)
        offset = np.array([.5, 0., 0.])
        segments = np.array([[0., -.3, 0.], [0., -.2, 0.]])

        disturbed = simulate(targets, impulse_velocity, config, offset, segments)
        control = simulate(targets, np.zeros(3), config, offset, segments)
        repeated = simulate(targets, impulse_velocity, config, offset, segments)
        control_repeated = simulate(targets, np.zeros(3), config, offset, segments)
        for run, repeat in ((disturbed, repeated), (control, control_repeated)):
            joint, roots, chain = run
            for key in joint:
                np.testing.assert_array_equal(joint[key], repeat[0][key])
                self.assertTrue(np.isfinite(joint[key]).all(), key)
            np.testing.assert_array_equal(roots, repeat[1])
            np.testing.assert_array_equal(chain, repeat[2])
            self.assertTrue(np.isfinite(roots).all())
            self.assertTrue(np.isfinite(chain).all())
            np.testing.assert_allclose(np.linalg.norm(joint['rotations'], axis=1), 1., rtol=0, atol=1e-12)
            # This scenario rotates about Z, so an independent planar rotation
            # gives the expected attachment path at every sampled state.
            angle = 2 * np.arctan2(joint['rotations'][:, 2], joint['rotations'][:, 3])
            expected_roots = np.column_stack((offset[0] * np.cos(angle),
                                              offset[0] * np.sin(angle),
                                              np.zeros(len(angle))))
            np.testing.assert_allclose(roots, expected_roots, rtol=0, atol=1e-12)
            self.assertTrue(np.all(np.linalg.norm(joint['torques'], axis=1) <= config.max_torque + 1e-12))
            np.testing.assert_array_equal(chain[:, 0], roots)
            np.testing.assert_allclose(np.linalg.norm(np.diff(chain, axis=1), axis=2),
                                       np.broadcast_to(np.linalg.norm(segments, axis=1),
                                                       (len(roots), len(segments))), rtol=0, atol=1e-10)
            self.assertLess(np.linalg.norm(chain[-1, -1] - (offset + segments.sum(axis=0))), .001)
        self.assertTrue(disturbed[0]['saturated'].any())
        np.testing.assert_allclose(np.linalg.norm(disturbed[0]['torques'][disturbed[0]['saturated']], axis=1),
                                   config.max_torque, rtol=0, atol=1e-12)
        tip_difference = np.linalg.norm(disturbed[2][:, -1] - control[2][:, -1], axis=1)
        self.assertGreater(tip_difference.max(), .01)
        self.assertLess(tip_difference[-1], .001)
        self.assertLess(np.linalg.norm(disturbed[0]['angular_velocities'][-1]), .001)
        self.assertLess(np.linalg.norm(disturbed[0]['rotations'][-1, :3]), .001)


if __name__ == '__main__':
    unittest.main()
