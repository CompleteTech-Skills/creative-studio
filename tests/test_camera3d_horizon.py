"""Offline horizon leveling for evaluated Camera3D world transforms."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import camera3d_horizon as horizon
import camera3d_math


def roll(angle, position=(0.0, 0.0, 0.0)):
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.eye(4)
    matrix[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    matrix[:3, 3] = position
    return matrix


def constraint(**changes):
    value = dict(type='horizon', enabled=True, weight=1.0, up=[0, 1, 0], failure='reject')
    value.update(changes)
    return value


class Camera3DHorizonTests(unittest.TestCase):
    def evaluate(self, world, **changes):
        return horizon.evaluate_horizon(world, constraint(**changes))

    def test_levels_projected_horizon_and_preserves_axis_position(self):
        angle = 0.7
        world = roll(angle, (3, -2, 5))
        corrected, residual = self.evaluate(world)
        np.testing.assert_allclose(corrected[:3, 2], world[:3, 2], atol=1e-9)
        np.testing.assert_allclose(corrected[:3, 3], world[:3, 3], atol=1e-9)
        # Camera up is the second world basis column; its projection onto the
        # plane perpendicular to the optical axis must align with declared up.
        view = -corrected[:3, 2]
        up = corrected[:3, 1]
        projected_up = up - np.dot(up, view) * view
        np.testing.assert_allclose(projected_up / np.linalg.norm(projected_up), [0, 1, 0], atol=1e-8)
        self.assertAlmostEqual(residual['angle_rad'], 0.0, places=7)
        self.assertIsNone(residual['reason'])

    def test_weight_interpolates_rotation_and_zero_weight_is_noop(self):
        world = roll(0.8, (1, 2, 3))
        half, half_residual = self.evaluate(world, weight=0.5)
        np.testing.assert_allclose(half[:3, :3], roll(0.4)[:3, :3], atol=1e-8)
        self.assertAlmostEqual(half_residual['angle_rad'], 0.4, places=7)
        zero, zero_residual = self.evaluate(world, weight=0)
        np.testing.assert_allclose(zero, world, atol=1e-10)
        self.assertAlmostEqual(zero_residual['angle_rad'], 0.8, places=7)
        self.assertEqual(zero_residual['reason'], 'zero_weight')

    def test_disabled_constraint_is_noop_with_reason(self):
        world = roll(-0.45)
        corrected, residual = self.evaluate(world, enabled=False)
        np.testing.assert_allclose(corrected, world, atol=1e-10)
        self.assertAlmostEqual(residual['angle_rad'], 0.45, places=7)
        self.assertEqual(residual['reason'], 'disabled')

    def test_inverted_camera_uses_shortest_valid_roll(self):
        world = roll(np.pi - 0.2)
        corrected, residual = self.evaluate(world)
        view = -corrected[:3, 2]
        up = corrected[:3, 1]
        projected_up = up - np.dot(up, view) * view
        np.testing.assert_allclose(projected_up / np.linalg.norm(projected_up), [0, 1, 0], atol=1e-8)
        self.assertAlmostEqual(residual['angle_rad'], 0.0, places=7)

    def test_nearly_vertical_view_obeys_failure_policy(self):
        # A small but nonzero projection is numerically ill-conditioned and
        # should follow the same explicit policy as an exactly parallel view.
        rotation = camera3d_math.look_at((0, 10, 1e-7), (0, 0, 0), up=(0, 1, 0))
        world = camera3d_math.world_transform(
            {'translation': [0, 10, 1e-7], 'rotation': rotation, 'scale': [1, 1, 1]})
        with self.assertRaisesRegex(ValueError, 'parallel|horizon|up'):
            self.evaluate(world, failure='reject')
        corrected, residual = self.evaluate(world, failure='warn')
        np.testing.assert_allclose(corrected, world, atol=1e-10)
        self.assertEqual(residual['reason'], 'parallel_up')

    def test_parent_derived_world_and_sampling_order_are_independent(self):
        parent = roll(0.3, (4, 1, -2))
        local = roll(0.6, (0, 0, 2))
        world = parent @ local
        derived = camera3d_math.world_transform(
            {'translation': [0, 0, 2],
             'rotation': [0, 0, np.sin(0.3), np.cos(0.3)], 'scale': [1, 1, 1]}, parent)
        # The caller supplies evaluated world matrices, including transforms
        # produced by a parent; evaluations have no frame history.
        first, _ = self.evaluate(derived)
        self.evaluate(roll(-0.9))
        again, _ = self.evaluate(derived)
        np.testing.assert_allclose(first, again, atol=1e-10)
        np.testing.assert_allclose(first[:3, 3], derived[:3, 3], atol=1e-9)
        np.testing.assert_allclose(first[:3, :3].T @ first[:3, :3], np.eye(3), atol=1e-9)
        self.assertAlmostEqual(np.linalg.det(first[:3, :3]), 1.0, places=8)


if __name__ == '__main__':
    unittest.main()
