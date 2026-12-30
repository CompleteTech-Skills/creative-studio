"""Particle contact behavior for optional spring-chain colliders."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_spring_chain import solve_chain


class SpringColliderTests(unittest.TestCase):
    options = dict(fps=30, substeps=4, stiffness=0., drag=0., damping=0.,
                   max_angle_rad=.8, gravity=(0., 0., 0.))

    def solve(self, roots, rest, obstacles, **options):
        return solve_chain(roots, rest, **(self.options | options), obstacles=obstacles)

    def assert_chain_geometry(self, samples, rest, max_angle):
        self.assertTrue(np.isfinite(samples).all())
        lengths = np.linalg.norm(np.diff(samples, axis=1), axis=2)
        np.testing.assert_allclose(lengths, np.broadcast_to(
            np.linalg.norm(rest, axis=1), lengths.shape), rtol=1e-10, atol=1e-10)
        directions = rest / np.linalg.norm(rest, axis=1)[:, None]
        segments = np.diff(samples, axis=1)
        units = segments / np.linalg.norm(segments, axis=2)[:, :, None]
        cosines = np.einsum('fsc,sc->fs', units, directions)
        self.assertGreaterEqual(float(cosines.min()), math.cos(max_angle) - 1e-10)

    @staticmethod
    def point_segment_distance(point, start, end):
        axis = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
        denominator = float(np.dot(axis, axis))
        if denominator == 0.:
            return float(np.linalg.norm(point - start))
        amount = np.clip(np.dot(point - start, axis) / denominator, 0., 1.)
        return float(np.linalg.norm(point - (start + amount * axis)))

    def assert_separated(self, samples, obstacles, *, first_frame=0, tolerance=1e-9):
        # The API is particle scoped: each chain point is checked against each
        # obstacle; segment interiors are deliberately not treated as bodies.
        for frame in samples[first_frame:]:
            for point in frame[1:]:
                for obstacle in obstacles:
                    if obstacle['type'] == 'sphere':
                        distance = np.linalg.norm(point - obstacle['center'])
                    else:
                        distance = self.point_segment_distance(
                            point, obstacle['start'], obstacle['end'])
                    self.assertGreaterEqual(float(distance) + tolerance,
                                            obstacle['radius'])

    def assert_repeatable(self, roots, rest, obstacles, **options):
        first = self.solve(roots, rest, obstacles, **options)
        second = self.solve(roots, rest, obstacles, **options)
        np.testing.assert_array_equal(first, second)
        return first

    def test_glancing_sphere_contact_respects_chain_constraints(self):
        rest = np.array([[0., -1., 0.]])
        obstacles = [dict(type='sphere', center=[.24, -.9, 0.], radius=.3)]
        samples = self.assert_repeatable([[0., 0., 0.], [0., 0., 0.]], rest, obstacles)
        self.assert_chain_geometry(samples, rest, self.options['max_angle_rad'])
        self.assert_separated(samples, obstacles)
        self.assertNotEqual(samples[-1, 1, 0], 0.)

    def test_capsule_contacts_include_both_finite_ends(self):
        rest = np.array([[0., -1., 0.]])
        contacts = (
            dict(type='capsule', start=[.1, -.9, 0.], end=[.1, -.4, 0.], radius=.2),
            dict(type='capsule', start=[-.1, -.4, 0.], end=[-.1, -.9, 0.], radius=.2),
        )
        for obstacle in contacts:
            with self.subTest(endpoint=obstacle['start']):
                obstacles = [obstacle]
                samples = self.assert_repeatable(
                    [[0., 0., 0.], [0., 0., 0.]], rest, obstacles)
                self.assert_chain_geometry(samples, rest, self.options['max_angle_rad'])
                self.assert_separated(samples, obstacles)

    def test_zero_length_capsule_uses_deterministic_sphere_fallback(self):
        rest = np.array([[0., -1., 0.]])
        obstacles = [dict(type='capsule', start=[0., -1., 0.], end=[0., -1., 0.], radius=.2)]
        samples = self.assert_repeatable([[0., 0., 0.], [0., 0., 0.]], rest, obstacles)
        self.assert_chain_geometry(samples, rest, self.options['max_angle_rad'])
        self.assert_separated(samples, obstacles)

    def test_overlapping_spheres_are_resolved_together(self):
        rest = np.array([[0., -1., 0.]])
        obstacles = [
            dict(type='sphere', center=[.04, -.9, 0.], radius=.18),
            dict(type='sphere', center=[.27, -.95, 0.], radius=.24),
        ]
        samples = self.assert_repeatable([[0., 0., 0.], [0., 0., 0.]], rest, obstacles)
        self.assert_chain_geometry(samples, rest, self.options['max_angle_rad'])
        self.assert_separated(samples, obstacles)

    def test_stationary_obstacle_is_checked_after_root_moves(self):
        rest = np.array([[0., -1., 0.], [0., -1., 0.]])
        roots = [[0., 0., 0.], [.1, 0., 0.], [.2, 0., 0.]]
        obstacles = [dict(type='sphere', center=[.2, -1., 0.], radius=.25)]
        samples = self.assert_repeatable(roots, rest, obstacles)
        np.testing.assert_array_equal(samples[:, 0], roots)
        self.assert_chain_geometry(samples, rest, self.options['max_angle_rad'])
        self.assert_separated(samples, obstacles)

    def test_infeasible_zero_angle_contact_raises_instead_of_returning_overlap(self):
        rest = np.array([[0., -1., 0.]])
        obstacles = [dict(type='sphere', center=[0., -1., 0.], radius=.1)]
        with self.assertRaisesRegex(ValueError, 'infeasible|converg|constraint'):
            self.solve([[0., 0., 0.], [0., 0., 0.]], rest, obstacles,
                       max_angle_rad=0.)

    def test_initial_pose_inside_sphere_is_projected(self):
        rest = np.array([[0., -1., 0.]])
        obstacles = [dict(type='sphere', center=[.24, -.9, 0.], radius=.3)]
        samples = self.assert_repeatable([[0., 0., 0.], [0., 0., 0.]], rest, obstacles)
        self.assert_chain_geometry(samples, rest, self.options['max_angle_rad'])
        self.assert_separated(samples, obstacles)


if __name__ == '__main__':
    unittest.main()
