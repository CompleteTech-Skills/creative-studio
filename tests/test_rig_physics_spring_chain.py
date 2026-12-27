"""Numerical behavior and input bounds of the anchored chain solver."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_spring_chain import _vectors, solve_chain


class SpringChainTests(unittest.TestCase):
    def setUp(self):
        self.rest = np.array([[0., -1., 0.], [0., -1., 0.]])
        self.options = dict(fps=30, substeps=6, stiffness=40., damping=5.,
                            drag=1., max_angle_rad=.65, gravity=(0., 0., 0.))

    def solve(self, roots, **options):
        return solve_chain(roots, self.rest, **(self.options | options))

    def assert_geometry(self, samples):
        segments = np.diff(samples, axis=1)
        np.testing.assert_allclose(np.linalg.norm(segments, axis=2), 1., atol=1e-10)
        cosines = -segments[:, :, 1]
        self.assertGreaterEqual(cosines.min(), math.cos(.65) - 1e-10)

    def test_stationary_rest(self):
        roots = np.zeros((30, 3))
        samples = self.solve(roots)
        expected = np.array([[0., 0., 0.], [0., -1., 0.], [0., -2., 0.]])
        np.testing.assert_allclose(samples, np.broadcast_to(expected, samples.shape), atol=1e-12)

    def test_unlocked_chain_preserves_rest_until_root_moves(self):
        root = (-7., -24., 0.)
        rest = [(7., 24., 0.)] + [(0., 1., 0.)] * 39
        options = dict(fps=1, substeps=1, stiffness=1., drag=0., damping=0.,
                       gravity=(0., 0., 0.), max_angle_rad=math.pi)
        moved = (-6., -24., 0.)
        samples = solve_chain([root] * 66 + [moved] * 2, rest, **options)
        expected = np.array([root] + [(0., y, 0.) for y in range(40)])
        np.testing.assert_array_equal(samples[:66], np.broadcast_to(expected, samples[:66].shape))
        immediate = solve_chain([root, moved, moved], rest, **options)
        np.testing.assert_array_equal(samples[65:], immediate)

    def test_stationary_root_allows_gravity_to_act(self):
        samples = self.solve(np.zeros((2, 3)), gravity=(1., 0., 0.))
        self.assertGreater(samples[1, 1, 0], 0.)

    def test_mixed_scale_stationary_chain_starts_at_rest(self):
        roots = np.tile([-1e6, 0., 0.], (4, 1))
        rest = np.array([[1e6, 0., 0.], [1e-6, 1e-6, 0.]])
        samples = solve_chain(roots, rest, **(self.options | dict(
            stiffness=0., max_angle_rad=0.)))
        expected = np.array([[-1e6, 0., 0.], [0., 0., 0.], [1e-6, 1e-6, 0.]])
        np.testing.assert_allclose(samples, np.broadcast_to(expected, samples.shape),
                                   rtol=0., atol=1e-20)

    def test_unrepresentable_initial_segments(self):
        prefix = [(600000., 0., 0.)] * 60
        # The last case loses only direction to first order.
        for tip in [(1.002e-6, 1e-6, 0.), (1e-6, 0., 0.), (1e-12, 1e-6, 0.)]:
            with self.subTest(tip=tip), self.assertRaisesRegex(ValueError, 'precision'):
                solve_chain([(0., 0., 0.)], prefix + [tip],
                            **(self.options | dict(max_angle_rad=0.)))

    def test_unrepresentable_projected_segments(self):
        for angle in (0., .65, math.pi):
            options = self.options | dict(substeps=1, max_angle_rad=angle)
            with self.subTest(angle=angle), self.assertRaisesRegex(ValueError, 'precision'):
                solve_chain([(0., 0., 0.), (1e6, 0., 0.)], [(1e-6, 0., 0.)], **options)

    def test_intermediate_projection_must_preserve_geometry(self):
        # Only the midpoint straddles a change in float64 spacing.
        boundary = 2. ** 19
        roots = [(boundary - 1. - math.ulp(boundary), 0., 0.), (boundary + 1., 0., 0.)]
        options = self.options | dict(substeps=2, max_angle_rad=0.)
        with self.assertRaisesRegex(ValueError, 'precision'):
            solve_chain(roots, [(2. ** -19, 0., 0.)], **options)

    def test_projection_preserves_nonzero_delta_direction(self):
        options = self.options | dict(substeps=1, stiffness=0., max_angle_rad=math.pi)
        for length, shift in [(1., 5e-16), (10., 5e-15), (1., math.ulp(0.)), (1., 0.)]:
            with self.subTest(shift=shift):
                roots = [(0., 0., 0.), (length, shift, 0.)]
                samples = solve_chain(roots, [(length, 0., 0.)], **options)
                expected = [0., -length, 0.] if shift else [length, 0., 0.]
                np.testing.assert_allclose(samples[-1, 1] - samples[-1, 0], expected,
                                           rtol=1e-15, atol=0.)

    def test_oversized_vectors_rejected_before_conversion(self):
        huge = np.broadcast_to(0., (1_000_000_000, 3))
        huge_row = np.broadcast_to(0., (1_000_000_000,))
        cases = [('roots', huge, 10000), ('rest', huge, 64),
                 ('gravity', huge, None), ('roots', [huge_row], 10000),
                 ('rest', [huge_row], 64), ('gravity', [huge_row, 0., 0.], None),
                 ('roots', range(10001), 10000), ('rest', range(65), 64),
                 ('gravity', range(10000), None)]
        for name, value, limit in cases:
            with self.subTest(argument=name), \
                    patch('physics_spring_chain.np.asarray', side_effect=AssertionError('converted')):
                with self.assertRaises(ValueError):
                    _vectors(value, name, limit)

    def test_solver_rejects_oversized_vector_shapes(self):
        roots = [[0., 0., 0.]]
        rest = [[0., -1., 0.]]
        cases = [dict(root_positions=np.broadcast_to(0., (10001, 3))),
                 dict(rest_segments=np.broadcast_to(0., (65, 3))),
                 dict(gravity=np.broadcast_to(0., (10001, 3))),
                 dict(root_positions=[[0.] * 10001]),
                 dict(rest_segments=[[0.] * 10001]),
                 dict(gravity=[[0.] * 10001, 0., 0.])]
        for overrides in cases:
            args = dict(root_positions=roots, rest_segments=rest, **self.options)
            args.update(overrides)
            with self.subTest(argument=next(iter(overrides))), self.assertRaises(ValueError):
                solve_chain(**args)

    def test_translation_followthrough_and_damped_return(self):
        roots = np.zeros((240, 3))
        roots[1:, 0] = 1.
        samples = self.solve(roots)
        np.testing.assert_array_equal(samples[:, 0], roots)
        self.assertLess(samples[1, 1, 0], roots[1, 0] - .05)
        self.assert_geometry(samples)
        self.assertLess(np.linalg.norm(samples[-1] - (roots[-1] + np.vstack(([0., 0., 0.], np.cumsum(self.rest, axis=0))))), .005)
        np.testing.assert_array_equal(samples, self.solve(roots))

    def test_large_impulse_is_finite_and_constrained(self):
        roots = np.zeros((30, 3)); roots[1:, 0] = 10000.
        samples = self.solve(roots)
        self.assertTrue(np.isfinite(samples).all())
        self.assert_geometry(samples)

    def test_antiparallel_projection_and_zero_angle(self):
        roots = np.array([[0., 0., 0.], [0., -100., 0.]])
        samples = self.solve(roots, substeps=1, max_angle_rad=0.)
        np.testing.assert_allclose(np.diff(samples, axis=1),
                                   np.broadcast_to(self.rest, (2, 2, 3)), atol=1e-12)
        samples = self.solve(roots, substeps=1)
        self.assert_geometry(samples)

    def test_small_lateral_shift_on_long_segment(self):
        rest = [[1e6, 0., 0.]]
        roots = [[0., 0., 0.], [0., .005, 0.]]
        for angle, expected_y in [(0., .005), (2e-9, .003), (6e-9, 0.)]:
            with self.subTest(angle=angle):
                options = self.options | dict(substeps=1, max_angle_rad=angle)
                samples = solve_chain(roots, rest, **options)
                np.testing.assert_allclose(samples[-1, 1], [1e6, expected_y, 0.],
                                           rtol=0., atol=1e-12)

    def test_tiny_cone_preserves_bend_plane(self):
        roots = [[0., 0., 0.], [0., 0., 5e-7]]
        options = self.options | dict(substeps=1, max_angle_rad=2e-13)
        samples = solve_chain(roots, [[1e6, 0., 0.]], **options)
        np.testing.assert_allclose(samples[-1, 1], [1e6, 0., 3e-7],
                                   rtol=0., atol=1e-15)

    def test_subnormal_tangent_preserves_length_and_bend(self):
        s = math.ulp(0.)
        roots = [[0., 0., 0.], [2., s, s]]
        options = self.options | dict(substeps=1)
        samples = solve_chain(roots, [[1., 0., 0.]], **options)
        segment = samples[-1, 1] - samples[-1, 0]
        bend = math.atan2(math.hypot(*segment[1:]), segment[0])
        with self.subTest('length'):
            self.assertAlmostEqual(math.hypot(*segment), 1., delta=1e-12)
        with self.subTest('angle'):
            self.assertAlmostEqual(bend, options['max_angle_rad'], delta=1e-12)

    def test_near_antiparallel_diagonal_cone(self):
        rest = np.array([[1., 1., 0.]])
        roots = np.array([[0., 0., 0.], [2., 2., -2e-12]])
        samples = solve_chain(roots, rest, **(self.options | dict(substeps=1)))
        segment = samples[-1, 1] - samples[-1, 0]
        length = np.linalg.norm(segment)
        cosine = np.dot(segment / length, rest[0] / np.linalg.norm(rest[0]))
        with self.subTest('length'):
            self.assertAlmostEqual(length, np.linalg.norm(rest[0]), delta=1e-12)
        with self.subTest('angle'):
            self.assertGreaterEqual(cosine, math.cos(.65) - 1e-12)

    def test_narrow_numpy_substeps_respect_work_bound(self):
        roots = np.zeros((1001, 3))
        rest = np.tile([[0., -1., 0.]], (21, 1))
        with np.errstate(over='raise'), self.assertRaisesRegex(ValueError, 'integration work limit'):
            solve_chain(roots, rest, **(self.options | dict(substeps=np.int16(100))))

    def test_narrow_numpy_substeps_track_roots(self):
        roots = np.array([[0., 0., 0.], [1., 2., 3.]])
        samples = self.solve(roots, substeps=np.int8(127))
        np.testing.assert_array_equal(samples[:, 0], roots)

    def test_gravity_and_exact_root_samples(self):
        roots = np.zeros((30, 3)); roots[1:, 0] = .1
        samples = self.solve(roots, gravity=(1., 0., 0.))
        np.testing.assert_array_equal(samples[:, 0], roots)
        self.assertGreater(samples[-1, 1, 0] - roots[-1, 0], .001)
        self.assert_geometry(samples)

    def test_rejects_invalid_and_excessive_work(self):
        roots = np.zeros((2, 3))
        for options in (dict(substeps=0), dict(fps=0), dict(stiffness=-1),
                        dict(damping=float('nan')), dict(max_angle_rad=4),
                        dict(gravity=(0., float('inf'), 0.)), dict(substeps=10000)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.solve(roots, **options)
        with self.assertRaises(ValueError):
            self.solve(np.zeros((100000, 3)))
        with self.assertRaises(ValueError):
            self.solve(np.zeros((10000, 3)), substeps=128)
        with self.assertRaises(ValueError):
            self.solve(roots, fps=1, substeps=1, stiffness=100.)
        with self.assertRaises(ValueError):
            solve_chain(roots, np.zeros((1, 3)), **self.options)
        with self.assertRaises(ValueError):
            solve_chain(roots, np.ones((65, 3)), **self.options)


if __name__ == '__main__':
    unittest.main()
