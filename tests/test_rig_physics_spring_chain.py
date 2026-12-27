"""Numerical behavior and input bounds of the anchored chain solver."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_spring_chain import solve_chain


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
