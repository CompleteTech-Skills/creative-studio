"""Frame covariance and translation behavior of the anchored spring chain."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_spring_chain import solve_chain


class SpringChainFrameAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.roots = np.array([
            [0.0, 0.0, 0.0],
            [0.07, -0.03, 0.02],
            [0.12, 0.04, -0.01],
            [0.03, 0.09, 0.05],
            [-0.04, 0.02, 0.08],
            [0.02, -0.05, 0.03],
        ])
        self.rest = np.array([
            [0.31, -0.22, 0.14],
            [-0.17, -0.28, 0.19],
        ])
        self.gravity = np.array([0.0, -0.73, 0.41])
        self.options = dict(fps=24, substeps=4, stiffness=7.0, drag=0.8,
                            damping=1.3, max_angle_rad=1.1)
        self.tolerance = 2e-12

    def solve(self, roots, rest, gravity):
        return solve_chain(roots, rest, **(self.options | {'gravity': gravity}))

    def assert_roots_and_lengths(self, samples, roots, rest):
        np.testing.assert_array_equal(samples[:, 0], roots)
        expected = np.broadcast_to(np.linalg.norm(rest, axis=1),
                                   (len(roots), len(rest)))
        np.testing.assert_allclose(np.linalg.norm(np.diff(samples, axis=1), axis=2),
                                   expected, rtol=0.0, atol=1e-10)

    def test_proper_quarter_turn_covariance(self):
        # Right-handed 90-degree rotation about Z: (x,y,z) -> (-y,x,z).
        rotation = np.array([[0.0, -1.0, 0.0],
                             [1.0,  0.0, 0.0],
                             [0.0,  0.0, 1.0]])
        baseline = self.solve(self.roots, self.rest, self.gravity)
        rotated = self.solve(self.roots @ rotation.T, self.rest @ rotation.T,
                             self.gravity @ rotation.T)
        self.assert_roots_and_lengths(baseline, self.roots, self.rest)
        self.assert_roots_and_lengths(rotated, self.roots @ rotation.T,
                                      self.rest @ rotation.T)
        np.testing.assert_allclose(rotated, baseline @ rotation.T,
                                   rtol=0.0, atol=self.tolerance)

    def test_translation_invariance(self):
        offset = np.array([0.83, -0.46, 0.29])
        baseline = self.solve(self.roots, self.rest, self.gravity)
        translated = self.solve(self.roots + offset, self.rest, self.gravity)
        self.assert_roots_and_lengths(baseline, self.roots, self.rest)
        self.assert_roots_and_lengths(translated, self.roots + offset, self.rest)
        np.testing.assert_allclose(translated, baseline + offset,
                                   rtol=0.0, atol=self.tolerance)


if __name__ == '__main__':
    unittest.main()
