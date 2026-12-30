"""Wind coupling behavior of the anchored spring chain solver."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_spring_chain import solve_chain


class SpringChainWindTests(unittest.TestCase):
    def setUp(self):
        self.rest = np.array([[0., -1., 0.], [0., -1., 0.]])
        self.options = dict(fps=30, substeps=4, stiffness=20., drag=1., damping=2.,
                            max_angle_rad=math.pi, gravity=(0., 0., 0.))

    def solve(self, roots, **options):
        return solve_chain(roots, self.rest, **(self.options | options))

    @staticmethod
    def steady(direction=(1., 0., 0.), speed=3.):
        return dict(preset='steady_breeze', direction=direction, speed=speed)

    def assert_lengths(self, samples):
        lengths = np.linalg.norm(np.diff(samples, axis=1), axis=2)
        np.testing.assert_allclose(lengths, 1., rtol=1e-10, atol=1e-10)
        self.assertTrue(np.isfinite(samples).all())

    def test_steady_wind_deflects_and_reverse_wind_reverses(self):
        roots = np.zeros((61, 3))
        east = self.solve(roots, wind=self.steady(), wind_coupling=8.)
        west = self.solve(roots, wind=self.steady(direction=(-1., 0., 0.)), wind_coupling=8.)
        self.assertGreater(east[-1, -1, 0], 0.)
        self.assertLess(west[-1, -1, 0], 0.)
        self.assertAlmostEqual(east[-1, -1, 0], -west[-1, -1, 0], delta=.02)
        self.assert_lengths(east)
        self.assert_lengths(west)

    def test_seeded_turbulence_is_repeatable(self):
        roots = np.zeros((37, 3))
        wind = dict(preset='turbulence_noise', direction=(1., 0., 0.), speed=1.,
                    amplitude=.4, period=1.7, seed=91)
        first = self.solve(roots, wind=wind, wind_coupling=4.)
        second = self.solve(roots, wind=wind, wind_coupling=4.)
        np.testing.assert_array_equal(first, second)
        self.assert_lengths(first)

    def test_wind_couples_when_root_moves(self):
        roots = np.array([[0., 0., 0.]] * 30 + [[1., 0., 0.]] * 31)
        samples = self.solve(roots, wind=self.steady(), wind_coupling=5.)
        np.testing.assert_array_equal(samples[:, 0], roots)
        self.assertNotEqual(samples[-1, -1, 0], 0.)
        self.assert_lengths(samples)

    def test_zero_coupling_preserves_legacy_results(self):
        roots = np.array([[0., 0., 0.]] * 8 + [[.3, 0., 0.]] * 14)
        legacy = self.solve(roots)
        disabled = self.solve(roots, wind=self.steady(), wind_coupling=0.)
        np.testing.assert_array_equal(disabled, legacy)

    def test_invalid_wind_and_coupling_are_rejected(self):
        roots = np.zeros((3, 3))
        invalid = ['steady_breeze', {},
                   dict(preset='unknown', direction=(1, 0, 0), speed=1),
                   dict(preset='steady_breeze', direction=(0, 0, 0), speed=1),
                   dict(preset='steady_breeze', direction=(1, 0, 0), speed=-1)]
        for wind in invalid:
            with self.subTest(wind=wind), self.assertRaises(ValueError):
                self.solve(roots, wind=wind, wind_coupling=1.)
        for coupling in (-1., math.inf, math.nan, 'bad'):
            with self.subTest(coupling=coupling), self.assertRaises(ValueError):
                self.solve(roots, wind=self.steady(), wind_coupling=coupling)
        with self.assertRaisesRegex(ValueError, 'stability bound'):
            self.solve(roots, fps=1, substeps=1, wind=self.steady(), wind_coupling=1.1)

    def test_wind_sampling_counts_toward_work_limit(self):
        roots = np.zeros((10_000, 3))
        rest = np.tile([[0., -1., 0.]], (2, 1))
        options = self.options | dict(fps=1000, substeps=100)
        with self.assertRaisesRegex(ValueError, 'integration work limit'):
            solve_chain(roots, rest, **options, wind=self.steady(), wind_coupling=1.)

    def test_large_finite_wind_is_bounded_without_overflow(self):
        roots = np.zeros((3, 3))
        wind = self.steady(speed=1e308)
        samples = self.solve(roots, wind=wind, wind_coupling=1.)
        self.assertTrue(np.isfinite(samples).all())
        self.assert_lengths(samples)

    def test_equivalent_fixed_steps_match_across_output_rates(self):
        roots30 = np.column_stack((np.linspace(0., .5, 31), np.zeros(31), np.zeros(31)))
        roots60 = np.column_stack((np.linspace(0., .5, 61), np.zeros(61), np.zeros(61)))
        args30 = dict(fps=30, substeps=4, stiffness=20., drag=1., damping=2.,
                      max_angle_rad=math.pi, gravity=(0., 0., 0.))
        args60 = args30 | dict(fps=60, substeps=2)
        wind = self.steady(speed=2.)
        coarse = solve_chain(roots30, self.rest, **args30, wind=wind, wind_coupling=3.)
        fine = solve_chain(roots60, self.rest, **args60, wind=wind, wind_coupling=3.)
        np.testing.assert_allclose(coarse, fine[::2], rtol=1e-12, atol=1e-12)
        self.assert_lengths(coarse)


if __name__ == '__main__':
    unittest.main()
