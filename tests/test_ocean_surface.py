"""Offline checks for the periodic Gerstner surface."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ocean_surface import evaluate_gerstner

HAS_NUMPY = importlib.util.find_spec('numpy') is not None
if HAS_NUMPY:
    import numpy as np


@unittest.skipUnless(HAS_NUMPY, 'NumPy is an optional rig dependency')
class GerstnerTests(unittest.TestCase):
    def setUp(self):
        self.x, self.z = np.meshgrid(np.linspace(0, 12, 17), np.linspace(0, 8, 13))
        self.wave = dict(amplitude=0.3, direction=(2, 1), angular_frequency=1.7,
                         steepness=0.5, phase=0.2)

    def surface(self, waves, time=0, x=None, z=None):
        return evaluate_gerstner(self.x if x is None else x, self.z if z is None else z,
                                 (12, 8), 5, time, waves)

    def test_flat(self):
        out = self.surface([])
        np.testing.assert_allclose(out['positions'], np.stack((self.x, np.zeros_like(self.x), self.z), axis=-1))
        np.testing.assert_allclose(out['normals'], np.broadcast_to([0, 1, 0], out['normals'].shape))
        np.testing.assert_allclose(out['jacobian'], 1)

    def test_analytic_derivatives(self):
        out = self.surface([self.wave], 0.37)
        h = 1e-5
        dx = (self.surface([self.wave], .37, x=self.x+h)['positions'] - self.surface([self.wave], .37, x=self.x-h)['positions']) / (2*h)
        dz = (self.surface([self.wave], .37, z=self.z+h)['positions'] - self.surface([self.wave], .37, z=self.z-h)['positions']) / (2*h)
        np.testing.assert_allclose(out['tangent_x'], dx, atol=1e-9)
        np.testing.assert_allclose(out['tangent_z'], dz, atol=1e-9)
        normals = np.cross(dz, dx)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        np.testing.assert_allclose(out['normals'], normals, atol=1e-9)
        np.testing.assert_allclose(out['jacobian'], dx[..., 0]*dz[..., 2]-dx[..., 2]*dz[..., 0], atol=1e-9)

    def test_tile_and_loop(self):
        waves = [self.wave, dict(amplitude=.15, direction=(-1, 2), angular_frequency=3., steepness=.4, phase=-.4)]
        out = self.surface(waves, .43)
        end = self.surface(waves, 5.43)
        self.assertLess(np.max(np.abs(out['positions'] - end['positions'])), 1e-5)
        displacement = out['positions'] - np.stack((self.x, np.zeros_like(self.x), self.z), axis=-1)
        for value in (displacement, out['normals'], out['jacobian']):
            np.testing.assert_allclose(value[:, 0], value[:, -1], atol=1e-12)
            np.testing.assert_allclose(value[0], value[-1], atol=1e-12)
        self.assertGreater(np.min(out['jacobian']), 0)

    def test_frequency_rounds_to_loop_harmonic(self):
        wave = dict(amplitude=1, direction=(1, 0), angular_frequency=1.7,
                    steepness=0, phase=0)
        out = self.surface([wave], 1.25, x=np.array([0.]), z=np.array([0.]))
        # 1.7 rad/s rounds to the first harmonic of a five-second loop.
        np.testing.assert_allclose(out['positions'][..., 1], [-1], atol=1e-14)

    def test_bad_inputs_and_limits(self):
        for period in (0, -1, float('nan'), float('inf')):
            with self.subTest(period=period), self.assertRaises(ValueError):
                evaluate_gerstner(self.x, self.z, (12, 8), period, 0, [])
        for direction in ((0, 0), (1.2, 0), (float('nan'), 1), (1,), (1000000000, 0)):
            with self.subTest(direction=direction), self.assertRaises(ValueError):
                self.surface([dict(self.wave, direction=direction)])
        for lengths in ((0, 8), (12, -1), (12, float('inf'))):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                evaluate_gerstner(self.x, self.z, lengths, 5, 0, [])
        with self.assertRaises(ValueError): self.surface([self.wave] * 257)
        with self.assertRaises(ValueError): self.surface([], x=np.zeros((1025, 1025)), z=np.zeros((1025, 1025)))
        with self.assertRaises(ValueError): self.surface([], x=np.array([float('nan')]), z=np.array([0]))
        with self.assertRaises(ValueError): self.surface([dict(self.wave, amplitude=-1)])
        with self.assertRaises(ValueError): self.surface([self.wave], time=float('inf'))


if __name__ == '__main__':
    unittest.main()
