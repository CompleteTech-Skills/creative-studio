import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from retopo_multires_bake import bake, reconstruct, error_report, MAX_SAMPLES


class MultiresBakeTests(unittest.TestCase):
    def test_displaced_sphere(self):
        theta = np.linspace(.1, np.pi - .1, 24)
        phi = np.linspace(0, 2*np.pi, 32, endpoint=False)
        t, p = np.meshgrid(theta, phi)
        n = np.column_stack((np.sin(t).ravel()*np.cos(p).ravel(),
                             np.sin(t).ravel()*np.sin(p).ravel(), np.cos(t).ravel()))
        tangent = np.column_stack((-np.sin(p).ravel(), np.cos(p).ravel(), np.zeros(p.size)))
        frames = np.stack((tangent, np.cross(n, tangent), n), axis=1)
        height = .12*np.sin(4*t).ravel()*np.cos(3*p).ravel()
        high = n + height[:, None]*n
        encoded = bake(n, high, frames, 'float32')
        self.assertEqual(encoded['height']['values'].dtype, np.float32)
        self.assertEqual(encoded['vector']['values'].dtype, np.float32)
        restored = reconstruct(n, frames, encoded['height'])
        report = error_report(high, restored, frames)
        self.assertLess(report['rms'] / np.sqrt(np.mean(height**2)), .02)
        self.assertLess(report['maximum'], 1e-7)

    def test_rotated_frame_negative_offsets_and_tangential_loss(self):
        frames = np.array([[[0, 1, 0], [-1, 0, 0], [0, 0, 1]]], float)
        low = np.array([[1., 2., 3.]])
        high = low + [[-2., 3., -4.]]
        encoded = bake(low, high, frames, 'float32')
        np.testing.assert_allclose(encoded['vector']['values'], [[3, 2, -4]])
        np.testing.assert_allclose(encoded['height']['values'], [[-4]])
        np.testing.assert_allclose(reconstruct(low, frames, encoded['vector']), high)
        report = error_report(high, reconstruct(low, frames, encoded['height']), frames)
        self.assertAlmostEqual(report['rms'], np.sqrt(13))
        self.assertAlmostEqual(report['tangential_rms'], np.sqrt(13))
        self.assertEqual(report['normal_rms'], 0)

    def test_quantization_and_constant_channels(self):
        low = np.zeros((5, 3))
        frames = np.repeat(np.eye(3)[None], 5, axis=0)
        high = np.array([[-3, 7, -5], [-1.5, 7, -4], [0, 7, -3], [2, 7, -2], [4, 7, -1]])
        encoded = bake(low, high, frames, 'uint16')
        vector = encoded['vector']
        self.assertEqual(vector['values'].dtype, np.uint16)
        self.assertEqual(vector['scale'][1], 0)
        self.assertEqual(vector['bias'][1], 7)
        self.assertTrue(np.all(np.abs(reconstruct(low, frames, vector) - high) <= vector['scale']/2 + 1e-12))
        scalar = encoded['height']
        self.assertTrue(np.all(np.abs(reconstruct(low, frames, scalar)[:, 2] - high[:, 2]) <= scalar['scale'][0]/2 + 1e-12))

    def test_uint16_subnormal_ranges(self):
        low = np.zeros((2, 3))
        frames = np.repeat(np.eye(3)[None], 2, axis=0)
        unit = np.finfo(np.float64).smallest_subnormal
        # The ideal scale rounds to zero for z and down to one unit for x.
        high = np.array([[0, 0, 0], [-80000 * unit, 0, 1e-320]])
        records = bake(low, high, frames, 'uint16')
        for kind, expected in (('height', high * [0, 0, 1]), ('vector', high)):
            with self.subTest(kind=kind):
                np.testing.assert_array_equal(reconstruct(low, frames, records[kind]), expected)
        np.testing.assert_array_equal(records['vector']['scale'], [2 * unit, 0, unit])

    def test_reconstruction_rejects_invalid_records(self):
        low = np.zeros((2, 3))
        frames = np.repeat(np.eye(3)[None], 2, axis=0)
        record = bake(low, low, frames, 'uint16')['vector']
        for changes in ({'values': np.zeros((1, 3), dtype=np.uint16)},
                        {'values': np.zeros((2, 3), dtype=np.float32)},
                        {'scale': [1, -1, 1]}, {'bias': [0, np.nan, 0]},
                        {'encoding': 'bad'}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    reconstruct(low, frames, {**record, **changes})

    def test_large_projected_bias_round_trips(self):
        diagonal = np.ones(3) / np.sqrt(3)
        tangent = np.array([1., -1., 0.]) / np.sqrt(2)
        rotated = np.stack((tangent, np.cross(diagonal, tangent), diagonal))
        for frame, low, high in (
                (np.eye(3), [0, 0, -7e99], [0, 0, 7e99]),
                (rotated, [-1e100]*3, [1e100]*3),
                (rotated, [1e100]*3, [-1e100]*3)):
            with self.subTest(low=low, high=high):
                low, high = np.array([low]), np.array([high])
                frames = frame[None]
                records = bake(low, high, frames, 'uint16')
                for kind in ('height', 'vector'):
                    with self.subTest(kind=kind):
                        np.testing.assert_allclose(
                            reconstruct(low, frames, records[kind]), high,
                            rtol=1e-14, atol=1e85)

    def test_oblique_height_exceeds_source_limit(self):
        low = [[9e99, 0, 0]]
        high = [[9e99, 8e99, 0]]
        c = 1 / np.sqrt(2)
        frames = [[[c, -c, 0], [0, 0, -1], [c, c, 0]]]
        height = bake(low, high, frames, 'uint16')['height']
        actual = reconstruct(low, frames, height)
        np.testing.assert_allclose(actual, [[1.3e100, 4e99, 0]])
        report = error_report(high, actual, frames)
        np.testing.assert_allclose(report['tangential_rms'], 4e99 * np.sqrt(2))

    def test_error_report_validates_positions(self):
        expected = [[0, 0, 0]]
        frames = np.eye(3)[None]
        for actual in ([[1e150, 0, 0]], [[np.nan, 0, 0]], [[0, 0]], expected * 2):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                error_report(expected, actual, frames)
        with self.assertRaises(ValueError):
            error_report([[1.3e100, 0, 0]], expected, frames)

    def test_tiny_errors_are_reported(self):
        low = np.zeros((2, 3))
        high = np.array([[0, 0, 1e-200], [3e-200, 4e-200, 0]])
        frames = np.repeat(np.eye(3)[None], 2, axis=0)
        height = bake(low, high, frames, 'float32')['height']
        report = error_report(high, reconstruct(low, frames, height), frames)
        self.assertAlmostEqual(report['maximum'] / 1e-200, 5)
        self.assertAlmostEqual(report['rms'] / 1e-200, np.sqrt(13))
        self.assertAlmostEqual(report['normal_maximum'] / 1e-200, 1)
        self.assertAlmostEqual(report['normal_rms'] / 1e-200, 1 / np.sqrt(2))
        self.assertAlmostEqual(report['tangential_maximum'] / 1e-200, 5)
        self.assertAlmostEqual(report['tangential_rms'] / 1e-200, 5 / np.sqrt(2))
        self.assertTrue(all(value == 0 for value in error_report(low, low, frames).values()))

    def test_reject_invalid_inputs(self):
        low = np.zeros((2, 3))
        frames = np.repeat(np.eye(3)[None], 2, axis=0)
        for a, b, f in ((low, low[:1], frames), (low, low, frames[:1]),
                        (low, np.full_like(low, np.nan), frames),
                        (low, low, frames * 0), (low, low, frames * 2),
                        (low, low, np.full_like(frames, np.inf)),
                        (np.zeros((MAX_SAMPLES+1, 3)), low, frames),
                        (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3, 3)))):
            with self.subTest(shape=a.shape):
                with self.assertRaises(ValueError):
                    bake(a, b, f, 'float32')
        with self.assertRaises(ValueError):
            bake(low, low, frames, 'unknown')


if __name__ == '__main__':
    unittest.main()
