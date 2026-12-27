"""Offline lens warp and sampling contracts."""
import sys
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from camera3d_lens_fx import LensProfile, distort_points, inverse_points, apply_lens_fx, MAX_PIXELS
import camera3d_lens_fx


class LensEffects(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((9, 9))
        checker = ((x + y) % 2 * 255).astype(np.uint8)
        self.pixels = np.stack((checker, 255 - checker, checker, x * 20 + y), axis=-1).astype(np.uint8)
        self.image = Image.fromarray(self.pixels)

    def test_identity_bypasses_sampling_and_preserves_alpha(self):
        result = apply_lens_fx(self.image, LensProfile(anamorphic_ratio=2))
        np.testing.assert_array_equal(np.asarray(result), self.pixels)
        self.assertIsNot(result, self.image)

    def test_center_and_opposite_radial_shifts(self):
        points = np.array([[.5, .5], [.9, .9]])
        barrel = distort_points(points, LensProfile(k1=-.2))
        pincushion = distort_points(points, LensProfile(k1=.2))
        np.testing.assert_array_equal(barrel[0], points[0])
        np.testing.assert_array_equal(pincushion[0], points[0])
        self.assertTrue(np.all(barrel[1] < points[1]))
        self.assertTrue(np.all(pincushion[1] > points[1]))
        colored = apply_lens_fx(self.image, LensProfile(scale_r=.8, scale_b=1.2))
        np.testing.assert_array_equal(np.asarray(colored)[4, 4], self.pixels[4, 4])
        np.testing.assert_array_equal(np.asarray(colored)[:, :, 3], self.pixels[:, :, 3])

    def test_forward_inverse_with_tangential_and_anamorphic(self):
        profile = LensProfile(cx=.4, cy=.6, anamorphic_ratio=1.33, k1=.12, k2=-.02,
                              k3=.01, p1=.007, p2=-.009)
        points = np.array([[.4, .6], [0, 0], [.8, .2], [1, 1]])
        np.testing.assert_allclose(inverse_points(distort_points(points, profile), profile),
                                   points, atol=1e-9, rtol=0)

    def test_bilinear_clamped_border_and_alpha(self):
        pixels = np.array([[[0, 0, 0, 10], [100, 100, 100, 20], [200, 200, 200, 30]]], dtype=np.uint8)
        result = np.asarray(apply_lens_fx(Image.fromarray(pixels), LensProfile(scale_r=2, scale_g=.5)))
        np.testing.assert_array_equal(result[0, :, 0], [0, 100, 200])
        np.testing.assert_array_equal(result[0, :, 1], [50, 100, 150])
        np.testing.assert_array_equal(result[0, :, 3], [10, 20, 30])

    def test_warp_samples_alpha_and_keeps_center(self):
        result = np.asarray(apply_lens_fx(self.image, LensProfile(k1=.3)))
        np.testing.assert_array_equal(result[4, 4], self.pixels[4, 4])
        self.assertFalse(np.array_equal(result[:, :, 3], self.pixels[:, :, 3]))
        self.assertFalse(np.array_equal(result[:, :, :3], self.pixels[:, :, :3]))
        with self.assertRaisesRegex(ValueError, 'converg'):
            apply_lens_fx(self.image, LensProfile(k1=-1))

    def test_invalid_inputs_and_nonconvergence(self):
        for kwargs in ({'cx': float('nan')}, {'cy': 2}, {'anamorphic_ratio': 0},
                       {'scale_r': -1}, {'k1': float('inf')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LensProfile(**kwargs)
        with self.assertRaises(ValueError):
            distort_points([[float('nan'), 0]], LensProfile())
        with self.assertRaisesRegex(ValueError, 'converg'):
            inverse_points([[1, 1]], LensProfile(k1=-1), max_iterations=1)
        with self.assertRaises(ValueError):
            apply_lens_fx(Image.new('RGB', (MAX_PIXELS + 1, 1)), LensProfile())

    def test_oversized_points_rejected_before_numpy_conversion(self):
        broadcast = np.broadcast_to(np.array([0, 0], dtype=np.float32), (MAX_PIXELS + 1, 2))
        oversized_sequence = range(MAX_PIXELS * 4 + 65)
        nested_arrays = [np.zeros((MAX_PIXELS, 2)), np.zeros((1, 2))]
        for api in (distort_points, inverse_points):
            for points in (broadcast, oversized_sequence, nested_arrays):
                with self.subTest(api=api.__name__, kind=type(points).__name__):
                    with mock.patch.object(camera3d_lens_fx.np, 'asarray', side_effect=AssertionError('converted')):
                        with self.assertRaises(ValueError):
                            api(points, LensProfile())
        np.testing.assert_array_equal(distort_points(((0, 1), (1, 0)), LensProfile()), [[0, 1], [1, 0]])

    def test_fold_root_has_only_a_residual_guarantee(self):
        profile = LensProfile(k1=2, k2=-8)
        point = np.array([[1., .5]])
        np.testing.assert_array_equal(inverse_points(point, profile), point)
        self.assertIn('may be singular or non-unique', camera3d_lens_fx.__doc__)
        self.assertIn('avoid folds', camera3d_lens_fx.__doc__)


if __name__ == '__main__':
    unittest.main()
