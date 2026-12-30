"""Offline tests for cross-device RGBA render comparison policy."""
import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from render3d_determinism import compare_images


CPU = {'device_backend': 'cpu', 'driver_version': 'cpu-runtime', 'blender_version': '4.3.0'}
GPU = {'device_backend': 'optix', 'driver_version': '550.90', 'blender_version': '4.3.0'}


def image(width=32, height=24):
    """A simple opaque RGBA image with a rectangular foreground silhouette."""
    value = np.zeros((height, width, 4), dtype=np.float64)
    value[5:19, 8:24, :3] = (0.25, 0.5, 0.75)
    value[5:19, 8:24, 3] = 1.0
    return value


class CrossDeviceComparison(unittest.TestCase):
    def test_identical_cross_device_images_pass_perceptual_gate(self):
        pixels = image()
        result = compare_images(pixels, pixels.copy(), CPU, GPU)
        self.assertEqual(result['admission'], 'bounded-perceptual')
        self.assertTrue(result['admitted'])
        self.assertEqual(result['metrics']['rmse_rgba'], 0.0)
        self.assertEqual(result['metrics']['max_abs'], 0.0)
        self.assertEqual(result['metrics']['changed_pixel_fraction'], 0.0)
        self.assertEqual(result['metrics']['silhouette_iou'], 1.0)
        self.assertAlmostEqual(result['metrics']['global_ssim'], 1.0)

    def test_small_rounding_differences_pass_and_report_metrics(self):
        reference = image()
        candidate = reference.copy()
        # Match the issue's synthetic class: a few tiny floating-point changes.
        candidate[8:11, 11:15, :3] += 0.0002
        result = compare_images(reference, candidate, CPU, GPU)
        metrics = result['metrics']
        self.assertTrue(result['admitted'], result['reason'])
        self.assertLess(metrics['rmse_rgba'], 0.001)
        self.assertAlmostEqual(metrics['max_abs'], 0.0002)
        self.assertAlmostEqual(metrics['changed_pixel_fraction'], 12 / (32 * 24))
        self.assertEqual(metrics['silhouette_iou'], 1.0)
        self.assertGreaterEqual(metrics['global_ssim'], 0.995)

    def test_changed_silhouette_fails_perceptual_gate(self):
        reference = image()
        candidate = reference.copy()
        candidate[5:19, 8:13, :] = 0.0
        result = compare_images(reference, candidate, CPU, GPU)
        self.assertFalse(result['admitted'])
        self.assertLess(result['metrics']['silhouette_iou'], 0.99)

    def test_large_color_change_fails_perceptual_gate(self):
        reference = image()
        candidate = reference.copy()
        candidate[5:19, 8:24, :3] = (1.0, 0.0, 0.0)
        result = compare_images(reference, candidate, CPU, GPU)
        self.assertFalse(result['admitted'])
        self.assertGreater(result['metrics']['rmse_rgba'], 0.005)

    def test_same_device_requires_equal_hashes_for_exact_admission(self):
        pixels = image()
        with self.assertRaisesRegex(ValueError, 'hash'):
            compare_images(pixels, pixels.copy(), CPU, dict(CPU), 'a' * 64, 'b' * 64)
        with self.assertRaisesRegex(ValueError, 'hash'):
            compare_images(pixels, pixels.copy(), CPU, dict(CPU))
        result = compare_images(pixels, pixels.copy(), CPU, dict(CPU), 'a' * 64, 'a' * 64)
        self.assertEqual(result['admission'], 'exact-hash')
        self.assertTrue(result['admitted'])

    def test_same_device_equal_hashes_cannot_admit_different_rgba_data(self):
        reference = image()
        candidate = reference.copy()
        candidate[8, 10, 0] += 0.1
        with self.assertRaisesRegex(ValueError, 'hash|image'):
            compare_images(reference, candidate, CPU, dict(CPU), 'a' * 64, 'a' * 64)

    def test_invalid_dimensions_values_and_provenance_are_rejected(self):
        reference = image()
        with self.assertRaisesRegex(ValueError, 'dimension|shape'):
            compare_images(reference, image(width=31), CPU, GPU)
        invalid = reference.copy()
        invalid[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            compare_images(invalid, reference, CPU, GPU)
        invalid = reference.copy()
        invalid[0, 0, 0] = 1.1
        with self.assertRaisesRegex(ValueError, r'range|\[0, 1\]'):
            compare_images(invalid, reference, CPU, GPU)
        for provenance in (
            {'device_backend': 'vulkan', 'driver_version': 'x', 'blender_version': '4.3.0'},
            {'device_backend': 17, 'driver_version': 'x', 'blender_version': '4.3.0'},
            {'device_backend': 'cuda', 'driver_version': '', 'blender_version': '4.3.0'},
            {'device_backend': 'cuda', 'driver_version': 'x', 'blender_version': ''},
            {'device_backend': 'cuda', 'driver_version': 'x', 'blender_version': '4.2.0'},
        ):
            with self.subTest(provenance=provenance), self.assertRaises(ValueError):
                compare_images(reference, reference, CPU, provenance)

    def test_empty_silhouettes_have_defined_iou(self):
        empty = np.zeros((4, 5, 4), dtype=np.float64)
        result = compare_images(empty, empty.copy(), CPU, GPU)
        self.assertEqual(result['metrics']['silhouette_iou'], 1.0)

    def test_alpha_mask_uses_strictly_greater_than_half(self):
        reference = np.zeros((1, 2, 4), dtype=np.float64)
        candidate = reference.copy()
        reference[0, 0, 3] = 0.5
        candidate[0, 0, 3] = 0.5001
        result = compare_images(reference, candidate, CPU, GPU)
        self.assertEqual(result['metrics']['silhouette_iou'], 0.0)

    def test_empty_against_nonempty_silhouette_has_zero_iou(self):
        empty = np.zeros((4, 5, 4), dtype=np.float64)
        occupied = empty.copy()
        occupied[1, 2, 3] = 1.0
        result = compare_images(empty, occupied, CPU, GPU)
        self.assertEqual(result['metrics']['silhouette_iou'], 0.0)


if __name__ == '__main__':
    unittest.main()
