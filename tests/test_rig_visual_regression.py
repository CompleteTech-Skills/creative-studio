import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from visual_regression import compare_images


class VisualRegressionTests(unittest.TestCase):
    def test_delivery_runner_discovers_module_without_checkout_on_path(self):
        scripts = Path(__file__).resolve().parents[1] / 'scripts'
        code = (
            'import sys; sys.path.insert(0, sys.argv[1]); '
            'from verify_public_delivery import load_module; '
            'suite = load_module("test_rig_visual_regression.py"); '
            'assert suite.countTestCases() >= 7; '
            'assert not any(isinstance(t, __import__("unittest").loader._FailedTest) '
            'for group in suite for t in group)'
        )
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-I', '-c', code, str(scripts)],
                                    cwd=directory, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def compare(self, first, second, threshold=0):
        a, b, heat = (self.root / name for name in ('a.png', 'b.png', 'heat.png'))
        Image.fromarray(first).save(a)
        Image.fromarray(second).save(b)
        return compare_images(a, b, threshold=threshold, heatmap_path=heat), heat

    def test_identical_flat_and_textured(self):
        flat = np.full((9, 10, 4), 123, dtype=np.uint8)
        textured = np.random.default_rng(4).integers(0, 256, (9, 10, 4), dtype=np.uint8)
        for image in (flat, textured):
            with self.subTest(flat=image is flat):
                result, _ = self.compare(image, image)
                self.assertEqual(result['ssim'], 1.0)
                self.assertEqual(result['mae'], 0.0)
                self.assertEqual(result['rmse'], 0.0)
                self.assertEqual(result['max_channel_delta'], 0)
                self.assertEqual(result['percent_pixels_over_threshold'], 0.0)

    def test_one_pixel_and_heatmap(self):
        a = np.zeros((2, 2, 4), dtype=np.uint8)
        b = a.copy()
        b[1, 0] = [4, 8, 12, 16]
        result, heat = self.compare(a, b, threshold=10)
        self.assertEqual(result['mae'], 2.5)
        self.assertAlmostEqual(result['rmse'], math.sqrt(480 / 16))
        self.assertEqual(result['max_channel_delta'], 16)
        self.assertEqual(result['percent_pixels_over_threshold'], 25.0)
        with Image.open(heat) as image:
            self.assertEqual(image.size, (2, 2))
            pixels = np.asarray(image.convert('RGB'))
        self.assertTrue(np.all(pixels[0, 0] == 0))
        self.assertTrue(np.any(pixels[1, 0] != 0))
        self.assertTrue(np.all(pixels[1, 1] == 0))

    def test_constant_ssim_and_threshold_boundary(self):
        a = np.zeros((1, 1, 4), dtype=np.uint8)
        b = np.full((1, 1, 4), 10, dtype=np.uint8)
        result, _ = self.compare(a, b, threshold=10)
        c1 = (0.01 * 255) ** 2
        self.assertAlmostEqual(result['ssim'], c1 / (100 + c1))
        self.assertEqual(result['percent_pixels_over_threshold'], 0.0)
        result, _ = self.compare(a, b, threshold=9)
        self.assertEqual(result['percent_pixels_over_threshold'], 100.0)

    def test_alpha_and_unsigned_subtraction(self):
        a = np.zeros((3, 3, 4), dtype=np.uint8)
        b = a.copy()
        a[1, 1, 3] = 255
        forward, _ = self.compare(a, b, threshold=254)
        reverse, _ = self.compare(b, a, threshold=254)
        self.assertEqual(forward, reverse)
        self.assertEqual(forward['max_channel_delta'], 255)
        self.assertAlmostEqual(forward['mae'], 255 / 36)
        self.assertLess(forward['ssim'], 1)

    def test_shift_and_displaced_shape(self):
        a = np.zeros((24, 24, 4), dtype=np.uint8)
        a[:, :, 3] = 255
        a[7:17, 7:17, :3] = 255
        shifted = a.copy()
        shifted[7:17, 7, :3] = 128
        shifted[7:17, 17, :3] = 128
        displaced = np.zeros_like(a)
        displaced[:, :, 3] = 255
        displaced[7:17, 12:22, :3] = 255
        small, _ = self.compare(a, shifted)
        large, _ = self.compare(a, displaced)
        self.assertGreater(small['mae'], 0)
        self.assertGreater(large['mae'], small['mae'])
        self.assertLess(large['ssim'], small['ssim'])

    def test_invalid_input(self):
        a = np.zeros((2, 2, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            self.compare(a, np.zeros((2, 3, 3), dtype=np.uint8))
        for threshold in (-1, 256, float('nan'), float('inf'), '1', True):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                self.compare(a, a, threshold)


if __name__ == '__main__':
    unittest.main()
