"""ColorChecker calibration and published CIEDE2000 reference pairs."""
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import lookdev_spectral as color

WHITE = np.array([0.95047, 1.0, 1.08883])
RGB_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                    [0.2126729, 0.7151522, 0.0721750],
                    [0.0193339, 0.1191920, 0.9503041]])


def patches():
    rgb = np.random.default_rng(24).uniform(0.03, 0.9, (24, 3))
    rgb[18:] = np.linspace(0.1, 0.9, 6)[:, None]
    return rgb


class CalibrationTests(unittest.TestCase):
    def test_identity(self):
        rgb = patches()
        result = color.calibrate_colorchecker(rgb, rgb @ RGB_XYZ.T, reference_white=WHITE)
        np.testing.assert_allclose(result['matrix'], RGB_XYZ, atol=1e-12)
        self.assertLess(result['before_errors'].max(), 1e-9)
        self.assertLess(result['after_errors'].max(), 1e-9)

    def test_recoverable_channel_perturbation(self):
        rgb = patches()
        perturbation = np.array([[1.2, 0.08, 0.03], [0.02, 0.85, 0.04], [0.01, 0.07, 1.1]])
        measured = rgb @ perturbation.T
        result = color.calibrate_colorchecker(measured, rgb @ RGB_XYZ.T, reference_white=WHITE)
        np.testing.assert_allclose(measured @ result['matrix'].T, rgb @ RGB_XYZ.T, atol=1e-12)
        self.assertLess(result['after_errors'].mean(), result['before_errors'].mean() * 0.2)
        self.assertLess(result['after_errors'].mean(), 1.0)

    def test_bad_inputs(self):
        rgb = patches()
        xyz = rgb @ RGB_XYZ.T
        for a, b, white in [(rgb[:23], xyz, WHITE), (rgb, xyz[:23], WHITE),
                            (np.ones((24, 3)), xyz, WHITE),
                            (np.full((24, 3), np.nan), xyz, WHITE),
                            (rgb, np.full((24, 3), np.inf), WHITE),
                            (rgb, xyz, [1, 0, 1]), (rgb, xyz, [1, np.nan, 1])]:
            with self.subTest(a=a.shape, b=b.shape, white=white), self.assertRaises(ValueError):
                color.calibrate_colorchecker(a, b, reference_white=white)

    def test_xyz_white_scale_is_consistent(self):
        rgb = patches()
        xyz = rgb @ RGB_XYZ.T
        a = color.calibrate_colorchecker(rgb, xyz, reference_white=WHITE)
        b = color.calibrate_colorchecker(rgb, xyz * 100, reference_white=WHITE * 100,
                                         baseline_matrix=RGB_XYZ * 100)
        np.testing.assert_allclose(a['after_errors'], b['after_errors'], atol=1e-10)


class DifferenceTests(unittest.TestCase):
    def test_sharma_reference_pairs(self):
        # Sharma, Wu and Dalal (2005), CIEDE2000 supplemental test data.
        pairs = [([50, 2.6772, -79.7751], [50, 0, -82.7485], 2.0425),
                 ([50, 0, 0], [50, -1, 2], 2.3669),
                 ([50, 2.49, -0.001], [50, -2.49, 0.0009], 7.1792),
                 ([50, 2.49, -0.001], [50, -2.49, 0.0011], 7.2195)]
        for a, b, expected in pairs:
            with self.subTest(a=a, b=b):
                self.assertAlmostEqual(float(color.ciede2000(a, b)), expected, places=4)
                self.assertAlmostEqual(float(color.ciede2000(b, a)), expected, places=4)
        self.assertEqual(float(color.ciede2000([50, 0, 0], [50, 0, 0])), 0)


if __name__ == '__main__':
    unittest.main()
