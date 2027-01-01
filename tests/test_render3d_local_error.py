"""Small-array coverage for the bounded local Render3D error metric."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from render3d_local_error import max_local_rgba_rmse


def direct_oracle(reference, candidate, window_size):
    """Deliberately simple exhaustive oracle for tiny arrays."""
    delta = np.asarray(reference, dtype=np.float64) - np.asarray(candidate, dtype=np.float64)
    height, width, _ = delta.shape
    if window_size > min(height, width):
        window_height, window_width = height, width
    else:
        window_height = window_width = window_size
    best = (-1.0, None)
    for row in range(height - window_height + 1):
        for column in range(width - window_width + 1):
            patch = delta[row:row + window_height, column:column + window_width]
            value = float(np.sqrt(np.mean(patch * patch)))
            if value > best[0]:
                best = (value, (row, column))
    return best


class LocalRGBAError(unittest.TestCase):
    def test_docstring_describes_full_frame_fallback(self):
        documentation = max_local_rgba_rmse.__doc__
        self.assertIn('use the whole image as one region', documentation)
        self.assertIn('that region may be rectangular', documentation)

    def compare_with_oracle(self, reference, candidate, window_size):
        result = max_local_rgba_rmse(reference, candidate, window_size=window_size)
        expected_rmse, expected_location = direct_oracle(reference, candidate, window_size)
        self.assertAlmostEqual(result.rmse, expected_rmse, places=14)
        self.assertEqual(result.location, expected_location)

    def test_matches_direct_oracle_for_small_arrays(self):
        rng = np.random.default_rng(781)
        for height, width, side in ((1, 1, 3), (3, 5, 2), (5, 4, 4), (6, 7, 3)):
            reference = rng.random((height, width, 4))
            candidate = rng.random((height, width, 4))
            with self.subTest(shape=(height, width), window=side):
                self.compare_with_oracle(reference, candidate, side)

    def test_identical_images_have_zero_error_and_first_location(self):
        pixels = np.full((6, 8, 4), 0.5)
        result = max_local_rgba_rmse(pixels, pixels.copy(), window_size=3)
        self.assertEqual(result.rmse, 0.0)
        self.assertEqual(result.location, (0, 0))

    def test_one_noisy_pixel_is_measured_by_its_worst_window(self):
        reference = np.full((5, 6, 4), 0.5)
        candidate = reference.copy()
        candidate[3, 4, 0] = 0.75
        self.compare_with_oracle(reference, candidate, 2)

    def test_magenta_square_at_each_corner_and_across_window_boundary(self):
        height = width = 12
        side = 3
        reference = np.full((height, width, 4), 0.5)
        # The alpha channel is held fixed so this is a magenta color defect.
        reference[..., 3] = 1.0
        square = np.array([1.0, 0.0, 1.0, 1.0])
        positions = ((0, 0), (0, width - side),
                     (height - side, 0), (height - side, width - side),
                     (2, 2))
        for row, column in positions:
            candidate = reference.copy()
            candidate[row:row + side, column:column + side] = square
            with self.subTest(position=(row, column)):
                self.compare_with_oracle(reference, candidate, side)
                result = max_local_rgba_rmse(reference, candidate, window_size=side)
                self.assertGreater(result.rmse, 0.4)

    def test_final_row_and_column_are_covered(self):
        reference = np.full((7, 9, 4), 0.25)
        candidate = reference.copy()
        candidate[6, 8, :] = 1.0
        self.compare_with_oracle(reference, candidate, 3)

    def test_image_smaller_than_window_uses_one_full_image_region(self):
        reference = np.zeros((2, 3, 4))
        candidate = reference.copy()
        candidate[0, 2, 0] = 1.0
        result = max_local_rgba_rmse(reference, candidate, window_size=8)
        self.assertAlmostEqual(result.rmse, np.sqrt(1.0 / 24.0))
        self.assertEqual(result.location, (0, 0))

    def test_equal_maxima_choose_first_row_major_location(self):
        reference = np.zeros((4, 6, 4))
        candidate = reference.copy()
        candidate[0, 0, 0] = 1.0
        candidate[0, 5, 0] = 1.0
        result = max_local_rgba_rmse(reference, candidate, window_size=1)
        self.assertEqual(result.location, (0, 0))

    def test_bit_identical_non_integer_windows_choose_first_location(self):
        reference = np.zeros((1, 6, 4))
        candidate = reference.copy()
        candidate[0, :, 0] = [0.1, 0.7, 0.1, 0.0, 0.7, 0.7]
        result = max_local_rgba_rmse(reference, candidate, window_size=1)
        self.assertEqual(result.location, (0, 1))
        self.assertAlmostEqual(result.rmse, np.sqrt(0.49 / 4), places=15)

    def test_rejects_invalid_shapes_values_and_window_sizes(self):
        valid = np.zeros((2, 3, 4))
        invalid_cases = (
            (valid, np.zeros((2, 3, 3)), 2),
            (np.zeros((0, 2, 4)), np.zeros((0, 2, 4)), 2),
            (valid, np.zeros((3, 2, 4)), 2),
            (np.full((2, 3, 4), np.nan), valid, 2),
            (np.full((2, 3, 4), 1.1), valid, 2),
        )
        for reference, candidate, side in invalid_cases:
            with self.subTest(shape=np.shape(reference)):
                with self.assertRaises(ValueError):
                    max_local_rgba_rmse(reference, candidate, window_size=side)
        for side in (0, -1, 1.5, True):
            with self.subTest(window_size=side):
                with self.assertRaises(ValueError):
                    max_local_rgba_rmse(valid, valid, window_size=side)


if __name__ == '__main__':
    unittest.main()
