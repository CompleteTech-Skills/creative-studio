"""Offline scene-linear RGBA directional glare behavior."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect
from cinematics3d_glare import MAX_FILTER_SAMPLES, MAX_PIXELS, RAY_RADIUS, apply_effect


def effect(**params):
    doc = default_effect('glare', 'glare')
    doc['operation']['parameters'].update(params)
    return doc


def frame(height=17, width=17, alpha=1):
    result = np.zeros((height, width, 4), dtype=np.float64)
    result[..., 3] = alpha
    return result


class GlareTests(unittest.TestCase):
    def test_isolated_emitter_has_streak_count_directional_peaks(self):
        image = frame()
        image[8, 8, :3] = 9
        two = apply_effect(image, effect(threshold=1, streaks=2), alpha='straight')
        four = apply_effect(image, effect(threshold=1, streaks=4), alpha='straight')

        # Two streaks have cardinal-axis peaks. Four adds diagonal peaks;
        # all rays are deterministic and symmetric about the emitter.
        self.assertGreater(two[8, 9, 0], 0)
        self.assertAlmostEqual(two[8, 9, 0], two[9, 8, 0])
        self.assertAlmostEqual(two[8, 9, 0], two[8, 7, 0])
        self.assertAlmostEqual(two[8, 9, 0], two[7, 8, 0])
        self.assertEqual(two[7, 7, 0], 0)
        self.assertGreater(four[7, 7, 0], 0)
        self.assertAlmostEqual(four[7, 7, 0], four[9, 9, 0])
        self.assertAlmostEqual(four[7, 7, 0], four[7, 9, 0])
        np.testing.assert_array_equal(two[..., 3], image[..., 3])
        np.testing.assert_array_equal(four[..., 3], image[..., 3])
        np.testing.assert_array_equal(image[8, 8, :3], [9, 9, 9])

    def test_below_threshold_has_no_light_and_bypass_is_independent(self):
        image = frame(5, 7)
        image[2, 3, :3] = .75
        result = apply_effect(image, effect(threshold=1), alpha='straight')
        np.testing.assert_array_equal(result, image)
        self.assertFalse(np.shares_memory(result, image))

        disabled = effect(threshold=1)
        disabled['enabled'] = False
        bypass = apply_effect(image, disabled, alpha='straight')
        np.testing.assert_array_equal(bypass, image)
        self.assertFalse(np.shares_memory(bypass, image))

    def test_transparent_emitter_and_destinations_receive_no_visible_halo(self):
        image = frame(9, 9, alpha=0)
        image[4, 4, :3] = 12  # hidden RGB must not become a light source
        result = apply_effect(image, effect(threshold=1, streaks=8), alpha='straight')
        np.testing.assert_array_equal(result, image)

    def test_edge_impulse_uses_zero_outside_frame_without_wrap(self):
        image = frame(9, 9)
        image[0, 0, :3] = 9
        result = apply_effect(image, effect(threshold=1, streaks=4), alpha='straight')
        self.assertGreater(result[0, 1, 0], 0)
        self.assertGreater(result[1, 0, 0], 0)
        self.assertEqual(result[-1, -1, 0], 0)
        self.assertEqual(result[-1, 0, 0], 0)
        self.assertEqual(result[0, -1, 0], 0)
        np.testing.assert_array_equal(result[..., 3], image[..., 3])

    def test_straight_and_premultiplied_equivalent_frames(self):
        straight = frame(11, 11, alpha=.4)
        straight[5, 5] = [8, 4, 2, .4]
        premultiplied = straight.copy()
        premultiplied[..., :3] *= premultiplied[..., 3:4]
        a = apply_effect(straight, effect(threshold=1, streaks=8), alpha='straight')
        b = apply_effect(premultiplied, effect(threshold=1, streaks=8), alpha='premultiplied')
        np.testing.assert_allclose(a[..., :3] * a[..., 3:4], b[..., :3], rtol=1e-13, atol=1e-15)
        np.testing.assert_array_equal(a[..., 3], straight[..., 3])
        np.testing.assert_array_equal(b[..., 3], premultiplied[..., 3])

    def test_signed_values_and_highlights_above_one_are_preserved(self):
        image = frame(7, 7)
        image[3, 3, :3] = [10, 4, -2]
        image[3, 2, 0] = -3
        result = apply_effect(image, effect(threshold=1, streaks=4), alpha='straight')
        self.assertGreater(result[3, 3, 0], 10)
        self.assertLess(result[3, 3, 2], 0)
        self.assertLess(result[3, 2, 0], 0)
        np.testing.assert_array_equal(result[..., 3], image[..., 3])

    def test_hd_frame_and_work_budget_boundaries_match_kernel_taps(self):
        image = np.zeros((720, 1280, 4), dtype=np.float32)
        image[..., 3] = 1.0
        image[360, 640, :3] = 9.0
        result = apply_effect(image, default_effect('glare', 'glare'), alpha='straight')
        self.assertEqual(result.shape, (720, 1280, 4))
        self.assertAlmostEqual(result[360, 641, 0], 8.0 / (1 + 2 * RAY_RADIUS * 4))
        np.testing.assert_array_equal(result[..., 3], image[..., 3])

        # MAX_PIXELS is reachable at 2 streaks without exceeding the work budget.
        bypass_two = effect(threshold=1, streaks=2)
        bypass_two['enabled'] = False
        max_pixel_frame = np.zeros((1, MAX_PIXELS, 4), dtype=np.float32)
        max_pixel_frame[..., 3] = 1.0
        max_pixel_out = apply_effect(max_pixel_frame, bypass_two, alpha='straight')
        self.assertEqual(max_pixel_out.shape, (1, MAX_PIXELS, 4))

        # Exact boundary at max streak count (16) uses 1 + 2 * RAY_RADIUS * streaks taps per pixel.
        taps_per_pixel = 1 + 2 * RAY_RADIUS * 16
        max_width = MAX_FILTER_SAMPLES // taps_per_pixel
        bypass_max = effect(threshold=1, streaks=16)
        bypass_max['enabled'] = False
        at_limit = np.zeros((1, max_width, 4), dtype=np.float32)
        at_limit[..., 3] = 1.0
        self.assertEqual(apply_effect(at_limit, bypass_max, alpha='straight').shape, (1, max_width, 4))
        over_limit = np.zeros((1, max_width + 1, 4), dtype=np.float32)
        over_limit[..., 3] = 1.0
        with self.assertRaisesRegex(ValueError, 'work budget'):
            apply_effect(over_limit, bypass_max, alpha='straight')

    def test_large_sampling_request_fails_before_filter_allocation(self):
        image = frame(1000, 1000)
        # A legal max streak count on a large frame exceeds the bounded work
        # budget and must produce a stable ValueError before allocating kernels.
        with self.assertRaisesRegex(ValueError, 'work budget|sampling|filter'):
            apply_effect(image, effect(threshold=1, streaks=16), alpha='straight')


if __name__ == '__main__':
    unittest.main()
