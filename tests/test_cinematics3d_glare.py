"""Offline scene-linear RGBA directional glare behavior."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import default_effect
from cinematics3d_glare import apply_effect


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

    def test_large_sampling_request_fails_before_filter_allocation(self):
        image = frame(1000, 1000)
        # A legal max streak count on a large frame exceeds the bounded work
        # budget and must produce a stable ValueError before allocating kernels.
        with self.assertRaisesRegex(ValueError, 'work budget|sampling|filter'):
            apply_effect(image, effect(threshold=1, streaks=16), alpha='straight')


if __name__ == '__main__':
    unittest.main()
