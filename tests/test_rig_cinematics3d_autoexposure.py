"""Deterministic shot-level exposure metering on bounded scene-linear frames."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_autoexposure import AutoExposure, measure_luminance
from cinematics3d_contracts import default_effect
from cinematics3d_exposure import apply_exposure
from rig_errors import RigError


class AutoExposureTests(unittest.TestCase):
    def frame(self, value, alpha=1.0):
        return np.array([[[value, value, value, alpha]]], dtype=np.float64)

    def meter(self, response=0.5):
        return AutoExposure(target_luminance=0.18, response_seconds=response,
                            min_stops=-4, max_stops=4)

    def test_dark_to_light_response_tracks_elapsed_time_at_two_rates(self):
        def run(step):
            meter = self.meter(response=0.4)
            meter.sample(0.0, self.frame(0.045))
            result = None
            for i in range(1, round(0.8 / step) + 1):
                result = meter.sample(i * step, self.frame(0.72))
            return result['applied_stops']

        slow_samples = run(0.1)
        fast_samples = run(0.025)
        self.assertAlmostEqual(slow_samples, fast_samples, places=10)
        self.assertLess(slow_samples, 0)
        self.assertGreater(slow_samples, -2)

    def test_single_frame_flash_does_not_leave_permanent_correction(self):
        meter = self.meter(response=0.5)
        meter.sample(0.0, self.frame(0.18))
        flash = meter.sample(0.1, self.frame(7.2))
        after = meter.sample(0.2, self.frame(0.18))
        self.assertLess(flash['applied_stops'], 0)
        self.assertLess(abs(after['applied_stops']), abs(flash['applied_stops']))
        self.assertAlmostEqual(after['requested_stops'], 0.0, places=12)

    def test_cut_resets_smoothing_to_new_scene_measurement(self):
        meter = self.meter(response=5.0)
        meter.sample(0.0, self.frame(0.18))
        meter.sample(1.0, self.frame(0.72))
        cut = meter.sample(1.0, self.frame(0.045), cut=True)
        self.assertAlmostEqual(cut['applied_stops'], 2.0, places=12)
        self.assertAlmostEqual(cut['requested_stops'], 2.0, places=12)

    def test_invisible_bright_rgb_is_excluded_and_partial_coverage_counts(self):
        pixels = np.array([[[0.18, 0.18, 0.18, 1.0],
                            [1000.0, 1000.0, 1000.0, 0.0],
                            [0.72, 0.72, 0.72, 0.5]]], dtype=np.float64)
        self.assertAlmostEqual(measure_luminance(pixels), 0.36, places=12)

    def test_black_and_empty_measurements_use_documented_fallback(self):
        meter = self.meter()
        black = meter.sample(0.0, self.frame(0.0))
        self.assertEqual(black['measured_luminance'], 0.0)
        self.assertTrue(np.isfinite(black['requested_stops']))
        self.assertLessEqual(black['requested_stops'], 4.0)
        empty = np.zeros((1, 1, 4), dtype=np.float64)
        result = meter.sample(0.1, empty)
        self.assertIsNone(result['measured_luminance'])
        self.assertEqual(result['requested_stops'], black['requested_stops'])

    def test_authored_key_is_preserved_without_automatic_second_correction(self):
        meter = self.meter()
        result = meter.sample(0.0, self.frame(0.045), keyed_stops=1.25)
        self.assertTrue(result['keyed'])
        self.assertEqual(result['requested_stops'], 1.25)
        self.assertEqual(result['applied_stops'], 1.25)
        following = meter.sample(0.1, self.frame(0.045))
        self.assertNotEqual(following['applied_stops'], 1.25)
        self.assertTrue(all(k in result for k in ('measured_luminance', 'requested_stops', 'applied_stops')))

    def test_applied_stops_reuse_exposure_effect_and_reach_target_gray(self):
        meter = self.meter(response=0.01)
        pixels = self.frame(0.045)
        result = meter.sample(0.0, pixels)
        effect = default_effect('exposure', 'auto-meter')
        effect['operation']['parameters']['stops'] = result['applied_stops']
        corrected = apply_exposure(pixels, effect)
        np.testing.assert_allclose(corrected[0, 0], [0.18, 0.18, 0.18, 1.0], atol=1e-12)

    def test_rejects_malformed_or_nonincreasing_sample_times(self):
        for bad in (float('nan'), float('inf'), True, '1', None):
            with self.subTest(time=bad), self.assertRaises(RigError):
                self.meter().sample(bad, self.frame(0.18))
        meter = self.meter()
        meter.sample(1.0, self.frame(0.18))
        for bad in (1.0, 0.9):
            with self.subTest(time=bad), self.assertRaises(RigError):
                meter.sample(bad, self.frame(0.18))


if __name__ == '__main__':
    unittest.main()
