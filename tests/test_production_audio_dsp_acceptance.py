"""Hand-calculated offline acceptance checks for sample-domain audio reports."""
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from production_audio_dsp import measure, process


class ProductionAudioDSPAcceptanceTests(unittest.TestCase):
    def test_constant_impulse_signs_and_unequal_stereo_levels(self):
        # Peak is 1/2; the four-sample RMS is sqrt((1/4 + 0 + 1/4 + 0)/4).
        constant = [0.5, -0.5, 0.5, -0.5]
        mono = measure(constant, 48000)
        self.assertAlmostEqual(mono['peak_dbfs'], 20 * math.log10(0.5), places=12)
        self.assertAlmostEqual(mono['rms_dbfs'], 20 * math.log10(0.5), places=12)

        # Stereo averages both channels' energy across four samples: (1 + 1/4)/4.
        stereo = [(1.0, 0.0), (0.0, -0.5)]
        levels = measure(stereo, 48000)
        self.assertAlmostEqual(levels['peak_dbfs'], 0.0, places=12)
        self.assertAlmostEqual(levels['rms_dbfs'], 20 * math.log10(math.sqrt(1.25 / 4)), places=12)

        impulse = [(0.0, 0.0), (-0.75, 0.0), (0.0, 0.0), (0.0, 0.25)]
        impulse_levels = measure(impulse, 48000)
        self.assertAlmostEqual(impulse_levels['peak_dbfs'], 20 * math.log10(0.75), places=12)
        self.assertAlmostEqual(impulse_levels['rms_dbfs'], 20 * math.log10(math.sqrt((0.75**2 + 0.25**2) / 8)), places=12)
        silence = measure([(0.0, 0.0)] * 4, 48000)
        self.assertEqual(silence, {'peak_dbfs': None, 'rms_dbfs': None, 'lufs_approx': None})

    def test_channel_swap_and_mono_duplication_preserve_expected_metrics(self):
        stereo = [(0.75, -0.25), (-0.5, 0.125), (0.0, 0.25), (-0.125, 0.0)]
        swapped = [(right, left) for left, right in stereo]
        levels = measure(stereo, 48000)
        swapped_levels = measure(swapped, 48000)
        for key in ('peak_dbfs', 'rms_dbfs', 'lufs_approx'):
            self.assertAlmostEqual(levels[key], swapped_levels[key], places=12)

        mono = [0.25, -0.5, 0.125, 0.0, -0.25, 0.5]
        duplicated = [(value, value) for value in mono]
        mono_levels = measure(mono, 48000)
        stereo_levels = measure(duplicated, 48000)
        self.assertAlmostEqual(mono_levels['rms_dbfs'], stereo_levels['rms_dbfs'], places=12)
        self.assertAlmostEqual(stereo_levels['lufs_approx'] - mono_levels['lufs_approx'], 10 * math.log10(2), places=3)

    def test_disabled_process_is_exact_and_report_is_json_safe(self):
        samples = [(0.5, -0.25), (-0.125, 0.0)]
        result, report = process(samples, 48000, enabled=False)
        self.assertEqual(result, samples)
        self.assertIs(report['enabled'], False)
        self.assertEqual(report['before'], report['after'])
        self.assertTrue(math.isfinite(report['gain_db']))
        json.dumps(report, allow_nan=False)

    def test_sample_rate_inclusive_boundaries(self):
        for rate in (8000, 192000):
            with self.subTest(rate=rate):
                self.assertIsNotNone(measure([0.5, -0.5], rate)['rms_dbfs'])
        for rate in (7999, 192001):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                measure([0.5, -0.5], rate)


if __name__ == '__main__':
    unittest.main()
