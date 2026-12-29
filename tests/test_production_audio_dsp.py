"""Offline checks for the opt-in floating-point mix processor."""
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from production_audio_dsp import measure, process


class AudioDSPTests(unittest.TestCase):
    def test_sine_levels(self):
        samples = [0.5 * math.sin(2 * math.pi * 1000 * i / 48000) for i in range(48000)]
        levels = measure(samples, 48000)
        self.assertAlmostEqual(levels['peak_dbfs'], 20 * math.log10(.5), places=6)
        self.assertAlmostEqual(levels['rms_dbfs'], 20 * math.log10(.5 / math.sqrt(2)), places=6)
        self.assertAlmostEqual(levels['lufs_approx'], -9.03, delta=.05)

    def test_overlapping_stereo_and_length(self):
        mix = [(1.8 * math.sin(2 * math.pi * 440 * i / 48000),
                .9 * math.sin(2 * math.pi * 440 * i / 48000)) for i in range(4800)]
        output, report = process(mix, 48000, enabled=True, target_lufs=-8, ceiling_dbfs=-1)
        self.assertEqual(len(output), len(mix))
        self.assertLessEqual(max(abs(v) for frame in output for v in frame), 10 ** (-1 / 20) + 1e-12)
        for original, frame in zip(mix, output):
            if abs(original[0]) > 1e-6:
                self.assertAlmostEqual(frame[1] / frame[0], .5, places=10)
        self.assertTrue(report['enabled'])

    def test_bypass_and_silence(self):
        mix = [(2.0, -1.0), (0.0, 0.0)]
        output, report = process(mix, 48000)
        self.assertEqual(output, mix)
        self.assertFalse(report['enabled'])
        output, report = process([0.0] * 100, 48000, enabled=True)
        self.assertEqual(output, [0.0] * 100)
        json.dumps(report, allow_nan=False)
        self.assertIsNone(report['before']['lufs_approx'])
        self.assertIsNone(report['after']['peak_dbfs'])

    def test_invalid_parameters(self):
        for options in ({'target_lufs': float('nan')}, {'target_lufs': 1},
                        {'ceiling_dbfs': float('inf')}, {'ceiling_dbfs': 1},
                        {'target_lufs': -1000}, {'ceiling_dbfs': -1000}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                process([.1], 48000, enabled=True, **options)
        for samples, rate in (([float('nan')], 48000), ([(.1, .2), (.1,)], 48000), ([.1], 0)):
            with self.subTest(samples=samples, rate=rate), self.assertRaises(ValueError):
                measure(samples, rate)


if __name__ == '__main__':
    unittest.main()
