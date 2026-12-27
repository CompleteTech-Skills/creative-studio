import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from acoustic_viz import analyze_impulse_response


class AcousticAnalysisTests(unittest.TestCase):
    def test_exponential_and_delayed_arrival(self):
        rate = 8000
        rt60 = 1.0
        samples = [0.0] * 137 + [10 ** (-3 * i / rate / rt60)
                                  for i in range(2 * rate)]
        result = analyze_impulse_response(samples, rate)
        self.assertEqual(result['direct_sample'], 137)
        for metric in ('edt', 't20', 't30'):
            self.assertAlmostEqual(result[metric], rt60, delta=0.03 * rt60)
        self.assertEqual(result['edc_db'][0], 0.0)

    def test_clarity_thresholds_are_relative_to_arrival(self):
        samples = [0.0] * 20 + [1.0] + [0.0] * 100
        samples[20 + 49] = 1.0
        samples[20 + 50] = 1.0
        samples[20 + 79] = 1.0
        samples[20 + 80] = 1.0
        result = analyze_impulse_response(samples, 1000)
        self.assertAlmostEqual(result['c50'], 10 * math.log10(2 / 3))
        self.assertAlmostEqual(result['c80'], 10 * math.log10(4))

    def test_silence_short_tail_and_zero_late_energy(self):
        result = analyze_impulse_response([0.0] * 100, 1000)
        self.assertIsNone(result['direct_sample'])
        for key in ('edt', 't20', 't30', 'c50', 'c80'):
            self.assertIsNone(result[key])
        short = analyze_impulse_response([10 ** (-3 * i / 1000) for i in range(150)], 1000)
        self.assertIsNone(short['t20'])
        self.assertIsNone(short['t30'])
        single = analyze_impulse_response([1.0] + [0.0] * 100, 1000)
        self.assertIsNone(single['t30'])
        self.assertEqual(single['c50'], math.inf)

    def test_invalid_inputs(self):
        for samples, rate in (([], 1000), ([1], 0), ([float('nan')], 1000), ([float('inf')], 1000)):
            with self.subTest(samples=samples, rate=rate), self.assertRaises(ValueError):
                analyze_impulse_response(samples, rate)

    def test_fit_requires_finite_levels_beyond_both_limits(self):
        result = analyze_impulse_response([1, 0.1, 0.1] + [0] * 100, 1000)
        self.assertIsNone(result['t20'])
        self.assertIsNone(result['t30'])

    def test_fit_interpolates_between_finite_levels(self):
        # The EDC crosses both T20 limits between samples; no sample is in
        # the fitting window. A finite tail still reaches below the window.
        result = analyze_impulse_response([1, 0.01, 0.0001] + [0] * 100, 1000)
        self.assertIsNotNone(result['t20'])
        self.assertIsNotNone(result['t30'])

    def test_tiny_positive_energy_has_finite_logarithms(self):
        tiny = 2.0 ** -537
        result = analyze_impulse_response([1, 1, 1, tiny], 1000)
        self.assertTrue(math.isfinite(result['edc_db'][-1]))
        result = analyze_impulse_response([1] + [0] * 79 + [tiny], 1000)
        for key in ('c50', 'c80'):
            self.assertTrue(math.isfinite(result[key]))
            self.assertAlmostEqual(result[key], -10 * math.log10(tiny ** 2))

    def test_energy_below_square_range_and_extreme_peak(self):
        for peak, tiny in ((1.0, 2.0 ** -538), (1e308, 5e-324)):
            with self.subTest(peak=peak, tiny=tiny):
                result = analyze_impulse_response([peak] + [0] * 79 + [tiny, tiny], 1000)
                one_sample_db = 20 * (math.log10(tiny) - math.log10(peak))
                self.assertAlmostEqual(result['edc_db'][-1], one_sample_db, places=9)
                self.assertAlmostEqual(result['edc_db'][-2], one_sample_db + 10 * math.log10(2), places=9)
                for key in ('c50', 'c80'):
                    self.assertAlmostEqual(result[key], -one_sample_db - 10 * math.log10(2), places=9)


if __name__ == '__main__':
    unittest.main()
