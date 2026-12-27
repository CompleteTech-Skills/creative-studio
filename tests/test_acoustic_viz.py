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


if __name__ == '__main__':
    unittest.main()
