import math
import random
from pathlib import Path
from statistics import linear_regression
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from acoustic_viz import analyze_impulse_response, analyze_octave_bands


class AcousticAnalysisTests(unittest.TestCase):
    def test_seeded_noise_octave_decay_matches_analytic_rt60(self):
        rate = 8000
        rt60 = 0.5
        rng = random.Random(2187)
        # Three seconds gives each octave ample decay beyond its T30 window.
        samples = [rng.uniform(-1.0, 1.0) * 10 ** (-3 * i / rate / rt60)
                   for i in range(3 * rate)]
        bands = analyze_octave_bands(samples, rate)['bands']
        for center in (250, 500, 1000, 2000):
            with self.subTest(center=center):
                self.assertAlmostEqual(bands[center]['t30'], rt60, delta=rt60 * 0.03)

    def test_octave_bands_separate_different_frequency_tails(self):
        rate = 8000
        duration = 3
        samples = []
        # Distinct octave-centered components have intentionally different
        # decay slopes. A broadband-only analysis cannot report both tails.
        for i in range(rate * duration):
            t = i / rate
            low = 10 ** (-3 * t / 0.35) * math.sin(2 * math.pi * 250 * t)
            high = 10 ** (-3 * t / 1.0) * math.sin(2 * math.pi * 2000 * t)
            samples.append(low + high)
        bands = analyze_octave_bands(samples, rate)['bands']
        self.assertAlmostEqual(bands[250]['t30'], 0.35, delta=0.35 * 0.12)
        self.assertAlmostEqual(bands[2000]['t30'], 1.0, delta=0.12)
        self.assertGreater(bands[2000]['t30'], bands[250]['t30'] * 2)

    def test_octave_silence_truncation_and_nyquist_reasons(self):
        silent = analyze_octave_bands([0.0] * 24000, 8000)['bands']
        for center in (125, 250, 500, 1000, 2000):
            with self.subTest(center=center):
                self.assertIsNone(silent[center]['t30'])
                self.assertTrue(silent[center]['reason'])
                self.assertFalse(silent[center]['available'])

        truncated = analyze_octave_bands([1.0] + [0.0] * 100, 8000)['bands']
        self.assertIsNone(truncated[125]['t30'])
        self.assertTrue(truncated[125]['reason'])
        self.assertFalse(truncated[125]['available'])

        low_rate = analyze_octave_bands([1.0] + [0.0] * 4000, 1000)['bands']
        self.assertIsNone(low_rate[500]['t30'])
        self.assertTrue(low_rate[500]['reason'])
        self.assertFalse(low_rate[500]['available'])
        self.assertIsNone(low_rate[1000]['t30'])

    def test_octave_tail_check_uses_real_filtered_recording_end(self):
        rate = 8000
        rng = random.Random(407)
        duration = 2 * rate
        samples = [1.0] + [rng.uniform(-1.0, 1.0) * 10 ** (-3 * i / rate / 0.5)
                           for i in range(1, duration)]
        # A short late burst keeps the recorded end loud while leaving the
        # earlier decay measurable. Filter alignment must not pad it away.
        samples[-80:] = [0.5 * rng.uniform(-1.0, 1.0) for _ in range(80)]
        band = analyze_octave_bands(samples, rate)['bands'][31.5]
        self.assertIsNone(band['t30'])
        self.assertFalse(band['available'])
        self.assertEqual(band['reason'], 'insufficient measurable decay')

    def test_octave_analysis_is_deterministic(self):
        rate = 4000
        rng = random.Random(881)
        samples = [rng.uniform(-1, 1) * 10 ** (-3 * i / rate / 0.4)
                   for i in range(2 * rate)]
        first = analyze_octave_bands(samples, rate)
        second = analyze_octave_bands(samples, rate)
        self.assertEqual(first, second)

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

    def test_fit_limits_are_inclusive_at_different_scales(self):
        for scale in (0.25, 1, 1e-200):
            with self.subTest(scale=scale):
                result = analyze_impulse_response([3 * scale, scale] + [0] * 100, 1000)
                self.assertAlmostEqual(result['edt'], 0.006)
        short = analyze_impulse_response([3, 1.000001] + [0] * 100, 1000)
        self.assertIsNone(short['edt'])

    def test_fit_uses_first_crossing_of_boundary_plateaus(self):
        # The first crossings are at 1 and 101 ms. Include the entire
        # -5 dB plateau, but only the first point of the lower plateau.
        upper = 10 ** -0.5
        for metric, bottom in (('t20', -25), ('t30', -35)):
            lower = 10 ** (bottom / 10)
            energies = [1 - upper] + [0] * 99 + [upper - lower, 0, 0, lower]
            fit = linear_regression(range(1, 102), [-5] * 100 + [bottom])
            expected = -60 / fit.slope / 1000  # milliseconds to seconds
            for scale in (1, 1e200, 1e-200):
                with self.subTest(metric=metric, scale=scale):
                    samples = [scale * math.sqrt(e) for e in energies]
                    result = analyze_impulse_response(samples + [0] * 100, 1000)
                    self.assertAlmostEqual(result[metric], expected)

    def test_fit_tail_cutoff_is_inclusive(self):
        for scale in (1, 1e200, 1e-200):
            with self.subTest(scale=scale):
                samples = [scale] + [scale * 0.1] * 10
                self.assertIsNotNone(analyze_impulse_response(samples, 1000)['edt'])
        loud = analyze_impulse_response([1] + [0.100001] * 10, 1000)
        self.assertIsNone(loud['edt'])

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
