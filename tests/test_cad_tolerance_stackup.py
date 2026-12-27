import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cad_tolerance_stackup import analyze_1d


class LinearStackupTests(unittest.TestCase):
    def test_cancelling_nominals_preserve_offsets_and_inclusive_limits(self):
        for nominal, tolerance in ((100, 0.01), (1e16, 1)):
            with self.subTest(nominal=nominal):
                items = [dict(name='variable', nominal=nominal, sensitivity=1,
                              lower=-tolerance, upper=tolerance),
                         dict(name='fixed', nominal=nominal, sensitivity=-1,
                              lower=0, upper=0)]
                good = analyze_1d(items, min_gap=-tolerance, max_gap=tolerance)
                self.assertEqual((good['wc_min'], good['wc_max']), (-tolerance, tolerance))
                self.assertTrue(good['diagnostics']['worst_case_pass'])
                bad = analyze_1d(items, min_gap=0, max_gap=0)
                self.assertFalse(bad['diagnostics']['worst_case_pass'])

    def test_scaled_spread_and_unrepresentable_positive_spread(self):
        item = dict(name='x', nominal=0, sensitivity=1e300,
                    lower=-1e-300, upper=1e-300)
        result = analyze_1d([item], min_gap=0, max_gap=0, tolerance_sigma=1e100)
        self.assertAlmostEqual(result['rss_std'] / 1e-100, 1)
        self.assertEqual(result['reject_ppm'], 1_000_000)
        tiny = dict(item, sensitivity=1, lower=0, upper=5e-324)
        with self.assertRaises(ValueError):
            analyze_1d([tiny], min_gap=0, max_gap=0)
        result = analyze_1d([tiny], min_gap=0, max_gap=1, tolerance_sigma=0.5)
        self.assertEqual(result['rss_std'], 5e-324)

    def test_overflowing_gap_is_rejected(self):
        item = dict(name='x', nominal=1e308, sensitivity=1, lower=-1e308, upper=0)
        with self.assertRaises(ValueError):
            analyze_1d([item], min_gap=-1e308, max_gap=1.5e308, tolerance_sigma=0.5)

    def test_symmetric_gaussian_loop(self):
        result = analyze_1d([
            dict(name='a', nominal=10, sensitivity=1, lower=-0.3, upper=0.3),
            dict(name='b', nominal=5, sensitivity=-1, lower=-0.6, upper=0.6),
        ], min_gap=4, max_gap=6, cpk_target=1)
        self.assertAlmostEqual(result['wc_min'], 4.1, delta=1e-9)
        self.assertAlmostEqual(result['wc_max'], 5.9, delta=1e-9)
        self.assertAlmostEqual(result['rss_mean'], 5, delta=1e-9)
        self.assertAlmostEqual(result['rss_std'], math.sqrt(0.05), delta=1e-9)
        self.assertAlmostEqual(result['cpk'], 1 / (3 * math.sqrt(0.05)), delta=1e-9)
        self.assertAlmostEqual(result['reject_ppm'], math.erfc(1 / math.sqrt(0.1)) * 1e6, delta=1e-9)
        self.assertEqual([row['name'] for row in result['variance_shares']], ['b', 'a'])
        self.assertAlmostEqual(result['variance_shares'][0]['percent'], 80, delta=1e-9)
        self.assertTrue(result['diagnostics']['pass'])

    def test_asymmetric_reversal_and_cancelling_nominals(self):
        result = analyze_1d([
            dict(name='a', nominal=12, sensitivity=1, lower=-1, upper=2),
            dict(name='b', nominal=12, sensitivity=-2, lower=-3, upper=4),
        ], min_gap=-22, max_gap=-4)
        self.assertEqual(result['rss_mean'], -12)
        self.assertEqual(result['wc_min'], -21)
        self.assertEqual(result['wc_max'], -4)
        self.assertAlmostEqual(result['rss_std'], math.sqrt(0.5**2 + (7/3)**2))

    def test_impossible_limits(self):
        with self.assertRaises(ValueError):
            analyze_1d([], min_gap=2, max_gap=1)

    def test_deterministic_in_and_out_of_spec(self):
        items = [dict(name='fixed', nominal=2, sensitivity=1, lower=0, upper=0)]
        good = analyze_1d(items, min_gap=2, max_gap=2, cpk_target=1)
        self.assertEqual(good['reject_ppm'], 0)
        self.assertIsNone(good['cpk'])
        self.assertTrue(good['diagnostics']['pass'])
        self.assertEqual(good['variance_shares'][0]['percent'], 0)
        bad = analyze_1d(items, min_gap=3, max_gap=4, cpk_target=1)
        self.assertEqual(bad['reject_ppm'], 1_000_000)
        self.assertFalse(bad['diagnostics']['pass'])
        json.dumps([good, bad], allow_nan=False)

    def test_failure_diagnostics_and_validation(self):
        item = dict(name='x', nominal=0, sensitivity=1, lower=-3, upper=3)
        result = analyze_1d([item], min_gap=-1, max_gap=1, cpk_target=1)
        self.assertFalse(result['diagnostics']['worst_case_pass'])
        self.assertFalse(result['diagnostics']['cpk_pass'])
        with self.assertRaises(ValueError):
            analyze_1d([dict(item, lower=1)], min_gap=-1, max_gap=1)
        with self.assertRaises(ValueError):
            analyze_1d([dict(item, nominal=float('nan'))], min_gap=-1, max_gap=1)


if __name__ == '__main__':
    unittest.main()
