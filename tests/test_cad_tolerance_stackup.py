import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cad_tolerance_stackup import analyze_1d


class LinearStackupTests(unittest.TestCase):
    def test_finite_capability_with_overflowing_z_scores(self):
        item = dict(name='x', nominal=0, sensitivity=1, lower=-1.5, upper=1.5)
        for low, high, sign in [(-1e308, 1e308, 1), (1e308, 1e308, -1)]:
            with self.subTest(low=low):
                result = analyze_1d([item], min_gap=low, max_gap=high)
                self.assertAlmostEqual(result['cpk'] / 1e307, sign * (20 / 3))
                self.assertEqual(result['reject_ppm'], 0 if sign > 0 else 1_000_000)

    def test_cpk_at_overflow_boundary(self):
        maximum = sys.float_info.max
        # Spreads 5/39 and 12/39 give exactly 1/3 RSS.
        items = [dict(name=name, nominal=0, sensitivity=1, lower=0, upper=width)
                 for name, width in [('a', 5), ('b', 12)]]
        for low in (-maximum, maximum):
            with self.subTest(low=low):
                result = analyze_1d(items, min_gap=low, max_gap=maximum,
                                    tolerance_sigma=19.5, cpk_target=maximum)
                self.assertEqual(result['cpk'], -low)
                self.assertEqual(result['diagnostics']['cpk_pass'], low < 0)

    def test_cpk_rounds_from_exact_variance(self):
        # RSS is 25/37.5 = 2/3, so Cpk is exactly half the signed gap.
        items = [dict(name=name, nominal=0, sensitivity=1, lower=0, upper=width)
                 for name, width in [('a', 7), ('b', 24)]]
        unit = math.ulp(0.0)
        for gap, expected in [(3 * unit, 2 * unit), (5 * unit, 2 * unit), (2, 1)]:
            for sign in (1, -1):
                with self.subTest(gap=gap, sign=sign):
                    result = analyze_1d(items, min_gap=-sign * gap, max_gap=gap,
                                        tolerance_sigma=18.75)
                    self.assertEqual(result['cpk'], sign * expected)
                    self.assertEqual(result['rss_std'], 2 / 3)

    def test_cpk_overflow_midpoint(self):
        # With RSS 1/6, Cpk is twice the integer gap. At the midpoint
        # rounding the normalized spread up can hide genuine overflow.
        items = [dict(name=name, nominal=0, sensitivity=1, lower=0, upper=width)
                 for name, width in [('a', 7), ('b', 24)]]
        midpoint = int(sys.float_info.max) + int(math.ulp(sys.float_info.max)) // 2
        gap = midpoint // 2
        with self.assertRaises(ValueError):
            analyze_1d(items, min_gap=-gap, max_gap=gap, tolerance_sigma=75)
        result = analyze_1d(items, min_gap=1-gap, max_gap=gap, tolerance_sigma=75)
        self.assertEqual(result['cpk'], sys.float_info.max)

    def test_rss_at_overflow_boundary(self):
        maximum = int(sys.float_info.max)
        midpoint = maximum + int(math.ulp(sys.float_info.max)) // 2
        for k in (maximum // 25, midpoint // 25, midpoint // 25 + 1):
            with self.subTest(k=k):
                items = [dict(name='a', nominal=0, sensitivity=1, lower=-7*k, upper=0),
                         dict(name='b', nominal=0, sensitivity=1, lower=0, upper=24*k)]
                limits = dict(min_gap=-7*k, max_gap=24*k, tolerance_sigma=0.5)
                if 25*k < midpoint:
                    self.assertEqual(analyze_1d(items, **limits)['rss_std'], sys.float_info.max)
                else:
                    with self.assertRaises(ValueError):
                        analyze_1d(items, **limits)

    def test_subnormal_gaussian_reject_ppm(self):
        item = dict(name='x', nominal=0, sensitivity=1, lower=-3, upper=3)
        # Reference from the normal density times the Mills ratio, expanded
        # through 19 inverse-square terms using 64-digit decimal arithmetic.
        expected = 5.947831208939308e-320
        for low, high, ppm in [(-38.6, 38.6, expected), (-40, 38.6, expected / 2),
                               (-38.6, 40, expected / 2)]:
            with self.subTest(low=low, high=high):
                result = analyze_1d([item], min_gap=low, max_gap=high)
                self.assertAlmostEqual(result['reject_ppm'], ppm, delta=math.ulp(0.0))

    def test_subnormal_rss_rounds_exact_variance(self):
        tiny = math.ulp(0.0)
        def item(name, sensitivity):
            return dict(name=name, nominal=0, sensitivity=sensitivity, lower=0, upper=tiny)
        for first, expected in [(math.nextafter(15, math.inf), 2),
                                (15, 2),
                                (math.nextafter(15, 0), 1)]:
            with self.subTest(first=first):
                result = analyze_1d([item('a', first), item('b', 36)],
                                    min_gap=-tiny, max_gap=tiny, tolerance_sigma=13)
                self.assertEqual(result['rss_std'], expected * tiny)
        # Exact 2.5 units rounds down to the even neighbor.
        result = analyze_1d([item('a', 3), item('b', 4)],
                            min_gap=-tiny, max_gap=tiny, tolerance_sigma=1)
        self.assertEqual(result['rss_std'], 2 * tiny)

    def test_adjacent_large_integer_dimensions_and_limits(self):
        limit = 2**53
        fixed = dict(name='fixed', nominal=limit + 1, sensitivity=1, lower=0, upper=0)
        result = analyze_1d([fixed], min_gap=limit, max_gap=limit, cpk_target=0)
        self.assertFalse(result['diagnostics']['worst_case_pass'])
        self.assertFalse(result['diagnostics']['cpk_pass'])
        self.assertEqual(result['reject_ppm'], 1_000_000)
        with self.assertRaises(ValueError):
            analyze_1d([], min_gap=limit + 1, max_gap=limit)

    def test_unequal_subnormal_spreads(self):
        tiny = math.ulp(0.0)
        items = [dict(name='a', nominal=0, sensitivity=1, lower=0, upper=tiny),
                 dict(name='b', nominal=0, sensitivity=1.25, lower=0, upper=tiny)]
        result = analyze_1d(items, min_gap=-tiny, max_gap=tiny,
                            tolerance_sigma=0.5, cpk_target=0.22)
        z = 4 / math.sqrt(41)
        self.assertAlmostEqual(result['cpk'], z / 3)
        self.assertFalse(result['diagnostics']['cpk_pass'])
        self.assertAlmostEqual(result['reject_ppm'], 1e6 * math.erfc(z / math.sqrt(2)))
        self.assertEqual(result['rss_std'], 2 * tiny)
        larger, smaller = result['variance_shares']
        self.assertEqual(larger['name'], 'b')
        self.assertAlmostEqual(larger['percent'], 2500 / 41)
        self.assertAlmostEqual(smaller['percent'], 1600 / 41)

    def test_subnormal_gap_from_product(self):
        tiny = math.ulp(0.0)
        item = dict(name='x', nominal=tiny, sensitivity=0.5, lower=-tiny, upper=tiny)
        result = analyze_1d([item], min_gap=0, max_gap=tiny, tolerance_sigma=0.5)
        self.assertAlmostEqual(result['cpk'], 1 / 6)
        self.assertAlmostEqual(result['reject_ppm'], 1e6 * math.erfc(0.5 / math.sqrt(2)))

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

    def test_cpk_inclusive_exact_threshold(self):
        item = dict(name='x', nominal=0, sensitivity=1, lower=-7, upper=7)
        good = analyze_1d([item], min_gap=-8.75, max_gap=8.75, cpk_target=1.25)
        self.assertTrue(good['diagnostics']['pass'])
        bad = analyze_1d([item], min_gap=-8.75, max_gap=8.75,
                         cpk_target=math.nextafter(1.25, math.inf))
        self.assertFalse(bad['diagnostics']['cpk_pass'])

    def test_exact_products_survive_cancellation(self):
        items = [dict(name='a', nominal=134217729, sensitivity=134217727,
                      lower=0, upper=0),
                 dict(name='b', nominal=18014398509481984, sensitivity=-1,
                      lower=0, upper=0)]
        result = analyze_1d(items, min_gap=0, max_gap=0, cpk_target=0)
        self.assertEqual((result['rss_mean'], result['wc_min'], result['wc_max']),
                         (-1, -1, -1))
        self.assertFalse(result['diagnostics']['pass'])
        self.assertFalse(result['diagnostics']['cpk_pass'])

    def test_bounds_compare_before_rounding(self):
        item = dict(name='x', nominal=1e16, sensitivity=1, lower=-1, upper=1)
        result = analyze_1d([item], min_gap=1e16, max_gap=1e16)
        self.assertFalse(result['diagnostics']['worst_case_pass'])
        self.assertFalse(result['diagnostics']['pass'])

    def test_subnormal_variance_shares(self):
        items = [dict(name=name, nominal=0, sensitivity=1, lower=0, upper=5e-324)
                 for name in ('a', 'b')]
        result = analyze_1d(items, min_gap=0, max_gap=1, tolerance_sigma=0.5)
        shares = [row['percent'] for row in result['variance_shares']]
        self.assertEqual(shares, [50, 50])
        self.assertEqual(sum(shares), 100)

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
