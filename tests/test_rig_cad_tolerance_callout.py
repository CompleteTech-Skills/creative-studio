import math
import sys
import unittest
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_tolerance_callout import render_inspection_svg

NS = {'s': 'http://www.w3.org/2000/svg'}


def make(**changes):
    args = dict(contributors=[('B & <B>', 20), ('A "A"', 20), ('C', 60)],
                worst_case=(-2, 5), mean=1, sigma=1, spec_limits=(-3, 9),
                cpk=1.0, cpk_threshold=1.33, unit='mm & in')
    args.update(changes)
    return render_inspection_svg(**args)


class InspectionSheetTests(unittest.TestCase):
    def test_rank_escaping_and_deterministic_ties(self):
        result = make()
        root = ET.fromstring(result)
        bars = root.findall('.//s:rect[@class="contribution"]', NS)
        self.assertEqual([b.get('data-name') for b in bars], ['C', 'A "A"', 'B & <B>'])
        self.assertEqual([float(b.get('data-percent')) for b in bars], [60, 20, 20])
        self.assertGreater(float(bars[0].get('width')), float(bars[1].get('width')))
        self.assertEqual(result, make(contributors=[('C', 60), ('A "A"', 20), ('B & <B>', 20)]))
        self.assertIn('mm & in', ''.join(root.itertext()))
        badge = root.find('.//*[@id="capability"]', NS)
        self.assertEqual(badge.get('data-status'), 'fail')
        self.assertIn('1.33', ''.join(badge.itertext()))

    def test_mixed_precision_capability(self):
        root = ET.fromstring(make(cpk=np.float32(1), cpk_threshold=1.00000004))
        badge = root.find('.//*[@id="capability"]')
        self.assertEqual(badge.get('data-status'), 'fail')
        self.assertIn('Cpk: 1.0 | threshold: 1.00000004 | FAIL', ''.join(badge.itertext()))
        with self.assertRaises(ValueError):
            make(cpk=np.float64(2**53), cpk_threshold=2**53 + 1)

    def test_mixed_precision_ordering(self):
        low, high = np.float32(1), 1.00000004
        root = ET.fromstring(make(spec_limits=(low, high), worst_case=(low, high)))
        self.assertIsNotNone(root.find('s:line[@id="worst-case"]', NS))
        with self.assertRaises(ValueError):
            make(worst_case=(high, low))

    def test_mixed_precision_contributors(self):
        root = ET.fromstring(make(contributors=[('A', np.float32(1)), ('B', 1.00000004)]))
        self.assertEqual([bar.get('data-name') for bar in root.findall('s:rect', NS)],
                         ['B', 'A'])

    def test_large_integer_dimensions_keep_exact_midpoint_and_labels(self):
        n = 10**16
        bounds = (n, n + 6)
        root = ET.fromstring(make(mean=n + 3, sigma=0, spec_limits=bounds,
                                  worst_case=bounds, unit='mm'))
        for marker in ('mean', 'zero-spread'):
            self.assertEqual(root.find(f'.//*[@id="{marker}"]').get('x1'), '450')
        self.assertIn(f'Mean: {n + 3} mm', list(root.itertext()))

    def test_unsigned_percentages_rank_full_bar_first(self):
        root = ET.fromstring(make(contributors=[('A', np.uint8(0)), ('B', np.uint8(100))]))
        bars = root.findall('s:rect', NS)
        self.assertEqual([(bar.get('data-name'), float(bar.get('width'))) for bar in bars],
                         [('B', 400), ('A', 0)])

    def test_normal_curve_preserves_small_offsets_at_large_mean(self):
        mean = 1e16
        for radius, sigma, endpoints in ((4, 0.25, (362.5, 537.5)), (2, 0.75, (100, 800))):
            with self.subTest(sigma=sigma):
                bounds = (mean - radius, mean + radius)
                root = ET.fromstring(make(mean=mean, sigma=sigma, spec_limits=bounds,
                                          worst_case=bounds))
                curve = root.find('.//*[@id="normal-curve"]')
                points = [tuple(map(float, pair.split(',')))
                          for pair in curve.get('points').split()]
                self.assertEqual((points[0][0], points[-1][0]), endpoints)
                self.assertEqual(min(points, key=lambda point: point[1])[0], 450)
                self.assertTrue(all(a[0] < b[0] for a, b in zip(points, points[1:])))

    def test_common_axis_on_asymmetric_bounds(self):
        root = ET.fromstring(make())
        def x(name):
            return float(root.find('.//*[@id="' + name + '"]', NS).get('x1'))
        # The domain is -3 to 9: the mean is one third of the axis.
        lo, hi = x('spec-lower'), x('spec-upper')
        self.assertAlmostEqual((x('mean') - lo) / (hi - lo), 1 / 3, places=5)
        interval = root.find('.//*[@id="worst-case"]', NS)
        self.assertAlmostEqual((float(interval.get('x1')) - lo) / (hi - lo), 1 / 12, places=5)
        self.assertAlmostEqual((float(interval.get('x2')) - lo) / (hi - lo), 8 / 12, places=5)
        self.assertIsNotNone(root.find('.//*[@id="normal-curve"]', NS))

    def test_zero_spread_does_not_invent_capability(self):
        root = ET.fromstring(make(sigma=0, cpk=None))
        self.assertIsNone(root.find('.//*[@id="normal-curve"]', NS))
        self.assertIsNotNone(root.find('.//*[@id="zero-spread"]', NS))
        badge = root.find('.//*[@id="capability"]', NS)
        self.assertEqual(badge.get('data-status'), 'unavailable')
        self.assertIn('unavailable', ''.join(badge.itertext()).lower())
        self.assertEqual(ET.fromstring(make(cpk=1.33)).find('.//*[@id="capability"]', NS).get('data-status'), 'pass')

    def test_marker_labels_have_separate_legend_rows(self):
        for mean in (9, 9.001, 11, 10.999):
            with self.subTest(mean=mean):
                root = ET.fromstring(make(spec_limits=(9, 11), mean=mean,
                                          sigma=0.1, worst_case=(8, 12)))
                labels = [node for node in root.findall('.//s:text', NS)
                          if node.text and node.text.startswith(('LSL:', 'USL:', 'Mean:'))]
                self.assertEqual(len(labels), 3)
                self.assertEqual(len({node.get('y') for node in labels}), 3)
                lower = root.find('.//*[@id="spec-lower"]', NS)
                upper = root.find('.//*[@id="spec-upper"]', NS)
                marker = root.find('.//*[@id="mean"]', NS)
                self.assertAlmostEqual(float(marker.get('x1')),
                                       275 + (mean - 9) * 175, places=3)
                self.assertEqual(float(lower.get('x1')), 275)
                self.assertEqual(float(upper.get('x1')), 625)

    def test_badge_distinguishes_close_unequal_values(self):
        for cpk, threshold, status in ((1.329999999, 1.33, 'FAIL'),
                                       (1.330000001, 1.33, 'PASS')):
            with self.subTest(cpk=cpk):
                root = ET.fromstring(make(cpk=cpk, cpk_threshold=threshold))
                badge = root.find('.//*[@id="capability"]', NS)
                self.assertIn(f'Cpk: {cpk} | threshold: {threshold} | {status}',
                              ''.join(badge.itertext()))

    def test_rejects_capability_values_that_round_to_the_same_float(self):
        below = Fraction(10**17 - 1, 10**17)
        for cpk, threshold in ((below, 1), (1, below), (2**53, 2**53 + 1)):
            with self.subTest(cpk=cpk), self.assertRaises(ValueError):
                make(cpk=cpk, cpk_threshold=threshold)

    def test_exact_bounds_and_spread_survive_rounding(self):
        tiny = Fraction(1, 10**400)
        above = Fraction(10**19 + 1, 10**17)
        for case in (dict(contributors=[('x', above)]),
                     dict(contributors=[('x', -tiny)]),
                     dict(sigma=-tiny), dict(sigma=tiny), dict(cpk_threshold=-tiny),
                     dict(worst_case=(above, 100)), dict(worst_case=(100, above)),
                     dict(mean=above, spec_limits=(0, 100))):
            with self.subTest(case=case), self.assertRaises(ValueError):
                make(**case)

    def test_fractional_contributors_rank_before_rounding(self):
        higher = 50 + Fraction(1, 10**17)
        root = ET.fromstring(make(contributors=[('A', 50), ('B', higher)],
                                  cpk=Fraction(1, 3), cpk_threshold=Fraction(1, 3)))
        self.assertEqual([bar.get('data-name') for bar in root.findall('s:rect', NS)],
                         ['B', 'A'])
        self.assertEqual(root.find('.//*[@id="capability"]').get('data-status'), 'pass')

    def test_narrow_dimensions_have_distinct_visible_labels(self):
        root = ET.fromstring(make(spec_limits=(1000, 1000.00004),
                                  mean=1000.00002, sigma=0.000002,
                                  worst_case=(1000.00001, 1000.00003), unit='mm'))
        labels = [node.text for node in root.findall('.//s:text', NS)]
        for expected in ('LSL: 1000.0 mm', 'USL: 1000.00004 mm',
                         'Mean: 1000.00002 mm',
                         'Worst case: 1000.00001 to 1000.00003 mm'):
            self.assertIn(expected, labels)

    def test_coincident_worst_case_is_visible_behind_zero_spread(self):
        root = ET.fromstring(make(spec_limits=(9, 11), mean=10, sigma=0,
                                  worst_case=(10, 10)))
        point = root.find('.//s:circle[@id="worst-case"]', NS)
        self.assertIsNotNone(point)
        spread = root.find('.//*[@id="zero-spread"]', NS)
        self.assertEqual(float(point.get('cx')), float(spread.get('x1')))
        self.assertGreater(2 * float(point.get('r')), float(spread.get('stroke-width')))
        self.assertEqual(point.get('fill'), '#df8b22')
        self.assertLess(list(root).index(point), list(root).index(spread))

    def test_short_worst_case_remains_visible_across_zero_spread(self):
        root = ET.fromstring(make(spec_limits=(9, 11), mean=10, sigma=0,
                                  worst_case=(9.999, 10.001)))
        interval = root.find('.//s:line[@id="worst-case"]', NS)
        spread = root.find('.//*[@id="zero-spread"]', NS)
        self.assertAlmostEqual(float(interval.get('x1')), 449.65)
        self.assertAlmostEqual(float(interval.get('x2')), 450.35)
        self.assertEqual(interval.get('stroke-linecap'), 'round')
        self.assertGreater(float(interval.get('stroke-width')),
                           float(spread.get('stroke-width')))

    def test_long_contributor_names_fit_before_bars_and_above_plot(self):
        prefix = 'Main assembly / rear bearing housing / mounting face '
        names = [prefix + 'A', prefix + 'B', 'W' * 65]
        root = ET.fromstring(make(contributors=[(name, 50) for name in names]))
        bars = root.findall('s:rect', NS)
        texts = root.findall('s:text', NS)
        title = next(node for node in texts if node.text.startswith('Dimensional'))
        boundaries = [int(bar.get('y')) for bar in bars] + [int(title.get('y'))]
        for index, name in enumerate(names):
            start, end = boundaries[index:index+2]
            lines = [node for node in texts if node.get('x') == '30'
                     and start <= int(node.get('y')) < end]
            self.assertGreater(len(lines), 1)
            self.assertEqual(''.join(node.text for node in lines).replace(' ', ''),
                             name.replace(' ', ''))
            previous = start
            for line in lines:
                size = int(line.get('font-size'))
                self.assertLessEqual(int(line.get('x')) + size * len(line.text),
                                     int(bars[index].get('x')))
                self.assertGreaterEqual(int(line.get('y')) - previous, size)
                previous = int(line.get('y'))
            self.assertGreaterEqual(end - previous, 15)
        height = int(root.get('viewBox').split()[-1])
        badge = root.find('.//s:g[@id="capability"]/s:text', NS)
        self.assertGreater(int(badge.get('y')), boundaries[-1] + 248)
        self.assertLess(int(badge.get('y')), height)

    def test_long_dimensional_labels_fit_and_move_following_rows(self):
        tiny = Fraction(1, 10**100)
        baseline_height = int(ET.fromstring(make()).get('viewBox').split()[-1])
        for limits, mean, sigma, unit in (
            ((0, 1), 0.5, 0.1, 'mm'),
            ((-tiny, 4 * tiny), 3 * tiny, 0, 'W' * 90 + ' & mm'),
        ):
            with self.subTest(sigma=sigma):
                root = ET.fromstring(make(spec_limits=limits, mean=mean, sigma=sigma,
                                          worst_case=(tiny, 2 * tiny), unit=unit))
                _, _, width, height = map(int, root.get('viewBox').split())
                previous = int(root.find('.//*[@id="mean"]').get('y2'))
                lines = []
                for node in root.findall('.//s:text', NS):
                    y = int(node.get('y'))
                    if node.get('x') != '100' and not node.text.startswith('Cpk:'):
                        continue
                    size = int(node.get('font-size'))
                    self.assertLessEqual(int(node.get('x')) + size * len(node.text), width)
                    self.assertGreaterEqual(y - previous, size)
                    previous = y
                    lines.append(node.text)
                self.assertTrue(lines.pop().startswith('Cpk:'))
                if not sigma:
                    self.assertEqual(lines.pop(), 'Zero spread (normal curve undefined)')
                expected = (f'LSL: {limits[0]} {unit}USL: {limits[1]} {unit}'
                            f'Mean: {mean} {unit}Worst case: {tiny} to {2 * tiny} {unit}')
                self.assertEqual(''.join(lines), expected)
                self.assertGreater(height, baseline_height)
                self.assertLess(previous, height)

    def test_invalid_inputs(self):
        cases = [dict(mean=math.nan), dict(sigma=math.inf), dict(sigma=-1),
                 dict(cpk=math.nan), dict(cpk_threshold=-1), dict(spec_limits=(2, 2)),
                 dict(worst_case=(2, 1)), dict(contributors=[('x', -1)]),
                 dict(contributors=[('x', math.inf)]), dict(contributors=[('x', 101)]),
                 dict(mean=True), dict(unit='bad\x00unit')]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                make(**case)


if __name__ == '__main__':
    unittest.main()
