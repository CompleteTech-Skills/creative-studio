import math
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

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
