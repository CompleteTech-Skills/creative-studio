"""Boundary sampling keeps corners and pairs the contract's corresponding edges."""
import math
import unittest

from test_cloth_pattern_contracts import SQUARE, panel, pattern, seam, validate_contract
from cloth_pattern_seams import sample_boundaries


def make_panel(name, points=SQUARE, target=.3, darts=(), cutouts=()):
    value = panel(name, points)
    value.update(triangle_target_edge_m=target, darts=list(darts), cutouts=list(cutouts))
    return value


class BoundaryTests(unittest.TestCase):
    def run_sample(self, value):
        validate_contract(value)
        return sample_boundaries(value)

    def test_wrapping_reversed_seam_and_sizes(self):
        value = pattern(make_panel('a', target=.3), make_panel('b', target=.18),
                        seams=[seam('join', 'a', 3, 'b', 3, count=2, flip=True)])
        result = self.run_sample(value)
        group = result['stitches'][0]
        self.assertEqual(len(group['pairs']), 13)
        pa, pb = result['panels']['a'], result['panels']['b']
        for ((a, ia), (b, ib), rest) in group['pairs']:
            self.assertEqual((a, b, rest), ('a', 'b', 0.0))
            self.assertIsInstance(pa['vertices'][ia], tuple)
            self.assertIsInstance(pb['vertices'][ib], tuple)
        # Each original corner appears once and the contour has no repeated closing point.
        contour = pa['contours'][0]['indices']
        self.assertEqual(len(contour), len(set(contour)))
        for point in SQUARE:
            self.assertIn(tuple(point), pa['vertices'])
        # Partner edges are traversed monotonically and at the same fraction.
        for edge in group['edges']:
            self.assertEqual(len(edge['a']), len(edge['b']))
            for j, (ia, ib) in enumerate(zip(edge['a'], edge['b'])):
                self.assertAlmostEqual(math.dist(pa['vertices'][edge['a'][0]], pa['vertices'][ia]), j / 6)
                self.assertAlmostEqual(math.dist(pb['vertices'][edge['b'][0]], pb['vertices'][ib]), j / 6)
        self.assertEqual(group['edges'][0]['a'][-1], group['edges'][1]['a'][0])

    def test_dart_cutout_and_equal_position_error(self):
        dart = dict(id='dart', contour_m=[[.3, .2], [.4, .5], [.3, .8], [.2, .5]])
        hole = dict(id='hole', contour_m=[[.6, .2], [.8, .2], [.8, .4], [.6, .4]])
        result = self.run_sample(pattern(make_panel('a', target=.1, darts=[dart], cutouts=[hole])))
        p = result['panels']['a']
        self.assertEqual([c['kind'] for c in p['contours']], ['outer', 'cutout', 'dart'])
        group = result['stitches'][0]
        self.assertEqual(group['kind'], 'dart')
        self.assertEqual(group['edges'][0]['a'][0], group['edges'][0]['b'][0])
        self.assertEqual(group['edges'][-1]['a'][-1], group['edges'][-1]['b'][-1])
        for edge in group['edges']:
            a, b = edge['a'], edge['b']
            for j, (ia, ib) in enumerate(zip(a, b)):
                da = math.dist(p['vertices'][a[0]], p['vertices'][ia])
                db = math.dist(p['vertices'][b[0]], p['vertices'][ib])
                self.assertLess(abs(da - db), .0001)
                self.assertAlmostEqual(da / math.dist(p['vertices'][a[0]], p['vertices'][a[-1]]), j / (len(a)-1))

    def test_ease_and_rounded_lengths(self):
        a = make_panel('a', [[0, 0], [1, 0], [1, 1], [0, 1]], .3)
        b = make_panel('b', [[0, 0], [4, 0], [4, 1], [0, 1]], .3)
        result = self.run_sample(pattern(a, b, seams=[seam('join', 'a', 0, 'b', 0, flip=False, ease=3)]))
        edge = result['stitches'][0]['edges'][0]
        self.assertEqual(len(edge['a']), 15)
        self.assertAlmostEqual(edge['lengths_m'][1] - edge['lengths_m'][0], 3)
        self.assertAlmostEqual(edge['ease_fraction'], 3)
        self.assertEqual(edge['numerical_slack_m'], 0)
        b['contour_m'][1][0] = b['contour_m'][2][0] = 1.0004
        result = self.run_sample(pattern(a, b, seams=[seam('join', 'a', 0, 'b', 0, flip=False)]))
        edge = result['stitches'][0]['edges'][0]
        self.assertEqual(edge['ease_fraction'], 0)
        self.assertAlmostEqual(edge['numerical_slack_m'], .0004)

    def test_ease_at_zero_ease_tolerance_boundary(self):
        def rectangle(width):
            return [[0, 0], [width, 0], [width, .02], [0, .02]]

        a = make_panel('a', rectangle(.010))
        for width, allowance, expected_slack in ((.0105, 0, .0005), (.0106, .1, 0)):
            with self.subTest(width=width):
                b = make_panel('b', rectangle(width))
                value = pattern(a, b, seams=[seam('join', 'a', 0, 'b', 0, flip=False, ease=allowance)])
                edge = self.run_sample(value)['stitches'][0]['edges'][0]
                self.assertAlmostEqual(edge['numerical_slack_m'], expected_slack)
                expected_ease = 0 if expected_slack else (width - .010) / .010
                self.assertAlmostEqual(edge['ease_fraction'], expected_ease)

    def test_limit_is_checked_before_sample_allocation(self):
        value = pattern(make_panel('a', target=.001))
        validate_contract(value)
        with self.assertRaisesRegex(ValueError, 'sample limit'):
            sample_boundaries(value, max_samples=3999)
        self.assertEqual(len(sample_boundaries(value, max_samples=4000)['panels']['a']['vertices']), 4000)


if __name__ == '__main__':
    unittest.main()
