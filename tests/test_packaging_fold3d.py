"""Offline kinematic checks for explicit sheet geometry."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from packaging_fold3d import evaluate_panels


def panel(vertices, parent=None, hinge=None):
    return dict(vertices=vertices, parent=parent, hinge=hinge)


def distance(a, b):
    return math.dist(a, b)


class FoldTreeTests(unittest.TestCase):
    def assertPoint(self, actual, expected, places=10):
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=places)

    def test_flat_and_opposite_signs(self):
        panels = {
            'base': panel([(0, 0), (100, 0), (100, 100), (0, 100)]),
            'wall': panel([(0, 0), (100, 0), (100, -50), (0, -50)], 'base', [(0, 0), (100, 0)]),
        }
        flat = evaluate_panels(panels, {}, unit_scale=0.001)
        self.assertPoint(flat['wall'][2], (.1, 0, -.05))
        for angle, height in [(math.pi / 2, .05), (-math.pi / 2, -.05)]:
            result = evaluate_panels(panels, {'wall': angle}, unit_scale=.001)
            self.assertPoint(result['wall'][0], result['base'][0])
            self.assertPoint(result['wall'][1], result['base'][1])
            self.assertPoint(result['wall'][2], (.1, height, 0))
            for i in range(4):
                self.assertAlmostEqual(distance(result['wall'][i], result['wall'][(i+1)%4]), distance(flat['wall'][i], flat['wall'][(i+1)%4]))

    def test_chained_tuck_follows_parent_hinge(self):
        panels = {
            'tuck': panel([(0, -50), (100, -50), (100, -70), (0, -70)], 'wall', [(0, -50), (100, -50)]),
            'wall': panel([(0, 0), (100, 0), (100, -50), (0, -50)], 'base', [(0, 0), (100, 0)]),
            'base': panel([(0, 0), (100, 0), (100, 100), (0, 100)]),
        }
        pose = evaluate_panels(panels, {'wall': math.pi/2, 'tuck': math.pi/2}, unit_scale=.001)
        self.assertPoint(pose['tuck'][0], pose['wall'][3])
        self.assertPoint(pose['tuck'][1], pose['wall'][2])
        self.assertPoint(pose['tuck'][2], (.1, .05, .02))

    def test_rectangular_box_corners(self):
        panels = {
            'base': panel([(0, 0), (140, 0), (140, 100), (0, 100)]),
            'bottom': panel([(0, 0), (140, 0), (140, -120), (0, -120)], 'base', [(0, 0), (140, 0)]),
            'right': panel([(140, 0), (140, 100), (260, 100), (260, 0)], 'base', [(140, 0), (140, 100)]),
            'top': panel([(140, 100), (0, 100), (0, 220), (140, 220)], 'base', [(140, 100), (0, 100)]),
            'left': panel([(0, 100), (0, 0), (-120, 0), (-120, 100)], 'base', [(0, 100), (0, 0)]),
        }
        pose = evaluate_panels(panels, {key: math.pi/2 for key in ('bottom', 'right', 'top', 'left')}, unit_scale=.001)
        for a, b in [(('bottom', 2), ('right', 3)), (('right', 2), ('top', 3)), (('top', 2), ('left', 3)), (('left', 2), ('bottom', 3))]:
            self.assertLess(distance(pose[a[0]][a[1]], pose[b[0]][b[1]]), .001)

    def test_rejects_invalid_hierarchy_hinges_and_values(self):
        base = panel([(0, 0), (1, 0), (0, 1)])
        cases = [
            {'a': panel([(0, 0)], 'missing', [(0, 0), (1, 0)])},
            {'a': panel([(0, 0)], 'b', [(0, 0), (1, 0)]), 'b': panel([(0, 0)], 'a', [(0, 0), (1, 0)])},
            {'a': base, 'b': panel([(0, 0)], 'a', [(0, 0), (0, 0)])},
        ]
        for panels in cases:
            with self.subTest(panels=panels), self.assertRaises(ValueError):
                evaluate_panels(panels, {}, unit_scale=1)
        for scale in [0, -1, float('nan'), float('inf')]:
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                evaluate_panels({'a': base}, {}, unit_scale=scale)
        with self.assertRaises(ValueError):
            evaluate_panels({'a': base}, {'unknown': 1}, unit_scale=1)
        with self.assertRaises(ValueError):
            evaluate_panels({'a': base}, {'a': float('nan')}, unit_scale=1)


if __name__ == '__main__':
    unittest.main()
