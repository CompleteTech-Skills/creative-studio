import math
from pathlib import Path
import sys
import unittest
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from botany_tree import grow_tree


class TreeSkeletonTests(unittest.TestCase):
    def parameters(self):
        return dict(seed=42, depth=5, branching=3, segment_budget=100,
                    length=2.0, radius=0.2, length_scale=0.7,
                    variation=0.3, branch_angle=0.65, radius_power=2.3)

    def test_seed_and_bounded_growth(self):
        params = self.parameters()
        tree = grow_tree(**params)
        self.assertEqual(tree, grow_tree(**params))
        self.assertNotEqual(tree, grow_tree(**dict(params, seed=43)))
        self.assertEqual(len(tree), 100)
        deep = grow_tree(**dict(params, depth=100000, branching=8, segment_budget=19))
        self.assertEqual(len(deep), 19)

    def test_connectivity_frames_and_radii(self):
        params = self.parameters()
        nodes = grow_tree(**params)
        children = defaultdict(list)
        for i, node in enumerate(nodes):
            self.assertGreater(node.radius, 0)
            self.assertTrue(all(math.isfinite(x) for p in (node.start, node.end, *node.frame) for x in p))
            self.assertGreaterEqual(node.end[1], 0)
            if node.parent is not None:
                self.assertLess(node.parent, i)
                self.assertEqual(node.start, nodes[node.parent].end)
                children[node.parent].append(node)
            for axis in node.frame:
                self.assertAlmostEqual(sum(x*x for x in axis), 1.0)
            for a, b in ((0, 1), (0, 2), (1, 2)):
                self.assertAlmostEqual(sum(x*y for x, y in zip(node.frame[a], node.frame[b])), 0.0)
        self.assertTrue(children)
        for parent, group in children.items():
            self.assertLessEqual(sum(c.radius ** params['radius_power'] for c in group),
                                 nodes[parent].radius ** params['radius_power'] + 1e-12)

    def test_bias_ground_and_validation(self):
        params = dict(self.parameters(), depth=1, branching=3, segment_budget=4, variation=0)
        a = grow_tree(**params, bias=(0, 0, 0), bias_strength=0)
        b = grow_tree(**params, bias=(1, 0, 0), bias_strength=1)
        self.assertGreater(sum(n.end[0] - n.start[0] for n in b[1:]),
                           sum(n.end[0] - n.start[0] for n in a[1:]))
        huge_bias = grow_tree(**params, bias=(1e308, 1e308, 1e308), bias_strength=1)
        self.assertTrue(all(math.isfinite(x) for n in huge_bias for axis in n.frame for x in axis))
        self.assertAlmostEqual(sum(x*x for x in huge_bias[1].frame[2]), 1.0)
        for changes in ({'segment_budget': 0}, {'radius_power': 0}, {'variation': 1.1},
                        {'depth': -1}, {'length': float('nan')}, {'branching': 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                grow_tree(**dict(params, **changes))

    def test_shoot_reaching_ground_is_pruned(self):
        nodes = grow_tree(seed=42, depth=2, branching=1, segment_budget=3,
                          length=1, radius=0.1, length_scale=1,
                          variation=0, branch_angle=math.pi)
        self.assertEqual(len(nodes), 1)
        self.assertIsNone(nodes[0].parent)


if __name__ == '__main__':
    unittest.main()
