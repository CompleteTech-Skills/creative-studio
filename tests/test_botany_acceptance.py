"""Integration of the seeded Y-up skeleton with Z-up wind sampling."""

from collections import defaultdict
import math
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from botany_tree import grow_tree
from botany_wind import sample_wind


def to_wind(vector):
    # A +90 degree rotation about X: +Y becomes +Z, +Z becomes -Y.
    x, y, z = vector
    return (x, -z, y)


def to_tree(vector):
    x, y, z = vector
    return (x, z, -y)


class BotanyAcceptanceTests(unittest.TestCase):
    def assertVectorClose(self, actual, expected, tolerance=1e-10):
        self.assertLessEqual(math.dist(actual, expected), tolerance)

    def test_seeded_tree_wind_loop(self):
        params = dict(seed=42, depth=2, branching=2, segment_budget=7,
                      length=2.0, radius=0.2, radius_power=2.0,
                      variation=0.2, branch_angle=0.6)
        tree = grow_tree(**params)
        repeated = grow_tree(**params)
        self.assertEqual(len(tree), 7)
        self.assertEqual(tree, repeated)
        self.assertIsNone(tree[0].parent)
        self.assertVectorClose(tree[0].start, (0, 0, 0))

        children = defaultdict(list)
        for index, segment in enumerate(tree[1:], 1):
            self.assertIsNotNone(segment.parent)
            self.assertGreaterEqual(segment.parent, 0)
            self.assertLess(segment.parent, index)
            self.assertVectorClose(segment.start, tree[segment.parent].end)
            children[segment.parent].append(index)
        self.assertTrue(any(parent != 0 for parent in children))
        for parent, group in children.items():
            self.assertEqual(len(group), params['branching'])
            self.assertAlmostEqual(sum(tree[i].radius ** 2 for i in group),
                                   tree[parent].radius ** 2, delta=1e-12)

        # Segment 0 is the trunk; each other segment is a branch with its
        # own index-derived identity, including the segments at branching tips.
        ids = {i: f'branch-{i}' for i in range(1, len(tree))}
        parents = {ids[i]: None if segment.parent == 0 else ids[segment.parent]
                   for i, segment in enumerate(tree) if i}
        vertices = [tree[0].start, tree[0].end] + [s.end for s in tree[1:]]
        kinds = ['trunk', 'trunk'] + ['branch'] * (len(tree) - 1)
        branch_ids = [None, None] + [ids[i] for i in range(1, len(tree))]
        rotated = [to_wind(vertex) for vertex in vertices]
        self.assertVectorClose(to_wind((0, 1, 0)), (0, 0, 1))
        self.assertVectorClose(to_wind((0, 0, 1)), (0, -1, 0))
        for vertex, rotated_vertex in zip(vertices, rotated):
            self.assertVectorClose(to_tree(rotated_vertex), vertex)

        times = [0.0, 0.5, 1.0, 2.0, 4.0, 4.5]
        channels, samples = sample_wind(rotated, kinds, branch_ids, parents,
                                        times, 4.0)
        by_time = dict(zip(times, samples))
        for frame in samples:
            self.assertVectorClose(to_tree(frame[0]), (0, 0, 0))
        self.assertGreater(max(math.dist(to_tree(displacement), (0, 0, 0))
                               for frame in samples for displacement in frame[2:]), 1e-6)
        for first, second in ((0.0, 1.0), (0.0, 0.5)):
            self.assertGreater(
                max(math.dist(to_tree(a), to_tree(b))
                    for a, b in zip(by_time[first][2:], by_time[second][2:],
                                    strict=True)),
                1e-6,
                msg=f'branches must move between {first} and {second} seconds',
            )
        for first, second in ((0.0, 4.0), (0.5, 4.5)):
            for a, b in zip(by_time[first], by_time[second]):
                self.assertVectorClose(to_tree(a), to_tree(b))

        reordered_times = [4.5, 1.0, 0.0, 4.0, 2.0, 0.5]
        repeated_vertices = [repeated[0].start, repeated[0].end] + [s.end for s in repeated[1:]]
        other_channels, other_samples = sample_wind(
            [to_wind(vertex) for vertex in repeated_vertices], kinds, branch_ids,
            parents, reordered_times, 4.0)
        for a, b in zip(channels, other_channels):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, delta=1e-10)
        for time, frame in zip(reordered_times, other_samples):
            for a, b in zip(frame, by_time[time]):
                self.assertVectorClose(to_tree(a), to_tree(b))

    def test_stationary_wind_fails_motion_check(self):
        real_sample_wind = sample_wind
        for fixed_time in (0.0, 0.5, 1.0):
            def frozen_wind(vertices, kinds, branch_ids, parents, times, period,
                            amplitude=0.1, fixed_time=fixed_time):
                return real_sample_wind(vertices, kinds, branch_ids, parents,
                                        [fixed_time] * len(times), period, amplitude)

            with self.subTest(fixed_time=fixed_time):
                with mock.patch.object(
                        sys.modules[__name__], 'sample_wind', side_effect=frozen_wind):
                    with self.assertRaisesRegex(AssertionError, 'branches must move'):
                        self.test_seeded_tree_wind_loop()


if __name__ == '__main__':
    unittest.main()
