import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from botany_wind import sample_wind


class WindTests(unittest.TestCase):
    def setUp(self):
        self.vertices = [(0, 0, 0), (0, 0, 1), (1, 0, 1),
                         (1, 0, 2), (2, 0, 2), (2, 1, 2)]
        self.kinds = ['trunk', 'trunk', 'branch', 'branch', 'leaf', 'leaf']
        self.ids = [None, None, 'b', 'b', 'b', 'b']
        self.parents = {'b': None}
        self.times = [i / 37 * 3.7 for i in range(38)]

    def sample(self, **overrides):
        args = dict(vertices=self.vertices, kinds=self.kinds, branch_ids=self.ids,
                    parents=self.parents, times=self.times, period=3.7)
        args.update(overrides)
        return sample_wind(**args)

    def test_channels_and_periodic_motion(self):
        channels, samples = self.sample()
        self.assertEqual(channels[0][3], 0)
        self.assertEqual(channels[3][3], 1)
        self.assertTrue(all(0 <= x <= 1 for row in channels for x in row))
        self.assertEqual(channels[2][1], channels[3][1])
        self.assertEqual(channels[2][1], channels[4][1])
        self.assertEqual(channels[4][2], 1)
        self.assertTrue(all(frame[0] == (0, 0, 0) for frame in samples))
        for a, b in zip(samples[0], samples[-1]):
            self.assertLess(math.dist(a, b), 1e-5)
        peaks = [max(math.dist(frame[i], (0, 0, 0)) for frame in samples) for i in (2, 3)]
        self.assertGreater(peaks[1], peaks[0])
        for frame in samples:
            self.assertAlmostEqual(frame[2][0] * 4, frame[3][0])
        self.assertEqual(self.sample(), (channels, samples))
        self.assertNotEqual(samples[1][4], samples[1][3])
        shifted = self.sample(times=[0.23, 3.93])[1]
        for a, b in zip(*shifted):
            self.assertLess(math.dist(a, b), 1e-5)

    def test_height_translation_preserves_channels_and_frames(self):
        def sample_at(heights):
            return self.sample(vertices=[(0, 0, z) for z in heights],
                               kinds=['trunk'] * 3, branch_ids=[None] * 3,
                               times=[0, 1, 2, 3, 4], period=4)

        channels, frames = sample_at([0, 1, 2])
        self.assertEqual(channels[1], (0.25, 0, 0, 0.5))
        self.assertAlmostEqual(frames[1][1][0], 0.025)
        base = 2**53
        for heights in ([base, base + 1, base + 2],
                        [float(base), base + 1, float(base + 2)],
                        [-base - 2, -base - 1, float(-base)]):
            with self.subTest(heights=heights):
                self.assertEqual(sample_at(heights), (channels, frames))

    def test_validation(self):
        cases = [dict(kinds=['trunk']), dict(vertices=[(0, 0, float('nan'))] * 6),
                 dict(vertices=[(0, 0, -1e308), (0, 0, 1e308)] * 3),
                 dict(vertices=[(0, 0)] * 6), dict(branch_ids=[None] * 6),
                 dict(parents={'b': 'missing'}), dict(parents={'b': 'b'}),
                 dict(parents={'b': 'c', 'c': 'b'}), dict(amplitude=1e308),
                 dict(period=0), dict(times=[float('inf')]), dict(times=[]),
                 dict(times=[0] * 7201), dict(times=[0] * 42000)]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.sample(**case)

    def test_large_integer_times_and_periods_keep_their_phase(self):
        cases = [
            (3, [2**53, 2**53 + 3, 2]),
            (3.0, [2**53, 2**53 + 3, 2]),
            (2**53 + 3, [2**53 + 2, 2 * (2**53 + 3) - 1, -1]),
            (0.5, [2**53 + 1, 0]),
        ]
        for period, times in cases:
            with self.subTest(period=period, times=times):
                frames = self.sample(period=period, times=times)[1]
                for frame in frames[1:]:
                    self.assertEqual(frame, frames[0])

    def test_product_budget(self):
        with self.assertRaises(ValueError):
            self.sample(vertices=[(0, 0, 0)] * 35 + [(0, 0, 1)],
                        kinds=['trunk'] * 36, branch_ids=[None] * 36,
                        times=[0] * 7000)

    def test_highest_point_not_last_and_branch_identity(self):
        channels, _ = self.sample(vertices=[(0, 0, 0), (0, 0, 3), (1, 0, 1),
                                             (1, 0, 2), (2, 0, 2), (2, 1, 2)])
        self.assertEqual(channels[1][3], 1)
        self.assertAlmostEqual(channels[3][3], 2 / 3)
        reordered, _ = self.sample(parents={'other': None, 'b': None})
        self.assertEqual(channels[2][1], reordered[2][1])


if __name__ == '__main__':
    unittest.main()
