"""Exact single-shot opacity schedules, independent of rendering."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_fades import Schedule
from rig_errors import RigError

FPS = {'numerator': 24000, 'denominator': 1001}


def time(frame, ticks=0):
    return {'frame': frame, 'ticks': ticks, 'ticks_per_frame': 1000000}


class FadeTests(unittest.TestCase):
    def test_fractional_boundaries_and_source_local_seconds(self):
        s = Schedule(time(10, 250000), time(20, 750000), time(2, 250000), time(3, 500000), FPS)
        self.assertEqual(s.sample(F(41, 4)), (F(0), F(0)))
        self.assertEqual(s.sample(F(91, 8)), (F(1, 2), F(9, 8) * F(1001, 24000)))
        self.assertEqual(s.sample(F(69, 4)), (F(1), F(28, 4) * F(1001, 24000)))
        self.assertEqual(s.sample(F(41, 2)), (F(1, 14), F(41, 4) * F(1001, 24000)))
        with self.assertRaises(RigError):
            s.sample(F(83, 4) + F(1, 2))

    def test_fade_out_ends_at_exclusive_end(self):
        s = Schedule(time(4), time(12), time(0), time(2), FPS)
        self.assertEqual(s.sample(10), (F(1), F(6 * 1001, 24000)))
        self.assertEqual(s.sample(F(11)), (F(1, 2), F(7 * 1001, 24000)))
        with self.assertRaises(RigError):
            s.sample(12)

    def test_zero_durations_and_out_of_order_access(self):
        s = Schedule(time(0), time(8), time(0), time(0), FPS)
        expected = {7: (F(1), F(7 * 1001, 24000)), 0: (F(1), F(0)), 3: (F(1), F(3 * 1001, 24000))}
        self.assertEqual([s.sample(i) for i in (7, 0, 3)], [expected[i] for i in (7, 0, 3)])

    def test_rejects_invalid_bounds_durations_and_samples(self):
        cases = [
            (time(5), time(4), time(0), time(0), FPS),
            (time(0), time(8), time(5), time(4), FPS),
            (time(0), time(8), time(0), time(9), FPS),
            (time(0), time(8), time(-1), time(0), FPS),
            (time(0), time(8), time(0), time(-1), FPS),
            (time(0), time(8), time(0), time(0), {'numerator': 0, 'denominator': 1}),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(RigError):
                Schedule(*args)
        s = Schedule(time(2), time(5), time(0), time(0), FPS)
        for bad in (F(1), F(5), -1, True, 1.0):
            with self.subTest(sample=bad), self.assertRaises(RigError):
                s.sample(bad)


if __name__ == '__main__':
    unittest.main()
