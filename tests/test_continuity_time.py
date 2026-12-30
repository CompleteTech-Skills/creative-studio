import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from continuity_time import Segment, TimelineMap


class ContinuityTimeTests(unittest.TestCase):
    def make_map(self):
        return TimelineMap(
            world_id='world-main', timeline_id='timeline-cut', branch_id='branch-a',
            segments=[
                Segment('opening', Fraction(0), 4, Fraction(2), Fraction(10)),
                Segment('flashback', Fraction(2), 8, Fraction(4), Fraction(3)),
                Segment('memory-hold', Fraction(4), 4, Fraction(2), Fraction(5), Fraction(0)),
                Segment('fractional', Fraction(6), 30000, Fraction(30000, 1001), Fraction(9)),
            ])

    def test_shot_local_ticks_map_exactly_and_preserve_identity(self):
        timeline = self.make_map()
        before = timeline.resolve(Fraction(2), boundary='before')
        after = timeline.resolve(Fraction(2), boundary='after')
        self.assertEqual(before['shot_id'], 'opening')
        self.assertEqual(before['local_tick'], 4)
        self.assertEqual(before['boundary'], 'before')
        self.assertEqual(before['story_time'], {'numerator': 12, 'denominator': 1})
        self.assertEqual(before['presentation_time'], {'numerator': 2, 'denominator': 1})
        self.assertEqual(after['shot_id'], 'flashback')
        self.assertEqual(after['local_tick'], 0)
        self.assertEqual(after['boundary'], 'after')
        self.assertEqual(after['story_time'], {'numerator': 3, 'denominator': 1})
        for result in (before, after):
            self.assertEqual(result['world_id'], 'world-main')
            self.assertEqual(result['timeline_id'], 'timeline-cut')
            self.assertEqual(result['branch_id'], 'branch-a')

    def test_different_rates_flashback_and_hold(self):
        timeline = self.make_map()
        self.assertEqual(timeline.resolve(Fraction(1))['story_time'],
                         {'numerator': 11, 'denominator': 1})
        self.assertEqual(timeline.resolve(Fraction(3, 2))['local_tick'], 3)
        self.assertEqual(timeline.resolve(Fraction(3))['story_time'],
                         {'numerator': 4, 'denominator': 1})
        held = [timeline.resolve(Fraction(4) + Fraction(tick, 2),
                                 boundary='after' if tick == 0 else None)['story_time']
                for tick in range(4)]
        self.assertEqual(held, [{'numerator': 5, 'denominator': 1}] * 4)

    def test_fractional_rate_has_no_accumulated_drift_or_order_dependence(self):
        timeline = self.make_map()
        ticks = [0, 1, 9999, 15000, 29999, 30000]
        results = {tick: timeline.resolve(Fraction(6) + Fraction(tick * 1001, 30000),
                                          boundary=('after' if tick == 0 else
                                                    'terminal' if tick == 30000 else None))
                   for tick in ticks}
        for tick in reversed(ticks):
            again = timeline.resolve(Fraction(6) + Fraction(tick * 1001, 30000),
                                     boundary=('after' if tick == 0 else
                                               'terminal' if tick == 30000 else None))
            self.assertEqual(again, results[tick])
        self.assertEqual(results[15000]['story_time'], {'numerator': 1019, 'denominator': 2})
        self.assertEqual(results[30000]['story_time'], {'numerator': 1010, 'denominator': 1})
        self.assertEqual(results[30000]['boundary'], 'terminal')

    def test_ambiguous_cut_requires_explicit_side(self):
        with self.assertRaises(ValueError):
            self.make_map().resolve(Fraction(2))
        self.assertEqual(self.make_map().resolve(Fraction(2), boundary='before')['shot_id'], 'opening')
        self.assertEqual(self.make_map().resolve(Fraction(2), boundary='after')['shot_id'], 'flashback')

    def test_terminal_boundary_is_distinct_from_last_displayed_frame(self):
        timeline = self.make_map()
        last_displayed = timeline.resolve(Fraction(3, 2))
        terminal = timeline.resolve(Fraction(2), boundary='before')
        self.assertEqual(last_displayed['local_tick'], 3)
        self.assertEqual(last_displayed['boundary'], 'after')
        self.assertEqual(terminal['local_tick'], 4)
        self.assertEqual(terminal['boundary'], 'before')
        final_time = Fraction(6) + Fraction(30000, 1) / Fraction(30000, 1001)
        with self.assertRaises(ValueError):
            timeline.resolve(final_time, boundary='after')
        final = timeline.resolve(final_time, boundary='terminal')
        self.assertEqual(final['local_tick'], 30000)
        self.assertEqual(final['boundary'], 'terminal')

    def test_gaps_overlaps_out_of_range_and_non_boundary_ticks_are_rejected(self):
        with self.assertRaises(ValueError):
            TimelineMap('w', 't', 'b', [
                Segment('left', Fraction(0), 2, Fraction(2), Fraction(0)),
                Segment('right', Fraction(2), 2, Fraction(2), Fraction(0)),
            ]).resolve(Fraction(3, 2))
        with self.assertRaises(ValueError):
            TimelineMap('w', 't', 'b', [
                Segment('left', Fraction(0), 4, Fraction(2), Fraction(0)),
                Segment('right', Fraction(1), 2, Fraction(2), Fraction(0)),
            ])
        timeline = self.make_map()
        for value in (Fraction(-1), Fraction(9), Fraction(1, 3)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                timeline.resolve(value)
        for value in (0.5, {'numerator': True, 'denominator': 2}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                timeline.resolve(value)
        for side in ('unknown', 'terminal'):
            with self.subTest(side=side), self.assertRaises(ValueError):
                timeline.resolve(Fraction(1), boundary=side)

    def test_shot_tick_range_and_pause_rate_validation(self):
        timeline = self.make_map()
        self.assertEqual(timeline.resolve_shot('opening', 0)['local_tick'], 0)
        self.assertEqual(timeline.resolve_shot('opening', 4)['boundary'], 'terminal')
        for tick in (-1, 5):
            with self.subTest(tick=tick), self.assertRaises(ValueError):
                timeline.resolve_shot('opening', tick)
        with self.assertRaises(ValueError):
            timeline.resolve_shot('missing', 0)
        self.assertEqual(timeline.resolve(Fraction(5))['story_time'], {'numerator': 5, 'denominator': 1})
        with self.assertRaises(ValueError):
            Segment('bad', Fraction(0), 4, Fraction(0), Fraction(0))


if __name__ == '__main__':
    unittest.main()
