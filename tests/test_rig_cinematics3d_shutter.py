"""Exact shutter timing; these tests do not exercise a renderer."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cinematics3d_shutter as shutter
from rig_errors import RigError

FPS = {'numerator': 24, 'denominator': 1}
NTSC = {'numerator': 24000, 'denominator': 1001}


def stamp(frame, ticks=0):
    return {'frame': frame, 'ticks': ticks, 'ticks_per_frame': 1000000}


class ShutterTests(unittest.TestCase):
    def test_angle_and_duration_rates(self):
        for fps, duration in [(FPS, F(1, 48)), (NTSC, F(1001, 48000))]:
            self.assertEqual(shutter.shutter_frames(fps, angle=180), F(1, 2))
            self.assertEqual(shutter.shutter_frames(fps, duration=duration), F(1, 2))
        for kwargs in ({}, {'angle': 180, 'duration': 1}, {'angle': -1},
                       {'angle': 721}, {'duration': -1}, {'angle': True},
                       {'angle': float('nan')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(RigError):
                shutter.shutter_frames(FPS, **kwargs)

    def test_placement_fraction_offset_and_clock_conversion(self):
        expected = {'start': (F(11, 2), F(6)), 'center': (F(21, 4), F(23, 4)),
                    'end': (F(5), F(11, 2))}
        for placement, (opening, closing) in expected.items():
            result = shutter.plan(stamp(5, 250000), FPS, stamp(0), stamp(10),
                                  width=F(1, 2), samples=2, placement=placement, offset=F(1, 4))
            self.assertEqual((result['opening'], result['closing']), (opening, closing))
            self.assertEqual(result['samples'], (opening + F(1, 8), opening + F(3, 8)))
            self.assertEqual(result['sample_seconds'], tuple(x / 24 for x in result['samples']))
            self.assertEqual(shutter.to_animation_time(result['samples'][0], FPS),
                             {'frame': int(result['samples'][0]), 'subframe_ticks': int(result['samples'][0] % 1 * 1000000)})
        self.assertEqual(shutter.from_cinematics_time(stamp(3, 1)), F(3000001, 1000000))
        with self.assertRaises(RigError):
            shutter.to_animation_time(F(1, 3), FPS)
        with self.assertRaises(RigError):
            shutter.from_cinematics_time({'frame': 1, 'ticks': 0, 'ticks_per_frame': 24})

    def test_zero_one_maximum_and_deterministic(self):
        one = shutter.plan(stamp(2), NTSC, stamp(0), stamp(5), width=2, samples=1)
        self.assertEqual((one['opening'], one['closing'], one['samples']), (F(1), F(3), (F(2),)))
        zero = shutter.plan(stamp(0), FPS, stamp(0), stamp(1), width=0, samples=3)
        self.assertEqual(zero['samples'], (F(0),) * 3)
        self.assertEqual(one, shutter.plan(stamp(2), NTSC, stamp(0), stamp(5), width=2, samples=1))
        for count in (0, 257, True, 1.5):
            with self.subTest(count=count), self.assertRaises(RigError):
                shutter.plan(stamp(2), FPS, stamp(0), stamp(5), width=1, samples=count)
        for width in (-1, F(2001, 1000), True):
            with self.assertRaises(RigError):
                shutter.plan(stamp(2), FPS, stamp(0), stamp(5), width=width, samples=1)

    def test_coverage_is_required_and_half_open(self):
        for start, end, frame, kwargs in [
            (stamp(0), stamp(2), stamp(0), {'width': 1}),
            (stamp(0), stamp(2), stamp(1, 900000), {'width': 1}),
            (stamp(0), stamp(2), stamp(2), {'width': 0}),
            (stamp(1), stamp(1), stamp(1), {'width': 0}),
            (None, stamp(2), stamp(1), {'width': 0}),
        ]:
            with self.subTest(frame=frame, kwargs=kwargs), self.assertRaises(RigError):
                shutter.plan(frame, FPS, start, end, samples=2, **kwargs)
        end_on_cut = shutter.plan(stamp(1, 500000), FPS, stamp(0), stamp(2), width=1, samples=2)
        self.assertEqual(end_on_cut['closing'], 2)
        self.assertTrue(all(x < 2 for x in end_on_cut['samples']))


if __name__ == '__main__':
    unittest.main()
