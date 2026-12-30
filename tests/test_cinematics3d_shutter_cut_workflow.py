"""Exact shutter timing across adjacent shots; no renderer is exercised."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cinematics3d_shutter as shutter
from rig_errors import RigError

FPS = {'numerator': 24000, 'denominator': 1001}


def stamp(frame, ticks=0):
    return {'frame': frame, 'ticks': ticks, 'ticks_per_frame': 1_000_000}


class ShutterCutWorkflowTests(unittest.TestCase):
    def test_adjacent_shots_keep_samples_on_their_side_of_cut(self):
        cut = F(10)
        shot_specs = (
            ('left', stamp(8, 500_000), stamp(0), stamp(10), F(1), 'center'),
            ('right', stamp(11, 500_000), stamp(10), stamp(20), F(1), 'center'),
        )
        plans = {}
        for name, reference, start, end, width, placement in shot_specs:
            plans[name] = shutter.plan(reference, FPS, start, end, width=width,
                                       samples=4, placement=placement)

        # Independently derive the midpoint frames and seconds from rational FPS.
        expected_frames = {
            'left': (F(65, 8), F(67, 8), F(69, 8), F(71, 8)),
            'right': (F(89, 8), F(91, 8), F(93, 8), F(95, 8)),
        }
        for name, frames in expected_frames.items():
            result = plans[name]
            self.assertEqual(result['samples'], frames)
            self.assertEqual(result['sample_seconds'], tuple(frame * F(1001, 24000) for frame in frames))
            lower, upper = (F(0), cut) if name == 'left' else (cut, F(20))
            for frame, seconds in zip(frames, result['sample_seconds']):
                self.assertGreaterEqual(frame, lower)
                self.assertLess(frame, upper)
                self.assertEqual(shutter.to_animation_time(frame, FPS), {
                    'frame': frame.numerator // frame.denominator,
                    'subframe_ticks': int((frame % 1) * 1_000_000),
                })
                self.assertEqual(seconds, frame / F(24000, 1001))

        # The left exposure closes on the cut, while all of its samples remain
        # strictly before it because each selected shot is half open.
        closes_at_cut = shutter.plan(stamp(9, 500_000), FPS, stamp(0), stamp(10),
                                     width=1, samples=4, placement='center')
        self.assertEqual(closes_at_cut['closing'], cut)
        self.assertTrue(all(sample < cut for sample in closes_at_cut['samples']))
        with self.assertRaises(RigError):
            shutter.plan(stamp(9, 750_000), FPS, stamp(0), stamp(10),
                         width=1, samples=4, placement='center')

        plan_inputs = [
            ((spec[1], FPS, spec[2], spec[3]),
             {'width': spec[4], 'samples': 4, 'placement': spec[5]})
            for spec in shot_specs
        ]
        forward = [shutter.plan(*args, **kwargs) for args, kwargs in plan_inputs]
        reverse = [shutter.plan(*args, **kwargs) for args, kwargs in reversed(plan_inputs)]
        self.assertEqual(forward, list(reversed(reverse)))


if __name__ == '__main__':
    unittest.main()

