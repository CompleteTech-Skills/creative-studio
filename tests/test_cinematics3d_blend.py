"""Scene-linear pixel execution for exact cinematic schedules."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_blend import render
from cinematics3d_fades import Schedule as FadeSchedule
from cinematics3d_transitions import Schedule as TransitionSchedule
from rig_errors import RigError
ROOT = Path(__file__).resolve().parents[1]
FPS = {'numerator': 24000, 'denominator': 1001}
def time(frame, ticks=0):
    return {'frame': frame, 'ticks': ticks, 'ticks_per_frame': 1_000_000}
def shot(identifier, start, end):
    value = json.loads((ROOT / 'examples/cinematics3d/shot.json').read_text())
    value.update(id=identifier, fps=FPS, start=start, end=end)
    return value
def frame(pixels, alpha='straight', color_space='linear-srgb'):
    return {'pixels': pixels, 'alpha': alpha, 'color_space': color_space}
class BlendTests(unittest.TestCase):
    def assertPixelsClose(self, actual, expected):
        for row, erow in zip(actual, expected):
            for pixel, epixel in zip(row, erow):
                for value, evalue in zip(pixel, epixel):
                    self.assertAlmostEqual(value, evalue, delta=1e-12)
        self.assertEqual(len(actual), len(expected))
    def dissolve(self):
        return TransitionSchedule(shot('out', time(0), time(4)), shot('in', time(2), time(6)),
             {'type': 'dissolve', 'duration': time(2)},
             [(time(10), time(20)), (time(30), time(40))])
    def test_fractional_dissolve_boundaries_and_exact_source_times(self):
        schedule = self.dissolve()
        frames = {'out': frame([[[2., 0., 0., .5]]]), 'in': frame([[[0., 0., 4., .25]]])}
        calls = []
        def supply(source, local_time):
            calls.append((source, local_time))
            return frames[source]
        a = render(schedule, supply, F(7, 4))
        mid = render(schedule, supply, F(3))
        b = render(schedule, supply, F(4))
        self.assertPixelsClose(a, [[[2., 0., 0., .5]]])
        self.assertPixelsClose(mid, [[[4. / 3., 0., 4. / 3., .375]]])
        premultiplied = render(schedule, supply, F(3), output_alpha='premultiplied')
        self.assertPixelsClose(premultiplied, [[[.5, 0., .5, .375]]])
        self.assertPixelsClose(b, [[[0., 0., 4., .25]]])
        self.assertEqual(calls[0], ('out', F(47, 4) * F(1001, 24000)))
        with self.assertRaises(RigError): render(schedule, supply, 6)
    def test_fade_over_background_and_source_key(self):
        schedule = FadeSchedule(time(4), time(12), time(2), time(0), FPS)
        result = render(schedule, lambda _s, _t: frame([[[2., 1., 0., .5]]]),
                        F(5), source_id='take', fade_background=(0., 0., 0.))
        self.assertPixelsClose(result, [[[.5, .25, 0., 1.]]])

    def test_premultiplied_input_transparent_rgb_and_hdr(self):
        schedule = FadeSchedule(time(0), time(2), time(0), time(0), FPS)
        result = render(schedule, lambda _s, _t: frame([[[1.5, -.25, 3., .5]],
                  [[900., 2., 1., 0.]]], alpha='premultiplied'), 0, source_id='hdr',
                  alpha='premultiplied', output_alpha='premultiplied')
        self.assertPixelsClose(result, [[[1.5, -.25, 3., 1.]], [[0., 0., 0., 1.]]])
    def test_random_access_and_reject_invalid_frames(self):
        schedule = self.dissolve()
        frames = {'out': frame([[[3., 1., 0., .75]]]), 'in': frame([[[0., 2., 5., .25]]])}
        supply = lambda source, _t: frames[source]
        ordered = {p: render(schedule, supply, p) for p in (F(5, 2), 3, F(7, 2))}
        shuffled = {p: render(schedule, supply, p) for p in (F(7, 2), F(5, 2), 3)}
        for p in ordered: self.assertPixelsClose(shuffled[p], ordered[p])
        with self.assertRaises(RigError): render(schedule, lambda _s, _t: None, 3)
        frames['in'] = frame([[[0., 0., 1., 1.], [1., 1., 1., 1.]]])
        with self.assertRaises(RigError): render(schedule, supply, 3)
        frames['in'] = frame([[[0., 0., 1., 1.]]], color_space='display-p3')
        with self.assertRaises(RigError): render(schedule, supply, 3)
        frames['in'] = frame([[[0., 0., 1., 1.]]], alpha='premultiplied')
        with self.assertRaises(RigError): render(schedule, supply, 3)
        frames['in'] = frame([[[float('nan'), 0., 1., 1.]]])
        with self.assertRaises(RigError): render(schedule, supply, 3)

if __name__ == '__main__':
    unittest.main()
