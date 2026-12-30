"""Scene-linear exposure integration from caller supplied subframes."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cinematics3d_subframes as subframes
from cinematics3d_contracts import default_effect
from rig_errors import RigError
FPS = {'numerator': 24, 'denominator': 1}
NTSC = {'numerator': 24000, 'denominator': 1001}
SHOT = 'shot-A'
def stamp(frame, ticks=0): return {'frame': frame, 'ticks': ticks, 'ticks_per_frame': 1000000}
def rgba(time, pixels, shot=SHOT): return {'time': time, 'shot_id': shot, 'rgba': pixels}

class SubframeExposureTests(unittest.TestCase):
    def setUp(self):
        self.effect = default_effect('motion-blur', 'blur')
        self.effect['operation']['parameters'].update(shutter_frames=1, samples=2)
    def expose(self, samples, fps=FPS):
        return subframes.integrate(self.effect, stamp(1), fps, stamp(0), stamp(4), samples,
                                   alpha='straight', output_alpha='premultiplied', shot_id=SHOT)
    def test_moving_square_analytic_coverage(self):
        a = rgba(stamp(0, 750000), [[[1,0,0,1],[0,0,0,0]]])
        b = rgba(stamp(1, 250000), [[[0,0,0,0],[1,0,0,1]]])
        self.assertEqual(self.expose([a,b]), [[[.5,0,0,.5],[.5,0,0,.5]]])
    def test_stationary_hdr_and_alpha_convention(self):
        src = [[[8,2,-1,.25]]]
        frames = [rgba(stamp(0,750000),src), rgba(stamp(1,250000),src)]
        self.assertEqual(self.expose(frames), [[[2,.5,-.25,.25]]])
        out = subframes.integrate(self.effect, stamp(1), FPS, stamp(0), stamp(4), frames,
             alpha='straight', output_alpha='straight', shot_id=SHOT)
        self.assertEqual(out, src)
    def test_transparent_edge_color_does_not_leak(self):
        a = rgba(stamp(0,750000), [[[100,5,-4,0],[1,0,0,1]]])
        b = rgba(stamp(1,250000), [[[0,0,0,0],[1,0,0,1]]])
        self.assertEqual(self.expose([a,b]), [[[0,0,0,0],[1,0,0,1]]])
    def test_fractional_rate_exact_samples(self):
        frames = [rgba(stamp(0,750000), [[[2,0,0,1]]]), rgba(stamp(1,250000), [[[4,0,0,1]]])]
        out = subframes.integrate(self.effect, stamp(1), NTSC, stamp(0), stamp(4), frames,
             alpha='straight', output_alpha='straight', shot_id=SHOT)
        self.assertEqual(out, [[[3,0,0,1]]])
    def test_missing_duplicate_time_and_cross_cut_rejected(self):
        a = rgba(stamp(0,750000), [[[1,1,1,1]]]); b = rgba(stamp(1,250000), [[[1,1,1,1]]])
        for values in ([a], [a,a], [rgba(stamp(0,700000),a['rgba']),b], [a,rgba(b['time'],b['rgba'],'shot-B')]):
            with self.subTest(values=values), self.assertRaises(RigError): self.expose(values)
    def test_all_dimensions_and_values_validated(self):
        a = rgba(stamp(0,750000), [[[1,0,0,1]]]); t = stamp(1,250000)
        for values in ([a,rgba(t,[[[1,0,0,1],[0,0,0,0]]])],
                       [a,rgba(t,[[[float('nan'),0,0,1]]])], [a,rgba(t,[[[1,0,0,1.1]]])]):
            with self.subTest(values=values), self.assertRaises(RigError): self.expose(values)
    def test_closed_shutter_is_deliberate_single_sample(self):
        self.effect['operation']['parameters'].update(shutter_frames=0, samples=1)
        self.assertEqual(self.expose([rgba(stamp(1), [[[3,2,1,1]]])]), [[[3,2,1,1]]])

if __name__ == '__main__': unittest.main()
