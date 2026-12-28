from copy import deepcopy
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_animated_fx import evaluate_effect
from rig_errors import RigError


def track(a, b, kind='scalar'):
    return {'property': kind, 'interpolation': 'linear', 'keys': [
        {'frame': 0, 'value': a}, {'frame': 24, 'value': b}]}


class AnimatedFxTests(unittest.TestCase):
    def setUp(self):
        self.dissolve = {'type': 'alpha_dissolve', 'progress': track(0, 1),
                         'edge_width': .1, 'edge_color': track([1, 0, 0], [0, 1, 0], 'color')}
        self.pulse = {'type': 'emissive_pulse', 'freq_hz': 1, 'min_watts': 2, 'max_watts': 10}
        self.scan = {'type': 'hologram_scanline', 'scan_freq': 2, 'flicker_seed': 7, 'fresnel_rim': .5}

    def sample(self, effect, frame, fps=(24, 1), interval=(0, 96)):
        return evaluate_effect(effect, frame, fps=fps, interval=interval)

    def test_dissolve_endpoints_tracks_and_preservation(self):
        original = deepcopy(self.dissolve)
        self.assertEqual(self.sample(self.dissolve, 0)['progress'], 0)
        self.assertEqual(self.sample(self.dissolve, 24)['progress'], 1)
        self.assertEqual(self.sample(self.dissolve, 24)['edge_color'], [0, 1, 0])
        self.assertEqual(self.sample(self.dissolve, 12)['edge_color'], [.5, .5, 0])
        self.assertEqual(self.dissolve, original)

    def test_pulse_extrema_period_and_absolute_time(self):
        for frame, expected in [(0, 2), (12, 10), (24, 2), (36, 10)]:
            self.assertAlmostEqual(self.sample(self.pulse, frame)['watts'], expected)
        self.assertAlmostEqual(self.sample(self.pulse, 15, (30, 1))['watts'], 10)
        self.assertAlmostEqual(self.sample(self.pulse, 12, (24000, 1001))['watts'],
                               self.sample(self.pulse, 15, (30000, 1001))['watts'])
        self.assertEqual(self.sample(self.pulse, 24, interval=(24, 48)), self.sample(self.pulse, 24))

    def test_scan_random_access_and_seed(self):
        frames = list(range(50))
        expected = {f: self.sample(self.scan, f) for f in frames}
        random.Random(12).shuffle(frames)
        self.assertEqual(expected, {f: self.sample(self.scan, f) for f in frames})
        changed = dict(self.scan, flicker_seed=8)
        self.assertNotEqual([expected[f]['flicker'] for f in frames],
                            [self.sample(changed, f)['flicker'] for f in frames])
        self.assertTrue(all(0 <= result['flicker'] <= 1 for result in expected.values()))
        self.assertAlmostEqual(self.sample(self.scan, 3)['scan_phase'], .25)
        self.assertEqual(self.sample(self.scan, 12)['scan_phase'], 0)

    def test_scan_phase_rounding_at_cycle_boundary(self):
        scan = dict(self.scan, scan_freq=.3)
        self.assertEqual(self.sample(scan, 80)['scan_phase'], 0.0)
        self.assertTrue(0 <= self.sample(scan, 79)['scan_phase'] < 1)

    def test_oversized_track_values_and_tangents_raise_rig_error(self):
        oversized = 10**400
        for field, value in [('progress', track(0, oversized)),
                             ('edge_color', track([0, 0, 0], [0, oversized, 0], 'color'))]:
            with self.subTest(field=field), self.assertRaises(RigError):
                self.sample(dict(self.dissolve, **{field: value}), 0)
        for field, value in [('progress', 0), ('edge_color', [0, 0, 0])]:
            for tangent in ('in_tangent', 'out_tangent'):
                huge = oversized if field == 'progress' else [0, oversized, 0]
                normal = 0 if field == 'progress' else [0, 0, 0]
                key = {'frame': 0, 'value': value, 'in_tangent': normal, 'out_tangent': normal}
                key[tangent] = huge
                cubic = {'property': 'scalar' if field == 'progress' else 'color',
                         'interpolation': 'cubic', 'keys': [key]}
                with self.subTest(field=field, tangent=tangent), self.assertRaises(RigError):
                    self.sample(dict(self.dissolve, **{field: cubic}), 0)

    def test_invalid_inputs(self):
        bad_effects = [dict(self.dissolve, progress=-.1), dict(self.dissolve, progress=float('nan')),
                       dict(self.dissolve, edge_width=1.1), dict(self.dissolve, edge_color=[1, -1, 0]),
                       dict(self.dissolve, edge_color=[1, float('inf'), 0]),
                       dict(self.dissolve, progress=track(0, 2)),
                       dict(self.dissolve, edge_color=track([0, 0, 0], [1, 1, 1], 'vector')),
                       dict(self.scan, scan_freq=-1), dict(self.scan, scan_freq=float('inf')),
                       dict(self.scan, flicker_seed=True), dict(self.scan, fresnel_rim=-1),
                       {'type': []}, dict(self.pulse, freq_hz=-1), dict(self.pulse, min_watts=-1),
                       dict(self.pulse, min_watts=11), dict(self.pulse, max_watts=float('nan'))]
        for effect in bad_effects:
            with self.subTest(effect=effect), self.assertRaises(RigError):
                self.sample(effect, 24)
        for frame, fps, interval in [(1, (0, 1), (0, 2)), (1, (24, 0), (0, 2)),
                                     (1, (True, 1), (0, 2)), (1, (24, 1), (2, 0)),
                                     (3, (24, 1), (0, 2)), (float('nan'), (24, 1), (0, 2))]:
            with self.subTest(frame=frame, fps=fps, interval=interval), self.assertRaises(RigError):
                self.sample(self.pulse, frame, fps, interval)
