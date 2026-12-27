from copy import deepcopy
import unittest

from rig_animation import evaluate_track, validate_animation
from rig_facial import refresh_gaze_eyelids
from rig_math import qangle
from rig_skeleton import neutral_pose
from test_rig_specializations import eyelid_fixture
from rig_facial_idle import facial_idle_clip


def fixture():
    rig = eyelid_fixture()
    rig.manifest['id'] = 'idle-test'
    mesh = rig.geometry.by_id()['lid.right']
    mesh.morphs['blink'] = deepcopy(mesh.morphs['lift'])
    mesh.morph_defaults['blink'] = 0.
    rig.manifest['facial']['expressions']['blink'] = dict(
        schema_version=1, morphs={'lid.right::blink': 1.}, bones={}, incompatible=[])
    return rig


class FacialIdleTests(unittest.TestCase):
    def test_repeatable_blinks_and_phases(self):
        rig = fixture()
        a = facial_idle_clip(rig, duration=8, fps=30, seed=3, blink_rate_hz=2, reduced_motion=True)
        b = facial_idle_clip(rig, duration=8, fps=30, seed=3, blink_rate_hz=2, reduced_motion=True)
        self.assertEqual(a['tracks'], b['tracks'])
        self.assertNotEqual(a['tracks'], facial_idle_clip(rig, duration=8, fps=30, seed=4, blink_rate_hz=2, reduced_motion=True)['tracks'])
        validate_animation(rig, a)
        t = next(t for t in a['tracks'] if t['target'] == 'lid.right')
        index = list(rig.geometry.by_id()['lid.right'].morphs).index('blink')
        values = [v[index] for v in t['values']]
        peak = next(i for i, value in enumerate(values) if abs(value - 1.) < 1e-10)
        self.assertAlmostEqual(t['times'][peak] - t['times'][peak-1], .08)
        self.assertAlmostEqual(t['times'][peak+1] - t['times'][peak], .14)
        self.assertTrue(all(0 <= v <= 1 for v in values))

    def test_end_events_and_missing_controls(self):
        rig = fixture()
        clip = facial_idle_clip(rig, duration=.2, fps=24, seed=3, blink_rate_hz=100)
        track = next(t for t in clip['tracks'] if t['target'] == 'lid.right')
        self.assertEqual(track['times'][-1], .2)
        self.assertGreater(track['values'][-1][1], 0)
        self.assertLess(track['values'][-1][1], 1)
        rig.manifest['facial']['eyes'] = []
        rig.manifest['facial']['eyelids'] = []
        rig.manifest['facial']['expressions'] = {}
        validate_animation(rig, facial_idle_clip(rig, duration=1, seed=1))

    def test_reduced_motion_and_constrained_lids(self):
        rig = fixture()
        rig.manifest['controllers']['constraints'] = [dict(schema_version=1, id='left-limit', bone='eye.left', type='locked')]
        clip = facial_idle_clip(rig, duration=4, seed=8, blink_rate_hz=1, saccade_amplitude_deg=10)
        self.assertEqual(clip['tracks'], facial_idle_clip(rig, duration=4, seed=8, blink_rate_hz=1, saccade_amplitude_deg=10)['tracks'])
        self.assertTrue(any(t['target'] == 'eye.right' for t in clip['tracks']))
        for track in clip['tracks']:
            if track['target'] == 'eye.left':
                self.assertTrue(all(qangle(v, [0, 0, 0, 1]) < 1e-7 for v in track['values']))
        lid = next(t for t in clip['tracks'] if t['target'] == 'lid.left')
        for t, weights in zip(lid['times'], lid['values']):
            pose = neutral_pose(rig.skeleton)
            for track in clip['tracks']:
                if track['path'] == 'rotation':
                    pose['bones'][track['target']] = {'rotation': evaluate_track(track, t).tolist()}
            expected = refresh_gaze_eyelids(rig, pose)['morphs']['lid.left']['lift']
            self.assertAlmostEqual(weights[0], expected)
        reduced = facial_idle_clip(rig, duration=4, seed=8, reduced_motion=True)
        self.assertFalse(any(t['target'].startswith('eye.') for t in reduced['tracks']))


if __name__ == '__main__':
    unittest.main()
