"""Deterministic procedural idle motion must bake to a playable rig clip."""
from pathlib import Path
from fractions import Fraction
import sys
import tempfile
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'scripts'), str(Path(__file__).resolve().parent)]
from animation3d_idle_motion import bake_idle_motion, sample_idle_motion
from rig_animation import evaluate_animation
from rig_errors import RigError
from rig_skeleton import evaluate_fk, neutral_pose
from rig_test_helpers import fixture


class IdleMotionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.rig = fixture(temporary.name, animated=False)
        self.bones = ['b1']
        self.options = dict(bones=self.bones, seed=17, amplitude=0.035, period=2.4)

    def sample(self, time, **overrides):
        return sample_idle_motion(self.rig, time, **(self.options | overrides))

    def test_direct_samples_match_baked_clip_playback_fk_at_key_times(self):
        clip = bake_idle_motion(self.rig, **self.options, duration_seconds=2.4, fps=24)
        rest = evaluate_fk(self.rig.skeleton, neutral_pose(self.rig.skeleton))
        self.assertEqual(clip['kind'], 'hatch-3d-animation')
        for time in (0., .25, 1.5, 2.375, 2.4):
            with self.subTest(time=time):
                direct = evaluate_fk(self.rig.skeleton, self.sample(time, duration_seconds=2.4))
                played = evaluate_fk(self.rig.skeleton, evaluate_animation(self.rig, clip, time)['pose'])
                for bone in self.rig.skeleton['bones']:
                    name = bone['id']
                    np.testing.assert_allclose(played[name], direct[name], atol=2e-7)
                np.testing.assert_allclose(direct['b0'], rest['b0'], atol=1e-10)

    def test_guide_playback_result_uses_pose_for_fk(self):
        clip = bake_idle_motion(self.rig, **self.options, duration_seconds=2.4, fps=24)
        time = .75
        playback = evaluate_animation(self.rig, clip, time)
        direct_world = evaluate_fk(self.rig.skeleton, self.sample(time, duration_seconds=2.4))
        playback_world = evaluate_fk(self.rig.skeleton, playback['pose'])
        np.testing.assert_allclose(playback_world['b1'], direct_world['b1'], atol=2e-7)

    def test_baked_midpoint_interpolation_stays_close_to_exact_sample(self):
        clip = bake_idle_motion(self.rig, **self.options, duration_seconds=1.0, fps=12)
        worst = 0.
        for frame in range(12):
            time = (frame + .5) / 12
            direct = evaluate_fk(self.rig.skeleton, self.sample(time, duration_seconds=1.0))['b1']
            played = evaluate_fk(self.rig.skeleton, evaluate_animation(self.rig, clip, time)['pose'])['b1']
            worst = max(worst, float(np.max(np.abs(direct - played))))
        self.assertLess(worst, 0.004)

    def test_bake_with_rounded_frame_boundary_keeps_key_times_strictly_increasing(self):
        clip = bake_idle_motion(self.rig, **self.options, duration_seconds=8.3, fps=30)
        self.assertEqual(clip['duration'], 8.3)
        for track in clip['tracks']:
            self.assertEqual(track['times'][-1], 8.3)
            self.assertTrue(all(a < b for a, b in zip(track['times'], track['times'][1:])))

    def test_seeded_samples_repeat_vary_by_seed_and_can_be_disabled(self):
        a = self.sample(Fraction(63, 100))
        np.testing.assert_array_equal(a['bones']['b1']['rotation'], self.sample(.63)['bones']['b1']['rotation'])
        other = self.sample(.63, seed=18)
        self.assertFalse(np.allclose(a['bones']['b1']['rotation'], other['bones']['b1']['rotation']))
        disabled = self.sample(.63, enabled=False)
        self.assertEqual(disabled['bones'], {})
        self.assertEqual(disabled['morphs'], {})

    def test_rejects_unknown_or_empty_bone_selection_and_invalid_controls(self):
        for kwargs in (dict(bones=['absent']), dict(bones=[]), dict(amplitude=-.1),
                       dict(amplitude=float('nan')), dict(period=0), dict(period=3600.1),
                       dict(seed=True), dict(fps=True), dict(duration_seconds=0)):
            with self.subTest(kwargs=kwargs), self.assertRaises(RigError):
                sample_idle_motion(self.rig, .4, **(self.options | kwargs))

    def test_rejects_excessive_bake_budget_and_out_of_limit_motion(self):
        with self.assertRaises(RigError):
            bake_idle_motion(self.rig, **self.options, duration_seconds=1000., fps=120)
        self.rig.manifest['limits']['keyframes'] = 10
        with self.assertRaises(RigError):
            bake_idle_motion(self.rig, **self.options, duration_seconds=2.4, fps=24)
        self.rig.manifest['limits']['keyframes'] = 250_000
        self.rig.manifest['controllers']['constraints'] = [dict(
            schema_version=1, id='idle-hinge', bone='b1', type='hinge', axis=[0, 0, 1],
            minimum=-.01, maximum=.01)]
        with self.assertRaises(RigError):
            sample_idle_motion(self.rig, .6, **(self.options | dict(amplitude=.2)))


if __name__ == '__main__':
    unittest.main()
