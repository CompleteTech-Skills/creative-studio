"""Native PD recovery clips preserve the source animation contract."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'scripts'),
                str(Path(__file__).resolve().parent)]
from rig_animation import evaluate_animation, validate_animation
from rig_errors import RigError
from rig_math import axis_angle
from rig_skeleton import neutral_pose
from physics_active_ragdoll import PDConfig, track_joint
from physics_recovery_clip import bake_recovery_clip
from rig_test_helpers import fixture


class RecoveryClipTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.rig = fixture(Path(temporary.name), animated=False)
        self.dt = .25
        self.config = PDConfig(kp=30, kd=5, max_torque=.8, inertia=.4, dt=self.dt, alpha=1)
        poses = [neutral_pose(self.rig.skeleton) for _ in range(5)]
        # A brief angular impulse in the target followed by a return to neutral.
        poses[1]['bones'].setdefault('b0', {})['rotation'] = axis_angle([0, 0, 1], 1.2).tolist()
        poses[2]['bones'].setdefault('b0', {})['rotation'] = axis_angle([0, 0, 1], .3).tolist()
        for pose, x in zip(poses, (0., .2, .4, .6, .8)):
            pose['bones'].setdefault('b0', {})['translation'] = [x, 0., 0.]
        from rig_animation import clip_from_poses
        self.target = clip_from_poses(self.rig, 'target', [0., .25, .5, .75, 1.], poses, fps=4)
        self.target['provenance']['input_hashes']['fixture'] = 'a' * 64

    def bake(self, target=None, **kwargs):
        return bake_recovery_clip(self.rig, target or self.target,
                                  {'b0': self.config}, {'b0': [0., 0., 0., 1.]},
                                  {'b0': [0., 0., 0.]}, **kwargs)

    def test_impulse_recovery_matches_direct_pd_and_evaluates(self):
        original = deepcopy(self.target)
        result = self.bake()
        validate_animation(self.rig, result)
        rotation_track = next(t for t in result['tracks'] if t['target'] == 'b0' and t['path'] == 'rotation')
        times = np.asarray(rotation_track['times'])
        targets = np.asarray([evaluate_animation(self.rig, self.target, float(t), constraints=False)['pose']['bones']['b0']['rotation']
                              for t in times[:-1]])
        direct = track_joint(targets, [0., 0., 0., 1.], [0., 0., 0.], self.config)
        np.testing.assert_allclose(rotation_track['values'], direct['rotations'], atol=1e-12)
        self.assertEqual(result['duration'], 1.)
        self.assertEqual(times.tolist(), [0., .25, .5, .75, 1.])
        self.assertTrue(np.any(direct['saturated']))
        for a, b in zip(rotation_track['values'], rotation_track['values'][1:]):
            self.assertGreaterEqual(float(np.dot(a, b)), 0.)
        self.assertEqual(evaluate_animation(self.rig, result, 1., constraints=False)['time'], 1.)
        translation = next(t for t in result['tracks'] if t['target'] == 'b0' and t['path'] == 'translation')
        source_translation = next(t for t in original['tracks'] if t['target'] == 'b0' and t['path'] == 'translation')
        self.assertEqual(translation, source_translation)
        self.assertEqual(original, self.target)
        self.assertEqual(result['provenance']['input_hashes']['fixture'], 'a' * 64)
        self.assertIn('physics', result['provenance']['operation'].lower())

    def test_rejects_unknown_bones_and_mismatched_steps(self):
        with self.assertRaises((ValueError, RigError)):
            bake_recovery_clip(self.rig, self.target, {'missing': self.config},
                               {'missing': [0., 0., 0., 1.]}, {'missing': [0., 0., 0.]})
        wrong_step = PDConfig(30, 5, .8, .4, .2, 1)
        with self.assertRaises((ValueError, RigError)):
            bake_recovery_clip(self.rig, self.target, {'b0': wrong_step},
                               {'b0': [0., 0., 0., 1.]}, {'b0': [0., 0., 0.]})

    def test_rejects_excessive_work(self):
        # A single track cannot exceed the native keyframe budget.
        limits = self.rig.manifest.setdefault('limits', {})
        old = limits.get('keyframes')
        limits['keyframes'] = 4
        try:
            with self.assertRaises((ValueError, RigError)):
                self.bake()
        finally:
            if old is None:
                limits.pop('keyframes', None)
            else:
                limits['keyframes'] = old


if __name__ == '__main__':
    unittest.main()
