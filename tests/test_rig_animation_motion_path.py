from copy import deepcopy
import math
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from rig_test_helpers import fixture
from rig_animation import clip_from_poses
from rig_skeleton import neutral_pose
from animation_motion_path import sample_motion_path


class MotionPathTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)

    def clip(self, times, positions):
        poses = []
        for point in positions:
            pose = neutral_pose(self.rig.skeleton)
            pose['bones']['b0'] = {'translation': point}
            poses.append(pose)
        return poses, clip_from_poses(self.rig, 'travel', times, poses, fps=4)

    def test_translated_parent_constant_velocity_and_partial_tick(self):
        poses, clip = self.clip([0., 1.1], [[2, 0, 0], [3.1, 0, 0]])
        saved = deepcopy((poses, clip, self.rig.skeleton))
        result = sample_motion_path(self.rig, clip, ['b1', 'b2'], fps=4, turn_threshold=0.1)
        samples = result['paths']['b1']
        np.testing.assert_allclose([s['time'] for s in samples], [0, .25, .5, .75, 1., 1.1])
        np.testing.assert_allclose([s['position'] for s in samples], [[2+t, 1, 0] for t in [0, .25, .5, .75, 1, 1.1]])
        np.testing.assert_allclose([s['speed'] for s in samples], 1, atol=1e-12)
        np.testing.assert_allclose([s['acceleration'] for s in samples], 0, atol=1e-11)
        np.testing.assert_allclose([s['jerk'] for s in samples], 0, atol=1e-10)
        self.assertEqual(result['flags'], [])
        self.assertEqual((poses, clip, self.rig.skeleton), saved)

    def test_corner_flags_frame_and_stationary_samples_do_not_turn(self):
        poses, clip = self.clip([0., .5, 1., 1.5], [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 0]])
        result = sample_motion_path(self.rig, clip, ['b1'], fps=2, turn_threshold=1., jerk_threshold=.01)
        turns = [f for f in result['flags'] if f['kind'] == 'turn']
        self.assertEqual([(f['bone'], f['frame']) for f in turns], [('b1', 1)])
        self.assertAlmostEqual(turns[0]['value'], math.pi / 2)
        self.assertTrue(any(f['bone'] == 'b1' and f['kind'] == 'jerk' for f in result['flags']))
        self.assertEqual(result['paths']['b1'][-1]['turn_angle'], 0.)

    def test_reject_invalid_requests_before_evaluation(self):
        _, clip = self.clip([0., 1.], [[0, 0, 0], [1, 0, 0]])
        cases = [dict(bones=['missing']), dict(bones=[]), dict(bones=['b1'], start=.5, end=.5),
                 dict(bones=['b1'], start=-1), dict(bones=['b1'], end=1.1),
                 dict(bones=['b1'], fps=float('nan')), dict(bones=['b1'], fps=0),
                 dict(bones=['b1'], fps=100000), dict(bones=['b1'], turn_threshold=-1)]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), patch('animation_motion_path.evaluate_animation') as evaluate:
                with self.assertRaises(ValueError):
                    sample_motion_path(self.rig, clip, **kwargs)
                evaluate.assert_not_called()

    def test_shared_evaluations_and_threshold_flags(self):
        _, clip = self.clip([0., 1.], [[0, 0, 0], [1, 0, 0]])
        from animation_motion_path import evaluate_animation
        with patch('animation_motion_path.evaluate_animation', wraps=evaluate_animation) as evaluate:
            result = sample_motion_path(self.rig, clip, ['b1', 'b2'], fps=4, speed_threshold=.5)
        self.assertEqual(evaluate.call_count, 5)
        self.assertEqual([(f['bone'], f['frame']) for f in result['flags'] if f['kind'] == 'speed'],
                         [(bone, frame) for bone in ('b1', 'b2') for frame in range(5)])


if __name__ == '__main__':
    unittest.main()
