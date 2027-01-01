from copy import deepcopy
import tempfile
import unittest

import numpy as np
from rig_test_helpers import fixture
from rig_animation import clip_from_poses, evaluate_animation, validate_animation
from rig_skeleton import neutral_pose, evaluate_fk
from rig_footskate import cleanup_footskate


class FootskateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)
        poses = []
        for x in (0., .2):
            pose = neutral_pose(self.rig.skeleton)
            pose['bones']['b0'] = {'translation': [x, 0., 0.]}
            poses.append(pose)
        self.clip = clip_from_poses(self.rig, 'slide', [0., 1.], poses, fps=20)
        self.chain = self.rig.manifest['controllers']['ik'][0]

    def position(self, clip, t):
        pose = evaluate_animation(self.rig, clip, t)['pose']
        return evaluate_fk(self.rig.skeleton, pose)['b2'][:3, 3]

    def test_stance_and_swing(self):
        original = deepcopy(self.clip); chain = deepcopy(self.chain)
        result = cleanup_footskate(self.rig, self.clip, self.chain, [(0.25, 0.75)], floor_y=1.5, blend_frames=2)
        cleaned = result['clip']; validate_animation(self.rig, cleaned)
        self.assertEqual(self.clip, original); self.assertEqual(self.chain, chain)
        self.assertGreater(np.linalg.norm((self.position(self.clip, .75)-self.position(self.clip, .25))[[0, 2]]), .05)
        anchor = self.position(cleaned, .25)
        for t in np.linspace(.25, .75, 11):
            p = self.position(cleaned, float(t))
            self.assertLessEqual(np.linalg.norm((p-anchor)[[0, 2]]), .002)
            self.assertGreaterEqual(p[1], 1.5-1e-8)
        for t in (0., .1, .9, 1.):
            np.testing.assert_allclose(self.position(cleaned, t), self.position(self.clip, t), atol=1e-8)
        for t in (.2, .8):
            source = self.position(self.clip, t)
            corrected = self.position(cleaned, t)
            self.assertGreater(np.linalg.norm(corrected-source), .01)
            self.assertLess(np.linalg.norm(corrected-source), .5)
        measured = max(np.linalg.norm((self.position(cleaned, float(t))-np.array(result['windows'][0]['target']))[[0, 2]]) for t in np.linspace(.25, .75, 11))
        self.assertAlmostEqual(result['windows'][0]['max_drift_m'], measured)
        self.assertLessEqual(result['windows'][0]['max_drift_m'], .002)
        self.assertEqual(result['unreachable'], [])

    def test_bad_intervals_and_unreachable(self):
        for intervals in ([(-.1, .5)], [(.5, .5)], [(.2, .6), (.5, .8)], [(.2, .5), (.5, .8)], [(0., float('nan'))]):
            with self.subTest(intervals=intervals), self.assertRaises(ValueError):
                cleanup_footskate(self.rig, self.clip, self.chain, intervals)
        untouched = cleanup_footskate(self.rig, self.clip, self.chain, [])
        self.assertEqual(untouched['clip'], self.clip)
        self.assertIsNot(untouched['clip'], self.clip)
        result = cleanup_footskate(self.rig, self.clip, self.chain, [(.25, .75)], floor_y=10.)
        self.assertTrue(result['unreachable'])
        self.assertGreater(result['windows'][0]['max_pin_error_m'], 1.)
