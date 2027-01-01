from copy import deepcopy
import tempfile
import unittest
import numpy as np
from rig_test_helpers import fixture
from rig_animation import clip_from_poses
from rig_skeleton import neutral_pose, evaluate_fk
from rig_errors import RigError
from animation3d_motion_match import MotionIndex


class MotionMatchingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)
        a = neutral_pose(self.rig.skeleton)
        b = deepcopy(a)
        b['bones']['b0'] = {'translation': [1., 0., 0.]}
        self.walk = clip_from_poses(self.rig, 'walk', [0., 1.], [a, b], fps=10)
        self.idle = clip_from_poses(self.rig, 'idle', [0., 1.], [a, a], fps=10)

    def index(self, clips=None, **kwargs):
        kwargs.setdefault('feet', ('b1', 'b2'))
        return MotionIndex(self.rig, clips or [self.walk, self.idle], pelvis='b0', **kwargs)

    def test_features_and_endpoint(self):
        index = self.index()
        row = index.features[index.identities.index(('walk', 5))]
        np.testing.assert_allclose(row[:3], [1, 0, 0], atol=1e-8)
        np.testing.assert_allclose(row[15:], [.2, 0, 0, .4, 0, 0], atol=1e-8)
        end = index.features[index.identities.index(('walk', 10))]
        np.testing.assert_allclose(end[15:], np.zeros(6), atol=1e-8)
        np.testing.assert_allclose(end[:3], [1, 0, 0], atol=1e-8)

    def test_brute_force_ties_and_walk(self):
        index = self.index()
        query = index.features[index.identities.index(('walk', 3))].copy()
        costs = np.sum(((index.features - query) / index.scales) ** 2, axis=1)
        expected = min(range(len(costs)), key=lambda i: (costs[i], *index.identities[i]))
        result = index.match(query, blend_duration_s=.25)
        self.assertEqual((result.clip_id, result.frame_index), index.identities[expected])
        self.assertEqual(result.clip_id, 'walk')
        self.assertEqual(result.blend_duration_s, .25)
        self.assertLess(min(costs[i] for i, x in enumerate(index.identities) if x[0] == 'walk'),
                        min(costs[i] for i, x in enumerate(index.identities) if x[0] == 'idle'))
        only_idle = self.index([self.idle])
        self.assertTrue(np.isfinite(only_idle.scales).all())
        self.assertEqual(only_idle.match(only_idle.features[0]).frame_index, 0)

    def test_animated_foot_and_clamped_trajectory(self):
        start = neutral_pose(self.rig.skeleton)
        end = deepcopy(start)
        rest = next(b['rest']['translation'] for b in self.rig.skeleton['bones'] if b['id'] == 'b1')
        end['bones']['b1'] = {'translation': [rest[0] + 1, rest[1], rest[2]]}
        clip = clip_from_poses(self.rig, 'foot', [0., 1.], [start, end], fps=10)
        index = self.index([clip])
        row = index.features[5]
        initial = evaluate_fk(self.rig.skeleton, start)
        final = evaluate_fk(self.rig.skeleton, end)
        delta = (final['b1'][:3, 3] - final['b0'][:3, 3]) - (initial['b1'][:3, 3] - initial['b0'][:3, 3])
        np.testing.assert_allclose(row[3:6], initial['b1'][:3, 3] - initial['b0'][:3, 3] + .5 * delta)
        np.testing.assert_allclose(row[6:9], delta, atol=1e-8)
        np.testing.assert_allclose(row[15:], 0, atol=1e-8)

    def test_rejections(self):
        with self.assertRaises(ValueError): self.index(feet=('missing', 'b2'))
        bad = deepcopy(self.walk); bad['rig_id'] = 'another'
        with self.assertRaises(RigError): self.index([bad])
        with self.assertRaises(ValueError): self.index(max_frames=2)
        with self.assertRaises(ValueError): self.index([self.walk, self.walk])
        with self.assertRaises(ValueError): self.index().match([float('nan')]*21)
