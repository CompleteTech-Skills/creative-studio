"""One-way rig animation to secondary spring-chain transfer."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_rig_spring import drive_spring_chain
from rig_animation import clip_from_poses
from rig_math import axis_angle
from rig_skeleton import neutral_pose, rotate_bone
from rig_test_helpers import fixture


class RigSpringDriverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)
        rest = neutral_pose(self.rig.skeleton)
        moved = rotate_bone(self.rig.skeleton, rest, 'b0', axis_angle([0, 0, 1], math.pi / 2))
        moved['bones']['b0']['translation'] = [1., 0., 0.]
        self.clip = clip_from_poses(self.rig, 'parent-motion', [0., 1.], [rest, moved], fps=12)
        self.times = np.linspace(0., 1., 31)
        self.rest_segments = [[0., -0.35, 0.], [0., -0.35, 0.]]
        self.options = dict(fps=30, substeps=4, stiffness=40., damping=5., drag=1.,
                            max_angle_rad=.65, gravity=(0., 0., 0.))

    def drive(self, clip=None, *, bone_id='b0', attachment_offset=(.2, 0., 0.), feedback=False,
              times=None):
        return drive_spring_chain(
            self.rig, clip or self.clip, bone_id=bone_id,
            attachment_offset=attachment_offset, times=self.times if times is None else times,
            rest_segments=self.rest_segments, solver_options=self.options, feedback=feedback)

    def test_stationary_control_and_moving_rotating_parent_with_offset(self):
        stationary = self.drive(clip=self.rig.clips['neutral'])
        moving = self.drive()
        fixed_root = np.asarray(stationary['positions'])[:, 0]
        np.testing.assert_allclose(fixed_root, np.broadcast_to(fixed_root[0], fixed_root.shape), atol=1e-12)
        roots = np.asarray(moving['positions'])[:, 0]
        self.assertGreater(np.linalg.norm(roots[-1] - roots[0]), .8)
        # A local X attachment offset rotates with the evaluated parent.
        np.testing.assert_allclose(roots[-1], [1., .2, 0.], atol=1e-10)
        tips = np.asarray(moving['positions'])[:, -1]
        self.assertGreater(np.linalg.norm(tips[-1] - tips[0]), .1)
        self.assertGreater(roots[1, 0] - tips[1, 0], .02)
        lengths = np.linalg.norm(np.diff(np.asarray(moving['positions']), axis=1), axis=2)
        np.testing.assert_allclose(lengths, .35, rtol=1e-10, atol=1e-12)

    def test_repeatability_and_upstream_motion_invalidation(self):
        first = self.drive()
        second = self.drive()
        np.testing.assert_array_equal(first['positions'], second['positions'])
        changed = deepcopy(self.clip)
        changed['tracks'][0]['values'][-1][0] += .25
        third = self.drive(changed)
        self.assertFalse(np.array_equal(first['positions'], third['positions']))
        self.assertNotEqual(first['record']['source_hash'], third['record']['source_hash'])
        self.assertEqual(first['record']['times'], list(self.times))
        self.assertEqual(first['record']['bone_id'], 'b0')
        self.assertEqual(first['record']['attachment_offset'], [.2, 0., 0.])

    def test_rejects_missing_bone_feedback_and_invalid_sampling(self):
        with self.assertRaises((ValueError, KeyError)):
            self.drive(bone_id='absent')
        with self.assertRaises(ValueError):
            self.drive(feedback=True)
        with self.assertRaises(ValueError):
            self.drive(times=np.linspace(0., 1., 10001))
        with self.assertRaises(ValueError):
            self.drive(times=[0., .5, .4, 1.])
        with self.assertRaises(ValueError):
            self.drive(times=[0., .4, 1.])
        with self.assertRaises(ValueError):
            self.drive(times=np.linspace(0., 1., 30))
        short = deepcopy(self.clip)
        short['duration'] = .5
        with self.assertRaises(ValueError):
            self.drive(short)


if __name__ == '__main__':
    unittest.main()
