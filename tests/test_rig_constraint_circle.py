import math
import tempfile
import unittest

from rig_animation import clip_from_poses, evaluate_animation
from rig_constraints import apply_constraints, constraint_order
from rig_errors import RigError
from rig_math import axis_angle, qangle, qmul
from rig_skeleton import neutral_pose
from rig_test_helpers import fixture


class CircularJointLimitsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)
        self.bone = next(b for b in self.rig.skeleton['bones'] if b['id'] == 'b1')
        self.rest = axis_angle([0, 0, 1], .7)
        self.bone['rest']['rotation'] = self.rest.tolist()
        self.axis = [1, 0, 0]

    def constraint(self, kind, lower, upper):
        return dict(schema_version=1, id='limit', bone='b1', type=kind, axis=self.axis,
                    minimum=math.radians(lower), maximum=math.radians(upper))

    def pose(self, degrees):
        pose = neutral_pose(self.rig.skeleton)
        pose['bones']['b1'] = {'rotation': qmul(self.rest, axis_angle(self.axis, math.radians(degrees))).tolist()}
        return pose

    def assert_rotation(self, actual, degrees):
        expected = qmul(self.rest, axis_angle(self.axis, math.radians(degrees)))
        self.assertLess(qangle(actual['bones']['b1']['rotation'], expected), 1e-8)

    def test_limits_and_tie_behavior(self):
        cases = [(0, 150, 170, 150), (0, 150, 180, 150), (0, 150, 190, 150),
                 (0, 180, 180, 180), (0, 180, 190, 180), (-180, 0, 172, -180),
                 (0, 150, 60, 60), (-90, 90, 120, 90), (-90, 90, -120, -90),
                 (-90, 90, 180, -90), (0, 0, 180, 0), (-180, 180, 180, 180)]
        for kind in ('hinge', 'swing-twist'):
            for lo, hi, angle, expected in cases:
                with self.subTest(kind=kind, limits=(lo, hi), angle=angle):
                    pose, _ = apply_constraints(self.rig.skeleton, self.pose(angle), [self.constraint(kind, lo, hi)])
                    self.assert_rotation(pose, expected)

    def test_clip_crosses_half_turn_with_turned_rest(self):
        for kind in ('hinge', 'swing-twist'):
            for lo, hi, start, end, expected in [(0, 150, 170, 190, 150),
                                                  (0, 180, 180, 190, 180),
                                                  (-180, 0, 172, 178, -180)]:
                with self.subTest(kind=kind, limits=(lo, hi)):
                    self.rig.manifest['controllers']['constraints'] = [self.constraint(kind, lo, hi)]
                    clip = clip_from_poses(self.rig, 'sweep', [0., 1.], [self.pose(start), self.pose(end)])
                    for t in (0., 1/3, .5, 2/3, 1.):
                        result = evaluate_animation(self.rig, clip, t)
                        self.assert_rotation(result['pose'], expected)
                        if (lo, hi) != (0, 180) or t > 0:
                            self.assertEqual(result['constraints_applied'][0]['constraint'], 'limit')

    def test_reject_out_of_range_angular_limits(self):
        for kind in ('hinge', 'swing-twist'):
            for lower, upper in ((0, 270), (-270, 0), (181, 181)):
                with self.subTest(kind=kind, limits=(lower, upper)):
                    with self.assertRaises(RigError) as error:
                        constraint_order(self.rig.skeleton, [self.constraint(kind, lower, upper)])
                    self.assertEqual(error.exception.report['code'], 'RIG_CONSTRAINT_RANGE')

    def test_swing_is_preserved_and_quaternion_sign_does_not_change_limit(self):
        swing = axis_angle([0, 1, 0], .3)
        twist = axis_angle(self.axis, math.radians(190))
        expected = qmul(self.rest, qmul(swing, axis_angle(self.axis, math.radians(150))))
        rotation = qmul(self.rest, qmul(swing, twist))
        for sign in (1, -1):
            pose = neutral_pose(self.rig.skeleton)
            pose['bones']['b1'] = {'rotation': (sign * rotation).tolist()}
            result, _ = apply_constraints(self.rig.skeleton, pose, [self.constraint('swing-twist', 0, 150)])
            self.assertLess(qangle(result['bones']['b1']['rotation'], expected), 1e-8)
