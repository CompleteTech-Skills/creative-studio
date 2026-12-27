"""Pose-space corrective evaluation on native skinned geometry."""
from copy import deepcopy
import math
import unittest

import numpy as np
from test_rig_skinning import bound_fixture
from rig_errors import RigError
from rig_math import axis_angle, qmul, quaternion
from rig_psd import evaluate_correctives
from rig_skeleton import neutral_pose, rotate_bone
from rig_skinning import evaluate_deformation


class CorrectiveTests(unittest.TestCase):
    def setUp(self):
        self.rig = bound_fixture()
        self.mesh = self.rig.geometry.meshes[0]
        self.delta = np.zeros_like(self.mesh.positions)
        self.delta[:, 2] = .4
        self.mesh.morphs['jaw'] = {'POSITION': self.delta.copy()}
        self.binding = {'bone': 'b1', 'target': 'strip::jaw', 'min_rad': 0., 'max_rad': 1.}
        self.pose = neutral_pose(self.rig.skeleton)

    def pose_at(self, angle):
        return rotate_bone(self.rig.skeleton, self.pose, 'b1', axis_angle([1, 0, 0], angle))

    def test_ramp_real_vertices_and_no_mutation(self):
        before = deepcopy(self.pose)
        for angle, expected in ((0, 0), (.5, .5), (1, 1), (1.5, 1)):
            pose = self.pose_at(angle)
            saved = deepcopy(pose)
            result = evaluate_correctives(self.rig, pose, [self.binding])
            self.assertEqual(pose, saved)
            self.assertAlmostEqual(result['morphs']['strip']['jaw'], expected)
            actual = evaluate_deformation(self.rig, result)['strip']['positions']
            base = evaluate_deformation(self.rig, pose)['strip']['positions']
            # The first two vertices are root-skinned, so their delta is unchanged by the jaw.
            np.testing.assert_allclose(actual[:2] - base[:2], self.delta[:2] * expected, atol=1e-12)
        self.assertEqual(self.pose, before)
        np.testing.assert_array_equal(self.mesh.morphs['jaw']['POSITION'], self.delta)

    def test_signed_twist_and_quaternion_sign(self):
        binding = {**self.binding, 'axis': [1, 0, 0]}
        for angle, expected in ((-.5, 0), (.5, .5), (1.3, 1)):
            pose = self.pose_at(angle)
            a = evaluate_correctives(self.rig, pose, [binding])
            pose['bones']['b1']['rotation'] = (-np.array(pose['bones']['b1']['rotation'])).tolist()
            b = evaluate_correctives(self.rig, pose, [binding])
            self.assertAlmostEqual(a['morphs']['strip']['jaw'], expected)
            self.assertAlmostEqual(b['morphs']['strip']['jaw'], expected)

    def test_perpendicular_half_turn_has_zero_twist_for_both_signs(self):
        self.rig.skeleton['bones'][1]['rest']['rotation'] = [.5, .5, .5, .5]
        binding = {**self.binding, 'axis': [1, 0, 0], 'min_rad': -1., 'max_rad': 0.}
        for rotation in ([.5, -.5, -.5, .5], [-.5, .5, .5, -.5]):
            with self.subTest(rotation=rotation):
                pose = neutral_pose(self.rig.skeleton)
                pose['bones']['b1'] = {'rotation': rotation}
                result = evaluate_correctives(self.rig, pose, [binding])
                self.assertEqual(result['morphs']['strip']['jaw'], 1.)

    def test_native_perpendicular_half_turn_at_identity_rest(self):
        rotation = axis_angle([1, 9, math.sqrt(174)], math.pi)
        binding = {**self.binding, 'axis': [9, -1, 0], 'max_rad': .1}
        for sign in (1, -1):
            with self.subTest(sign=sign):
                self.pose['bones']['b1'] = {'rotation': (sign * rotation).tolist()}
                result = evaluate_correctives(self.rig, self.pose, [binding])
                self.assertEqual(result['morphs']['strip']['jaw'], 0.)

    def test_half_turn_cancellation_in_rotated_rest_frame(self):
        self.rig.skeleton['bones'][1]['rest']['rotation'] = [.1, .3, .3, .9]
        # Rest times local half-turns about Z and about (0, .6, .8).
        for rotation in ([.3, -.1, .9, -.3], [.06, .46, .78, -.42]):
            for sign in (1, -1):
                pose = neutral_pose(self.rig.skeleton)
                pose['bones']['b1'] = {'rotation': [sign * x for x in rotation]}
                for axis, expected in (([1, 0, 0], 1.), ([0, 0, 1], 0.)):
                    with self.subTest(rotation=rotation, sign=sign, axis=axis):
                        binding = {**self.binding, 'axis': axis, 'min_rad': -1., 'max_rad': 0.}
                        result = evaluate_correctives(self.rig, pose, [binding])
                        self.assertEqual(result['morphs']['strip']['jaw'], expected)

    def test_tiny_uncancelled_scalar_and_projection_preserve_twist(self):
        binding = {**self.binding, 'axis': [0, 1, 0], 'min_rad': -math.pi, 'max_rad': 0.}
        self.pose['bones']['b1'] = {'rotation': [1., -1e-18, 0., 1e-18]}
        result = evaluate_correctives(self.rig, self.pose, [binding])
        self.assertAlmostEqual(result['morphs']['strip']['jaw'], .5)

    def test_half_turn_projection_distinguishes_cancellation_from_twist(self):
        component = 1 / math.sqrt(3)
        for sign in (1, -1):
            for vector, axis, expected in (
                    ([component] * 3, [1, 4, -5], 1.),
                    ([component] * 3, [1, 4, -5.000001], 0.),
                    ([1., 1e-18, 0.], [0, 1, 0], 0.)):
                with self.subTest(sign=sign, axis=axis):
                    binding = {**self.binding, 'axis': axis, 'min_rad': -1., 'max_rad': 0.}
                    pose = neutral_pose(self.rig.skeleton)
                    pose['bones']['b1'] = {'rotation': [sign * x for x in vector + [0.]]}
                    result = evaluate_correctives(self.rig, pose, [binding])
                    self.assertEqual(result['morphs']['strip']['jaw'], expected)

    def test_large_axis_matches_unit_axis_at_rest_and_in_motion(self):
        reference = {**self.binding, 'axis': [1, 0, 0]}
        large = {**self.binding, 'axis': [1e200, 0, 0]}
        for angle in (0., .5):
            with self.subTest(angle=angle):
                pose = self.pose_at(angle)
                expected = evaluate_correctives(self.rig, pose, [reference])
                actual = evaluate_correctives(self.rig, pose, [large])
                self.assertAlmostEqual(actual['morphs']['strip']['jaw'], angle)
                self.assertEqual(actual['morphs'], expected['morphs'])

    def test_shared_mesh_weights_do_not_spread_correctives(self):
        coat = deepcopy(self.mesh)
        coat.id = 'coat'
        coat.morphs.clear()
        self.rig.geometry.meshes.append(coat)
        self.rig.weights['coat'] = deepcopy(self.rig.weights['strip'])
        self.rig.weights['coat'].mesh = 'coat'
        pose = self.pose_at(.5)
        pose['morphs'] = dict.fromkeys(['strip', 'coat'], {})
        result = evaluate_correctives(self.rig, pose, [self.binding])
        self.assertAlmostEqual(result['morphs']['strip']['jaw'], .5)
        self.assertEqual(result['morphs']['coat'], {})
        self.assertEqual(pose['morphs'], {'strip': {}, 'coat': {}})
        actual = evaluate_deformation(self.rig, result)
        base = evaluate_deformation(self.rig, pose)
        np.testing.assert_allclose(actual['coat']['positions'], base['coat']['positions'])
        np.testing.assert_allclose(actual['strip']['positions'][:2] - base['strip']['positions'][:2],
                                   self.delta[:2] * .5, atol=1e-12)

    def test_shared_bones_and_morphs_remain_independent(self):
        pose = neutral_pose(self.rig.skeleton)
        pose['bones'] = pose['morphs'] = {}
        result = evaluate_correctives(self.rig, pose, [self.binding])
        self.assertEqual(result['bones'], {})
        self.assertEqual(pose['bones'], {})
        self.assertEqual(result['morphs']['strip']['jaw'], 0.)
        evaluate_deformation(self.rig, result)

    def test_rest_twist_is_zero_even_with_narrow_ramp(self):
        rest = [0.1, 0.11, 0.2, 0.9684523736353792]
        self.rig.skeleton['bones'][1]['rest']['rotation'] = rest
        binding = {**self.binding, 'axis': [0, 1, 0], 'max_rad': 1e-17}
        for rotation in (None, rest, [-x for x in rest]):
            pose = neutral_pose(self.rig.skeleton)
            if rotation is not None:
                pose['bones']['b1'] = {'rotation': rotation}
            with self.subTest(rotation=rotation):
                self.assertEqual(evaluate_correctives(self.rig, pose, [binding])['morphs']['strip']['jaw'], 0.)

        pose = neutral_pose(self.rig.skeleton)
        pose['bones']['b1'] = {'rotation': qmul(rest, axis_angle([0, 1, 0], 1e-12)).tolist()}
        binding['max_rad'] = 2e-12
        self.assertAlmostEqual(evaluate_correctives(self.rig, pose, [binding])['morphs']['strip']['jaw'], .5, delta=1e-4)

    def test_rest_is_not_normalized_twice(self):
        rest = [0.01, 0.74, 0.65, 0.17262676501632065]
        self.rig.skeleton['bones'][1]['rest']['rotation'] = rest
        normalized = quaternion(rest)
        binding = {**self.binding, 'axis': [0, 1, 0], 'max_rad': 1e-17}
        for rotation in (None, normalized.tolist(), (-normalized).tolist()):
            pose = neutral_pose(self.rig.skeleton)
            if rotation is not None:
                pose['bones']['b1'] = {'rotation': rotation}
            with self.subTest(rotation=rotation):
                result = evaluate_correctives(self.rig, pose, [binding])
                self.assertEqual(result['morphs']['strip']['jaw'], 0.)

    def test_ramp_with_span_beyond_float_range(self):
        for limit in (10**308, 1e308):
            binding = {**self.binding, 'min_rad': -limit, 'max_rad': limit}
            with self.subTest(endpoint_type=type(limit)):
                result = evaluate_correctives(self.rig, self.pose, [binding])
                self.assertEqual(result['morphs']['strip']['jaw'], .5)

    def test_local_rest_rotation_and_unsigned_distance(self):
        bone = self.rig.skeleton['bones'][1]
        bone['rest']['rotation'] = axis_angle([0, 0, 1], .6).tolist()
        pose = self.pose_at(.5)
        self.assertAlmostEqual(evaluate_correctives(self.rig, pose, [self.binding])['morphs']['strip']['jaw'], .5)
        binding = {**self.binding, 'axis': [1, 0, 0]}
        self.assertAlmostEqual(evaluate_correctives(self.rig, pose, [binding])['morphs']['strip']['jaw'], .5)

    def test_invalid_bindings_and_conflicts(self):
        for patch in ({'bone': 'absent'}, {'target': 'jaw'}, {'target': 'strip::missing'},
                      {'target': 'missing::jaw'}, {'target': 'strip::jaw::extra'},
                      {'min_rad': 1., 'max_rad': 1.}, {'min_rad': 2., 'max_rad': 1.},
                      {'min_rad': float('nan')}, {'max_rad': float('inf')},
                      {'axis': [0, 0, 0]}, {'axis': [float('nan'), 0, 0]}, {'axis': 'bad'},
                      {'max_rad': 10**400}):
            with self.subTest(patch=patch), self.assertRaises(RigError):
                evaluate_correctives(self.rig, self.pose, [{**self.binding, **patch}])
        with self.assertRaises(RigError):
            evaluate_correctives(self.rig, self.pose, [self.binding, self.binding])
        pose = deepcopy(self.pose); pose['morphs'] = {'strip': {'jaw': .2}}
        with self.assertRaises(RigError):
            evaluate_correctives(self.rig, pose, [self.binding])
        self.rig.manifest['facial'] = {'eyelids': [{'mesh': 'strip', 'morph': 'jaw'}]}
        with self.assertRaises(RigError):
            evaluate_correctives(self.rig, self.pose, [self.binding])

    def test_invalid_skeleton_cycle_is_rejected(self):
        self.rig.skeleton['bones'][0]['parent'] = 'b1'
        with self.assertRaises(RigError):
            evaluate_correctives(self.rig, self.pose, [self.binding])


if __name__ == '__main__':
    unittest.main()
