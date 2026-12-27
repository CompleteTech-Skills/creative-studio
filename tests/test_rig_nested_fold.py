"""Regression for matched nonclosed chains with consecutive near-pi folds."""
import math
import unittest
from itertools import product

import numpy as np

from rig_ik import match_fk_to_ik, solve_ik
from rig_skeleton import evaluate_fk, neutral_pose
from rig_skinning import evaluate_deformation
from test_rig_fold_matching_boundaries import chain, quaternion, skinned_rig
from test_rig_math import chain_skeleton


class NestedFoldTests(unittest.TestCase):
    def test_equal_nested_folds_preserve_transforms_and_blended_geometry(self):
        skeleton = chain_skeleton(4)
        rig = skinned_rig(skeleton)
        for gap in (5e-9, 1e-3):
            for translation in ([0., 0., 0.], [3., -2., 5.]):
                with self.subTest(gap=gap, translation=translation):
                    pose = neutral_pose(skeleton)
                    pose['bones']['b0'] = dict(translation=translation, rotation=quaternion([.3, .2, 1], .61))
                    for name in ('b1', 'b2'):
                        pose['bones'][name] = dict(rotation=quaternion([1, 0, 0], math.pi-gap))
                    before = evaluate_fk(skeleton, pose)
                    vertices = evaluate_deformation(rig, pose)['boundary-mesh']['positions']
                    declaration = chain(4)
                    targets = match_fk_to_ik(skeleton, pose, declaration)
                    result = solve_ik(skeleton, pose, declaration, **targets)
                    after = evaluate_fk(skeleton, result.pose)
                    self.assertTrue(result.converged, result.report())
                    for name in before:
                        np.testing.assert_allclose(after[name], before[name], rtol=0, atol=1e-10)
                    np.testing.assert_allclose(evaluate_deformation(rig, result.pose)['boundary-mesh']['positions'], vertices, rtol=0, atol=1e-10)

    def test_unresolved_alignment_uses_solver(self):
        skeleton = chain_skeleton(4)
        pose = neutral_pose(skeleton)
        pose['bones']['b0'] = dict(translation=[3., -2., 5.], rotation=quaternion([.3, .2, 1], .61))
        for name in ('b1', 'b2'):
            pose['bones'][name] = dict(rotation=quaternion([1, 0, 0], math.pi-5e-8))
        declaration = chain(4)
        result = solve_ik(skeleton, pose, declaration, **match_fk_to_ik(skeleton, pose, declaration))
        self.assertGreater(result.iterations, 0)

    def test_changed_controls_and_constraints_still_apply(self):
        skeleton = chain_skeleton(4)
        pose = neutral_pose(skeleton)
        pose['bones']['b0'] = dict(rotation=quaternion([.3, .2, 1], .61))
        for name in ('b1', 'b2'):
            pose['bones'][name] = dict(rotation=quaternion([1, 0, 0], math.pi-5e-7))
        declaration = chain(4)
        targets = match_fk_to_ik(skeleton, pose, declaration)
        before = evaluate_fk(skeleton, pose)
        changed = dict(targets)
        changed['pole'] = (np.array(targets['pole']) + [0., .2, .3]).tolist()
        result = solve_ik(skeleton, pose, declaration, **changed)
        after = evaluate_fk(skeleton, result.pose)
        self.assertGreater(max(np.linalg.norm(after[name] - before[name]) for name in before), .01)
        changed = dict(targets)
        changed['target'] = (np.array(targets['target']) + [.1, 0., 0.]).tolist()
        result = solve_ik(skeleton, pose, declaration, **changed)
        self.assertGreater(result.iterations, 0)
        limit = dict(schema_version=1, id='bend-limit', bone='b1', type='hinge',
                     axis=[1, 0, 0], minimum=0., maximum=.4)
        result = solve_ik(skeleton, pose, declaration, **targets, constraints=[limit])
        self.assertTrue(any(item['constraint'] == 'bend-limit' for item in result.constraints_applied))
        actual = evaluate_fk(skeleton, result.pose)['b3'][:3, 3]
        self.assertAlmostEqual(result.residual_m, np.linalg.norm(actual - targets['target']), delta=1e-12)
        self.assertFalse(result.converged)

    def test_unequal_fold_uses_normal_solver_path(self):
        skeleton = chain_skeleton(4)
        pose = neutral_pose(skeleton)
        pose['bones']['b0'] = dict(rotation=quaternion([.3, .2, 1], .61))
        pose['bones']['b1'] = dict(rotation=quaternion([1, 0, 0], math.pi-.001))
        pose['bones']['b2'] = dict(rotation=quaternion([1, 0, 0], math.pi-.0002))
        declaration = chain(4)
        result = solve_ik(skeleton, pose, declaration, **match_fk_to_ik(skeleton, pose, declaration))
        self.assertGreater(result.iterations, 0)

    def test_small_first_bend_does_not_hide_later_pole_mismatch(self):
        skeleton = chain_skeleton(5)
        declaration = chain(5)
        h = 2**-10
        for shift, sign in product(range(3), (-1, 1)):
            with self.subTest(shift=shift, sign=sign):
                points = np.array([[0, 0, 0], [1, 2**-26, 0], [h, -h, 0],
                                   [0, 1 + h, sign * 2**-20], [1, 0, 0]])
                points = np.roll(points, shift, axis=1)
                pose = neutral_pose(skeleton)
                for i, offset in enumerate(np.diff(points, axis=0), 1):
                    pose['bones'][f'b{i}'] = dict(translation=offset.tolist())
                controls = match_fk_to_ik(skeleton, pose, declaration)
                np.testing.assert_array_equal(controls['pole'], np.roll([0., 1., 0.], shift))
                before = evaluate_fk(skeleton, pose)['b2'][:3, 3]
                result = solve_ik(skeleton, pose, declaration, **controls)
                after = evaluate_fk(skeleton, result.pose)['b2'][:3, 3]
                self.assertGreater(np.linalg.norm(after - before), .0009)
                self.assertGreater(result.iterations, 0)

    def test_oblique_small_first_bend_does_not_hide_later_pole_mismatch(self):
        skeleton = chain_skeleton(5)
        declaration = chain(5)
        h = 2**-10
        basis = np.array([[1., 2., 2.], [2., 1., -2.], [-2., 2., -1.]])
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                points = np.array([[0, 0, 0], [1, 2**-26, 0], [h, -h, 0],
                                   [0, 1 + h, sign * 2**-23], [1, 0, 0]]) @ basis
                pose = neutral_pose(skeleton)
                for i, offset in enumerate(np.diff(points, axis=0), 1):
                    pose['bones'][f'b{i}'] = dict(translation=offset.tolist())
                controls = match_fk_to_ik(skeleton, pose, declaration)
                np.testing.assert_array_equal(controls['pole'], basis[1])
                before = evaluate_fk(skeleton, pose)['b2'][:3, 3]
                result = solve_ik(skeleton, pose, declaration, **controls)
                after = evaluate_fk(skeleton, result.pose)['b2'][:3, 3]
                self.assertGreater(np.linalg.norm(after - before), .00033)
                self.assertGreater(result.iterations, 0)

    def test_long_parallel_offsets_do_not_hide_later_pole_mismatch(self):
        skeleton = chain_skeleton(4)
        declaration = chain(4)
        for shift, sign in product(range(3), (-1, 1)):
            with self.subTest(shift=shift, sign=sign):
                points = np.roll([[0, 0, 0], [0, 2**20, 0], [2, 0, sign * 2**-10],
                                  [4, 0, 0]], shift, axis=1)
                pose = neutral_pose(skeleton)
                for i, offset in enumerate(np.diff(points, axis=0), 1):
                    pose['bones'][f'b{i}'] = dict(translation=offset.tolist())
                controls = match_fk_to_ik(skeleton, pose, declaration)
                np.testing.assert_array_equal(controls['pole'], np.roll([0., 4., 0.], shift))
                normal = (2 + shift) % 3
                before = evaluate_fk(skeleton, pose)['b2'][:3, 3]
                self.assertEqual(before[normal], sign * 2**-10)
                result = solve_ik(skeleton, pose, declaration, **controls)
                after = evaluate_fk(skeleton, result.pose)['b2'][:3, 3]
                self.assertAlmostEqual(after[normal], 0., delta=1e-8)
                self.assertGreater(result.iterations, 0)

    def test_oblique_parallel_offsets_do_not_hide_pole_mismatch(self):
        skeleton = chain_skeleton(4)
        declaration = chain(4)
        normal = np.array([-2., 2., -1.]) / 3
        scale = 2**20
        for h in (-2**-12, 2**-12):
            with self.subTest(h=h):
                points = np.array([[0, 0, 0], [scale, 2*scale, 2*scale],
                                   [2-2*h, 1+2*h, -2-h], [4, 2, -4]])
                pose = neutral_pose(skeleton)
                for i, offset in enumerate(np.diff(points, axis=0), 1):
                    pose['bones'][f'b{i}'] = dict(translation=offset.tolist())
                controls = match_fk_to_ik(skeleton, pose, declaration)
                np.testing.assert_allclose(controls['pole'], [2., 4., 4.], rtol=0, atol=1e-12)
                before = evaluate_fk(skeleton, pose)['b2'][:3, 3]
                self.assertAlmostEqual(np.dot(before, normal), 3*h, delta=1e-12)
                result = solve_ik(skeleton, pose, declaration, **controls)
                after = evaluate_fk(skeleton, result.pose)['b2'][:3, 3]
                self.assertAlmostEqual(np.dot(after, normal), 0., delta=1e-8)
                self.assertGreater(result.iterations, 0)

    def test_two_distant_neighbors_do_not_hide_pole_mismatch(self):
        a = 2**20 * np.array([1., 2., 2.])
        b = np.array([4., 2., -4.])
        normal = np.array([-2., 2., -1.])
        for h, distant_joint in product((-2**-12, 2**-12), (False, True)):
            with self.subTest(h=h, distant_joint=distant_joint):
                c = 2*a + b + h*normal
                # The longer chain also separates the joint from the pole
                # along the axis, so even pole minus joint is a long offset.
                joint = b - a/2 if distant_joint else b
                prefix = [[0, 0, 0], a, b, a] if distant_joint else [[0, 0, 0], a]
                points = prefix + [joint, c, joint]
                if distant_joint:
                    points.extend([a, b])
                skeleton = chain_skeleton(len(points))
                declaration = chain(len(points))
                pose = neutral_pose(skeleton)
                for i, offset in enumerate(np.diff(points, axis=0), 1):
                    pose['bones'][f'b{i}'] = dict(translation=offset.tolist())
                controls = match_fk_to_ik(skeleton, pose, declaration)
                np.testing.assert_allclose(controls['pole'], [2., 4., 4.], rtol=0, atol=1e-12)
                result = solve_ik(skeleton, pose, declaration, **controls)
                after = evaluate_fk(skeleton, result.pose)[f'b{len(prefix)}'][:3, 3]
                self.assertAlmostEqual(np.dot(after - joint, normal / 3), 3*h, delta=1e-8)
                self.assertGreater(result.iterations, 0)

    def test_translated_resolved_pole_mismatch_uses_solver(self):
        skeleton = chain_skeleton(4)
        declaration = chain(4)
        h = 2**-24
        for shift, translation in product(range(3), (0., 2**22, -2**22)):
            with self.subTest(shift=shift, translation=translation):
                pose = neutral_pose(skeleton)
                pose['bones']['b0'] = dict(translation=np.roll([translation, 0., 0.], shift).tolist())
                pose['bones']['b1'] = dict(translation=np.roll([0., 1., 0.], shift).tolist())
                pose['bones']['b2'] = dict(translation=np.roll([0., -1., h], shift).tolist())
                pose['bones']['b3'] = dict(translation=np.roll([.25, 1., -h], shift).tolist())
                targets = match_fk_to_ik(skeleton, pose, declaration)
                result = solve_ik(skeleton, pose, declaration, **targets)
                self.assertGreater(result.iterations, 0)
                before = evaluate_fk(skeleton, pose)['b1'][:3, 3]
                after = evaluate_fk(skeleton, result.pose)['b1'][:3, 3]
                self.assertGreater(np.linalg.norm(after - before), .1)

    def test_constraint_miss_continues_fabrik(self):
        skeleton = chain_skeleton(4)
        pose = neutral_pose(skeleton)
        for name in ('b1', 'b2'):
            pose['bones'][name] = dict(rotation=quaternion([1, 0, 0], math.pi-.001))
        declaration = chain(4)
        declaration['tolerance'] = 1e-5
        limit = dict(schema_version=1, id='root-hinge', bone='b0', type='hinge',
                     axis=[1, 0, 0], minimum=.001, maximum=.001)
        targets = match_fk_to_ik(skeleton, pose, declaration)
        self.assertEqual(solve_ik(skeleton, pose, declaration, **targets).iterations, 0)
        result = solve_ik(skeleton, pose, declaration, **targets, constraints=[limit])
        self.assertTrue(result.converged, result.report())
        self.assertGreaterEqual(result.iterations, 2)
        self.assertLessEqual(result.iterations, declaration['iterations'])
        self.assertLessEqual(result.residual_m, declaration['tolerance'])

    def test_travelled_match_uses_world_residual_and_active_pole_cutoff(self):
        skeleton = chain_skeleton(4)
        pose = neutral_pose(skeleton)
        pose['bones']['b0'] = dict(translation=[8, 0, 0])
        pose['bones']['b1'] = dict(translation=[0, -1.000001, 0])
        pose['bones']['b2'] = dict(translation=[.001, 1.000001, 0])
        pose['bones']['b3'] = dict(translation=[.999, 0, 0])
        declaration = chain(4)
        declaration['pole'] = [0, -1, 0]
        controls = match_fk_to_ik(skeleton, pose, declaration)
        result = solve_ik(skeleton, pose, declaration, controls['target'], contact_pose=pose)
        self.assertTrue(result.converged, result.report())
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.residual_m, 0.)
        # The second pole projection is resolved at the ordinary cutoff
        # but must use FABRIK's fallback at the larger cutoff.
        result = solve_ik(skeleton, pose, declaration, **controls, pole_cutoff=1e-5)
        self.assertGreater(result.iterations, 0)
        self.assertGreater(np.linalg.norm(evaluate_fk(skeleton, result.pose)['b2'][:3, 3]
                                          - evaluate_fk(skeleton, pose)['b2'][:3, 3]), 1.)

    def test_sub_cutoff_pole_projection_uses_fabrik_fallback(self):
        skeleton = chain_skeleton(4)
        pose = neutral_pose(skeleton)
        pose['bones']['b1'] = dict(translation=[0, -1.000000001, 0])
        pose['bones']['b2'] = dict(translation=[.001, 1.000000001, 0])
        pose['bones']['b3'] = dict(translation=[.999, 0, 0])
        declaration = chain(4)
        controls = match_fk_to_ik(skeleton, pose, declaration)
        world = evaluate_fk(skeleton, pose)
        before = world['b2'][:3, 3]
        origin = world['b1'][:3, 3]
        axis = world['b3'][:3, 3] - origin
        axis /= np.linalg.norm(axis)
        pole_delta = np.array(controls['pole']) - origin
        pole_projection = pole_delta - axis * np.dot(pole_delta, axis)
        self.assertGreater(np.linalg.norm(pole_projection), 0.)
        self.assertLess(np.linalg.norm(pole_projection), 1e-8)
        result = solve_ik(skeleton, pose, declaration, **controls)
        after = evaluate_fk(skeleton, result.pose)['b2'][:3, 3]
        self.assertGreater(result.iterations, 0)
        self.assertGreater(np.linalg.norm(after - before), 1.)
        self.assertLess(np.dot(after - origin, pole_projection), 0.)

    def test_uncertain_joint_projection_length_uses_solver(self):
        skeleton = chain_skeleton(4)
        declaration = chain(4)
        pose = neutral_pose(skeleton)
        translation = 2.**27
        delta = math.ulp(translation)
        pose['bones']['b0'] = dict(translation=[0, translation, 0])
        pose['bones']['b1'] = dict(translation=[1, delta, 0])
        pose['bones']['b2'] = dict(translation=[-.999, -delta, 0])
        pose['bones']['b3'] = dict(translation=[.999, -.5, 0])
        controls = match_fk_to_ik(skeleton, pose, declaration)
        # The first joint lies one world-coordinate step above the X axis.
        world = evaluate_fk(skeleton, pose)
        self.assertEqual(world['b1'][1, 3] - world['b2'][1, 3], delta)
        result = solve_ik(skeleton, pose, declaration, **controls)
        self.assertGreater(result.iterations, 0)

    def test_uncertain_pole_projection_length_uses_solver(self):
        skeleton = chain_skeleton(4)
        declaration = chain(4)
        pose = neutral_pose(skeleton)
        translation = 2.**27
        delta = math.ulp(translation)
        pose['bones']['b0'] = dict(translation=[0, translation, 0])
        pose['bones']['b1'] = dict(translation=[0, -1-delta, 0])
        pose['bones']['b2'] = dict(translation=[.001, 1+delta, 0])
        pose['bones']['b3'] = dict(translation=[.999, 0, 0])
        controls = match_fk_to_ik(skeleton, pose, declaration)
        # The nominal projection exceeds the cutoff but loses its direction
        # within the resolution of the two world-space Y coordinates.
        world = evaluate_fk(skeleton, pose)
        separation = controls['pole'][1] - world['b1'][1, 3]
        self.assertEqual(separation, delta)
        self.assertGreater(separation / math.hypot(1, 1+delta), 1e-8)
        result = solve_ik(skeleton, pose, declaration, **controls)
        self.assertGreater(result.iterations, 0)

    def admitted_seed(self, skeleton, z, gap=.001, stretch=1.):
        # The second joint is one world-coordinate step out of the pole
        # plane. This qualifies for preservation, but a pole sweep moves it.
        pose = neutral_pose(skeleton)
        dz = math.ulp(z)
        pose['bones']['b0'] = dict(translation=[0, 0, z])
        pose['bones']['b1'] = dict(translation=[0, -2, 0])
        pose['bones']['b2'] = dict(translation=[gap, 2, dz], scale=[1, 1, stretch])
        pose['bones']['b3'] = dict(translation=[1-gap, 0, -dz/stretch])
        declaration = chain(4)
        controls = match_fk_to_ik(skeleton, pose, declaration)
        self.assertEqual(solve_ik(skeleton, pose, declaration, **controls).iterations, 0)
        return pose, declaration, controls

    def test_shared_neighbor_rounding_cannot_hide_pole_mismatch(self):
        skeleton = chain_skeleton(4)
        z = 2.**38
        pose, declaration, controls = self.admitted_seed(skeleton, z, gap=1/64)
        # At b2 the plane weights of b1, pole and b3 are -63, 126 and
        # 1 divided by 64. Including b2 allows just under four steps.
        for steps in (4, 7):
            with self.subTest(steps=steps):
                dz = steps * math.ulp(z)
                pose['bones']['b2']['translation'][2] = dz
                pose['bones']['b3']['translation'][2] = -dz
                self.assertEqual(match_fk_to_ik(skeleton, pose, declaration), controls)
                self.assertEqual(evaluate_fk(skeleton, pose)['b2'][2, 3], z + dz)
                result = solve_ik(skeleton, pose, declaration, **controls)
                self.assertGreater(result.iterations, 0)
                self.assertEqual(evaluate_fk(skeleton, result.pose)['b2'][2, 3], z)

    def test_aim_failure_on_admitted_seed_retries_from_original_pose(self):
        skeleton = chain_skeleton(5)
        skeleton['bones'][4]['parent'] = 'b2'
        pose, declaration, controls = self.admitted_seed(skeleton, 2.**28)
        head = evaluate_fk(skeleton, pose)['b4'][:3, 3]
        aim = dict(schema_version=1, id='aim', bone='b4', type='aim',
                   axis=[0, 1, 0], point=head.tolist())
        result = solve_ik(skeleton, pose, declaration, **controls, constraints=[aim])
        self.assertGreater(result.iterations, 0)
        self.assertTrue(result.converged, result.report())
        self.assertGreater(np.linalg.norm(evaluate_fk(skeleton, result.pose)['b4'][:3, 3] - head), 1e-8)

    def test_trial_endpoint_shear_retries_with_corrected_parent(self):
        skeleton = chain_skeleton(4)
        z = 2.**32
        pose, declaration, controls = self.admitted_seed(skeleton, z, stretch=2.)
        # The desired world rotation shears the endpoint under the seed's
        # stretch. FABRIK turns the parent into alignment with that goal.
        controls['orientation'] = quaternion([0, -1, 0], math.atan2(math.ulp(z), .999))
        result = solve_ik(skeleton, pose, declaration, **controls)
        self.assertGreater(result.iterations, 0)
        self.assertTrue(result.converged, result.report())

    def test_trial_orientation_miss_retries_with_locked_endpoint(self):
        skeleton = chain_skeleton(4)
        z = 2.**36
        pose, declaration, controls = self.admitted_seed(skeleton, z, gap=.009)
        controls['orientation'] = quaternion([0, -1, 0], math.atan2(math.ulp(z), .991))
        lock = dict(schema_version=1, id='lock', bone='b3', type='locked')
        result = solve_ik(skeleton, pose, declaration, **controls, constraints=[lock])
        self.assertTrue(result.converged, result.report())
        self.assertGreater(result.iterations, 0)

    def test_trial_aim_failure_retries_and_normal_failure_propagates(self):
        from rig_errors import RigError
        skeleton = chain_skeleton(5)
        skeleton['bones'][4]['parent'] = 'b2'
        pose = neutral_pose(skeleton)
        pose['bones']['b1'] = dict(translation=[0, -2**28, 0])
        pose['bones']['b2'] = dict(translation=[2**17, 2**28, 2**-20])
        pose['bones']['b3'] = dict(translation=[2**27-2**17, 0, -2**-20])
        declaration = chain(4)
        controls = match_fk_to_ik(skeleton, pose, declaration)
        aim = dict(schema_version=1, id='aim', bone='b4', type='aim',
                   axis=[0, 1, 0], point=[2**17, 1, 2**-20])
        result = solve_ik(skeleton, pose, declaration, **controls, constraints=[aim])
        self.assertGreater(result.iterations, 0)
        self.assertGreater(np.linalg.norm(evaluate_fk(skeleton, result.pose)['b4'][:3, 3]
                                          - aim['point']), 1e-8)
        aim['bone'] = 'b0'
        aim['point'] = [0, 0, 0]
        with self.assertRaises(RigError) as error:
            solve_ik(skeleton, pose, declaration, **controls, constraints=[aim])
        self.assertEqual(error.exception.report['code'], 'RIG_AIM_TARGET')
