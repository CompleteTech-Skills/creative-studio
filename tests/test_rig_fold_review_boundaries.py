import math
import unittest
from copy import deepcopy
import numpy as np
from rig_errors import RigError
from rig_ik import solve_ik
from rig_skeleton import evaluate_fk,neutral_pose
from test_rig_math import chain_skeleton
from test_rig_fold_matching_boundaries import chain


def closed(solver, *, parent_scale, first, origin=(0.,0.,0.), root_scale=(1.,1.,1.)):
    count = 3 if solver == 'two-bone' else 5
    skeleton = chain_skeleton(count+1)
    pose = neutral_pose(skeleton)
    pose['bones']['b0'] = dict(scale=list(parent_scale), translation=list(origin))
    pose['bones']['b1'] = dict(translation=[0.,0.,0.], scale=list(root_scale))
    first = np.array(first)
    side = np.array([0.,0.,1.])
    offsets = [first,-first] if count == 3 else [first,side,-first,-side]
    for idx, offset in enumerate(offsets,2):
        pose['bones'][f'b{idx}'] = dict(translation=offset.tolist())
    declaration = chain(count)
    declaration.update(solver=solver,bones=[f'b{i}' for i in range(1,count+1)])
    return skeleton,pose,declaration


class FoldReview(unittest.TestCase):
    def test_axial_turn_preserves_small_parent_axes(self):
        skeleton = chain_skeleton(41)
        pose = neutral_pose(skeleton)
        for i in range(38):
            transverse = 1e-7 if i < 3 else 1.
            pose['bones'][f'b{i}'] = dict(translation=[0., 0., 0.],
                                         scale=[1e8, transverse, transverse])
        pose['bones']['b38'] = dict(translation=[0., 0., 0.], scale=[1., 1e8, 1e8])
        pose['bones']['b39'] = dict(translation=[0., 1e8, 0.])
        pose['bones']['b40'] = dict(translation=[0., -1e8, 0.])
        declaration = chain(3)
        declaration.update(bones=['b38', 'b39', 'b40'], solver='two-bone')
        result = solve_ik(skeleton, pose, declaration, [0., 0., 0.], pole=[0., 0., 1.])
        self.assertTrue(result.converged, result.report())
        world = evaluate_fk(skeleton, result.pose)
        np.testing.assert_allclose(world['b39'][:3, 3], [0., 0., 1e-5], atol=1e-18, rtol=0.)
        np.testing.assert_allclose(world['b40'][:3, 3], 0., atol=1e-18, rtol=0.)

    def test_fold_reports_unavoidable_branch_overflow_only_for_rigid_matches(self):
        pin = dict(schema_version=1, id='pin', bone='branch', type='translation',
                   minimum=0, maximum=0)
        for solver in ('two-bone', 'fabrik'):
            for pinned in (False, True):
                with self.subTest(solver=solver, pinned=pinned):
                    skeleton, pose, declaration = closed(
                        solver, parent_scale=[2, 2, 2], first=[1, 1, 0])
                    # Every rigid turn puts the full diagonal on Y. If a
                    # limit fixes the first branch, FK fails on the second.
                    names = ['branch', 'free'] if pinned else ['branch']
                    for name in names:
                        skeleton['bones'].append(dict(skeleton['bones'][2], id=name))
                        pose['bones'][name] = dict(translation=[8e307, 8e307, 0.])
                    with self.assertRaises(RigError) as caught:
                        solve_ik(skeleton, pose, declaration, [0, 0, 0], pole=[0, 1, 0],
                                 constraints=[pin] if pinned else [])
                    self.assertEqual(caught.exception.report['code'], 'RIG_NONFINITE')
                    self.assertEqual(caught.exception.report['asset'], names[-1])

            # The seed still fits, but distinct stretches only allow signed
            # axis permutations. None maps this diagonal onto a single axis.
            with self.subTest(solver=solver, shear=True):
                skeleton, pose, declaration = closed(
                    solver, parent_scale=[2, 3, 4], first=[1, 1, 0])
                skeleton['bones'].append(dict(skeleton['bones'][2], id='branch'))
                pose['bones']['branch'] = dict(translation=[5.5e307, 5.5e307, 0.])
                with self.assertRaises(RigError) as caught:
                    solve_ik(skeleton, pose, declaration, [0, 0, 0], pole=[0, 1, 0])
                self.assertEqual(caught.exception.report['code'], 'RIG_SHEAR')

    def test_fold_reports_unavoidable_root_overflow(self):
        # The seed splits its stretched X column across two coordinates.
        # Steering that column onto Y exceeds float range for every twist.
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                skeleton, pose, declaration = closed(
                    solver, parent_scale=[2, 2, 2], root_scale=[1e308, 1, 1],
                    first=[1e-308, 0, 0])
                pose['bones']['b1']['rotation'] = [0., 0., math.sin(math.pi / 8), math.cos(math.pi / 8)]
                with self.assertRaises(RigError) as caught:
                    solve_ik(skeleton, pose, declaration, [0, 0, 0], pole=[0, 1, 0])
                self.assertEqual(caught.exception.report['code'], 'RIG_NONFINITE')
                self.assertEqual(caught.exception.report['asset'], 'b1')

    def test_fold_turn_clamps_branch_before_fk_and_retries_remaining_overflow(self):
        limit = dict(schema_version=1, id='pin', bone='branch', type='translation',
                     minimum=0, maximum=0)
        for solver in ('two-bone', 'fabrik'):
            for extra_branch in (False, True):
                with self.subTest(solver=solver, extra_branch=extra_branch):
                    skeleton, pose, declaration = closed(
                        solver, parent_scale=[2, 2, 2], first=[1, 1, 0])
                    skeleton['bones'].append(dict(skeleton['bones'][2], id='branch'))
                    # Parallel to the first segment, this offset overflows Y
                    # for every twist until the local limit restores rest.
                    pose['bones']['branch'] = dict(translation=[8e307, 8e307, 0.])
                    if extra_branch:
                        # The shortest swing also overflows X here. A twist
                        # can share this unconstrained offset between X and Z.
                        skeleton['bones'].append(dict(skeleton['bones'][2], id='free'))
                        pose['bones']['free'] = dict(translation=[8e307, -8e307, 0.])
                    original = deepcopy(pose)
                    result = solve_ik(skeleton, pose, declaration, [0, 0, 0], pole=[0, 1, 0],
                                      constraints=[limit])
                    self.assertEqual(pose, original)
                    self.assertTrue(result.converged, result.report())
                    self.assertEqual(result.constraints_applied,
                                     [dict(constraint='pin', bone='branch', type='translation')])
                    self.assertEqual(result.pose['bones']['branch']['translation'], [0, 1, 0])
                    world = evaluate_fk(skeleton, result.pose)
                    np.testing.assert_allclose(world['b2'][:3, 3], [0, math.sqrt(8), 0], atol=1e-12, rtol=0.)
                    np.testing.assert_allclose(world[declaration['bones'][-1]][:3, 3], 0., atol=1e-12, rtol=0.)
                    if extra_branch:
                        self.assertAlmostEqual(math.hypot(*(world['free'][:3, 3] / 1e308)), 1.6 * math.sqrt(2))

    def test_carried_fold_limits_repair_overflowing_ancestors(self):
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                skeleton = chain_skeleton(5)
                pose = neutral_pose(skeleton)
                for index, translation in enumerate(([1e308, 0, 0], [1e308, 1, 0],
                                                     [-1e308, 1, 0], [0, 1, 0], [0, -1, 0])):
                    pose['bones'][f'b{index}'] = dict(translation=translation)
                original = deepcopy(pose)
                declaration = chain(3)
                declaration.update(bones=['b2', 'b3', 'b4'], solver=solver, pole=[0, 2, 1])
                limits = [dict(schema_version=1, id=f'pin{i}', bone=f'b{i}', type='translation',
                               minimum=0, maximum=0) for i in (1, 2)]
                result = solve_ik(skeleton, pose, declaration, [1e308, 2, 0],
                                  contact_pose=pose, constraints=limits)
                self.assertEqual(pose, original)
                self.assertTrue(result.converged, result.report())
                self.assertEqual([item['constraint'] for item in result.constraints_applied], ['pin1', 'pin2'])
                for i in (1, 2):
                    self.assertEqual(result.pose['bones'][f'b{i}']['translation'], [0, 1, 0])
                world = evaluate_fk(skeleton, result.pose)
                np.testing.assert_allclose(world['b3'][:3, 3], [1e308, 2, 1], atol=1e-12, rtol=0)
                np.testing.assert_allclose(world['b4'][:3, 3], [1e308, 2, 0], atol=1e-12, rtol=0)
                # Limiting the chain root alone leaves its parent out of range.
                with self.assertRaises(RigError) as caught:
                    solve_ik(skeleton, pose, declaration, [1e308, 2, 0],
                             contact_pose=pose, constraints=limits[1:])
                self.assertEqual(caught.exception.report['code'], 'RIG_NONFINITE')
                self.assertEqual(caught.exception.report['asset'], 'b1')

    def test_carried_pole_turn_recovers_overflowing_seed_branch(self):
        travel = [1e308, 0., 0.]
        skeleton, pose, declaration = closed(
            'two-bone', parent_scale=[1., 1., 1.], first=[1., 0., 0.], origin=travel)
        declaration['pole'] = [0., 1., 0.]
        skeleton['bones'].append(dict(skeleton['bones'][-1], id='branch', parent='b1'))
        pose['bones']['branch'] = dict(translation=travel)
        result = solve_ik(skeleton, pose, declaration, travel, contact_pose=pose)
        self.assertTrue(result.converged, result.report())
        world = evaluate_fk(skeleton, result.pose)
        np.testing.assert_allclose(world['branch'][:3, 3] / 1e308, [1., 1., 0.], atol=1e-14, rtol=0.)
        np.testing.assert_allclose(world['b2'][:3, 3] - travel, [0., 1., 0.], atol=1e-14, rtol=0.)
        np.testing.assert_array_equal(world['b3'][:3, 3], travel)

    def test_carried_pole_twist_accounts_for_travel(self):
        travel = [1e308, 0., 0.]
        skeleton, pose, declaration = closed(
            'two-bone', parent_scale=[1., 1., 1.], first=[1., 0., 0.], origin=travel)
        declaration['pole'] = [0., 1., 0.]
        # After swinging X to Y, either transverse axis aligned with X
        # overflows a branch. A 45-degree twist shares X between both.
        offsets = [[0., 1e308, 0.], [0., -1e308, 0.], [0., 0., 1e308], [0., 0., -1e308]]
        for index, offset in enumerate(offsets):
            name = f'branch{index}'
            skeleton['bones'].append(dict(skeleton['bones'][-1], id=name, parent='b1'))
            pose['bones'][name] = dict(translation=offset)
        result = solve_ik(skeleton, pose, declaration, travel, contact_pose=pose)
        self.assertTrue(result.converged, result.report())
        world = evaluate_fk(skeleton, result.pose)
        self.assertTrue(all(np.isfinite(matrix).all() for matrix in world.values()))
        np.testing.assert_allclose(world['b2'][:3, 3] - travel, [0., 1., 0.], atol=1e-14, rtol=0.)
        np.testing.assert_array_equal(world['b3'][:3, 3], travel)

    def test_large_integer_and_float_root_scales_reach_same_pole(self):
        # A quarter turn about X preserves the first parent. The second
        # requires exchanging the X and Y columns and adjusting their scales.
        for parent, pole in (([2, 1, 1], [2, 0, 1]), ([2, 3, 4], [3, 2, 0])):
            for scale in (10**20, 1e20):
                with self.subTest(parent=parent, scale=scale):
                    skeleton, pose, declaration = closed(
                        'two-bone', parent_scale=parent, root_scale=[scale, 1, 1],
                        first=[1e-20, 1, 0])
                    result = solve_ik(skeleton, pose, declaration, [0, 0, 0], pole=pole)
                    self.assertTrue(result.converged, result.report())
                    world = evaluate_fk(skeleton, result.pose)
                    np.testing.assert_allclose(world['b2'][:3, 3], pole, atol=1e-12, rtol=0.)
                    np.testing.assert_allclose(world['b3'][:3, 3], 0., atol=1e-12, rtol=0.)

    def test_mixed_extreme_root_scales_preserve_rigid_pole(self):
        skeleton, pose, declaration = closed(
            'two-bone', parent_scale=[1., 1., 1.],
            root_scale=[1e306, 1e-9, 1.], first=[0., 1e9, 0.])
        witness = deepcopy(pose)
        witness['bones']['b1']['rotation'] = [math.sin(math.pi / 8), 0., 0., math.cos(math.pi / 8)]
        expected = evaluate_fk(skeleton, witness)
        result = solve_ik(skeleton, pose, declaration, [0., 0., 0.], pole=[0., 1., 1.])
        self.assertTrue(result.converged, result.report())
        actual = evaluate_fk(skeleton, result.pose)
        for name in declaration['bones']:
            np.testing.assert_allclose(actual[name][:3, 3], expected[name][:3, 3], atol=1e-12, rtol=0.)

    def test_impossible_pole_is_invariant_to_distance(self):
        for solver in ('two-bone','fabrik'):
            for factor in (1.,1e16):
                with self.subTest(solver=solver,factor=factor):
                    skeleton,pose,declaration = closed(solver,parent_scale=[2.,3.,4.],first=[1.,0.,0.])
                    with self.assertRaises(RigError) as caught:
                        solve_ik(skeleton,pose,declaration,[0.,0.,0.],pole=factor*np.array([1.,2.,3.]))
                    self.assertEqual(caught.exception.report['code'],'RIG_SHEAR')

    def test_impossible_yz_pole_is_invariant_to_translation_along_x(self):
        for solver in ('two-bone','fabrik'):
            for shift in (0.,1e8):
                with self.subTest(solver=solver,shift=shift):
                    origin = np.array([shift,0.,0.])
                    skeleton,pose,declaration = closed(solver,parent_scale=[2.,3.,4.],first=[0.,1e-7,0.],origin=origin)
                    with self.assertRaises(RigError) as caught:
                        solve_ik(skeleton,pose,declaration,origin,pole=origin+[0.,1.,.1])
                    self.assertEqual(caught.exception.report['code'],'RIG_SHEAR')

    def test_rigid_attainable_turn_with_nonsingular_seed_scale(self):
        for solver in ('two-bone','fabrik'):
            for scale_y in (1.2e-10,1.01e-10):
                with self.subTest(solver=solver,scale_y=scale_y):
                    skeleton,pose,declaration = closed(solver,parent_scale=[2.,1.,1.],first=[1.,0.,1.],root_scale=[1.,scale_y,1.])
                    original = evaluate_fk(skeleton,pose)
                    witness = deepcopy(pose)
                    witness['bones']['b1']['rotation'] = [math.sin(math.pi/4),0.,0.,math.cos(math.pi/4)]
                    world = evaluate_fk(skeleton,witness)
                    turn = world['b1'][:3,:3] @ np.linalg.inv(original['b1'][:3,:3])
                    np.testing.assert_allclose(turn.T @ turn,np.eye(3),atol=1e-14,rtol=0.)
                    self.assertAlmostEqual(float(np.linalg.det(turn)),1.,delta=1e-14)
                    target = world[declaration['bones'][-1]][:3,3]
                    np.testing.assert_array_equal(target,np.zeros(3))
                    pole = world['b2'][:3,3]
                    result = solve_ik(skeleton,pose,declaration,target,pole=pole)
                    self.assertTrue(result.converged)
                    observed = evaluate_fk(skeleton,result.pose)
                    np.testing.assert_allclose(observed['b2'][:3,3],pole,atol=1e-12,rtol=0.)
