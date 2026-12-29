import math
import unittest
import numpy as np
from test_rig_math import chain_skeleton
from rig_constraints import _rotation_delta, apply_constraints, constraint_order
from rig_errors import RigError
from rig_ik import match_fk_to_ik, solve_ik
from rig_math import axis_angle, decompose, qangle, quaternion
from rig_skeleton import evaluate_fk, neutral_pose, rotate_bone, skeleton_from_heads


def ik_chain(count=3, solver='two-bone'):
    return dict(schema_version=1, id='limb', bones=[f'b{i}' for i in range(count)], solver=solver,
                pole=[0, 0, 2], tolerance=1e-5, iterations=128)


def orientation_skeleton(count):
    specs = [dict(id=f'b{i}', parent=f'b{i-1}' if i else None,
                  head=[0, i, 0], tail=[0, i+1, 0]) for i in range(count)]
    specs.extend([
        dict(id='follower', parent='b0', head=[2, 0, 0], tail=[2, 1, 0]),
        dict(id='transitive', parent='b0', head=[4, 0, 0], tail=[4, 1, 0]),
        dict(id='tip', parent=f'b{count-1}', head=[0, count, 0], tail=[0, count+1, 0]),
        dict(id='tip-child', parent='tip', head=[0, count+1, 0], tail=[0, count+2, 0]),
        dict(id='aim-child', parent=f'b{count-1}', head=[1, count, 0], tail=[1, count+1, 0]),
        dict(id='tracker', parent='b0', head=[6, 0, 0], tail=[6, 1, 0]),
        dict(id='look', parent='b0', head=[8, 0, 0], tail=[8, 1, 0]),
        dict(id='anchor', parent='b0', head=[10, 0, 0], tail=[10, 1, 0]),
    ])
    return skeleton_from_heads([dict(s, role=s['id']) for s in specs])


class RigControlTests(unittest.TestCase):
    def test_analytic_reachable_target_and_geometric_pole(self):
        skeleton = chain_skeleton()
        solved = solve_ik(skeleton, neutral_pose(skeleton), ik_chain(), [1, 1, 0])
        self.assertTrue(solved.converged, solved.report())
        world = evaluate_fk(skeleton, solved.pose)
        np.testing.assert_allclose(world['b2'][:3, 3], [1, 1, 0], atol=1e-8)
        np.testing.assert_allclose(world['b1'][:3, 3], [.5, .5, math.sqrt(.5)], atol=1e-8)

    def test_unreachable_target_has_real_residual(self):
        skeleton = chain_skeleton()
        result = solve_ik(skeleton, neutral_pose(skeleton), ik_chain(), [3, 0, 0])
        self.assertFalse(result.reachable);self.assertFalse(result.converged)
        self.assertAlmostEqual(result.residual_m, 1., places=8)

    def test_full_extension_and_fold_are_finite(self):
        skeleton = chain_skeleton()
        for target in ([0, 2, 0], [0, 0, 0], [0, 1e-9, 0]):
            result = solve_ik(skeleton, neutral_pose(skeleton), ik_chain(), target)
            self.assertTrue(result.converged, result.report())

    def test_fabrik_multisegment_chain(self):
        skeleton = chain_skeleton(4)
        result = solve_ik(skeleton, neutral_pose(skeleton), ik_chain(4, 'fabrik'), [1.2, 1.8, .2])
        self.assertTrue(result.converged, result.report())
        self.assertLess(result.residual_m, 1e-5)

    def test_fk_ik_matching_preserves_endpoint(self):
        skeleton = chain_skeleton();pose = neutral_pose(skeleton)
        pose = rotate_bone(skeleton, pose, 'b1', axis_angle([1, 0, 0], .5))
        targets = match_fk_to_ik(skeleton, pose, ik_chain())
        result = solve_ik(skeleton, pose, ik_chain(), targets['target'], pole=targets['pole'], orientation=targets['orientation'])
        self.assertTrue(result.converged)
        before=evaluate_fk(skeleton,pose);after=evaluate_fk(skeleton,result.pose)
        for name in before:np.testing.assert_allclose(after[name],before[name],atol=1e-12)

    def test_fully_folded_matching_preserves_all_joint_transforms_and_skin(self):
        from rig_models import Geometry, Mesh, RigAsset, SkinWeights
        from rig_skinning import evaluate_deformation
        skeleton=chain_skeleton()
        positions=np.array([[.1,0,0],[.2,1,0],[.1,2,0]],dtype=float)
        rest=evaluate_fk(skeleton)
        mesh=Mesh('strip',positions,np.array([[0,1,2]]))
        skin=SkinWeights('strip',['b0','b1','b2'],np.arange(3)[:,None],np.ones((3,1)),
                         np.array([np.linalg.inv(rest[name]) for name in ('b0','b1','b2')]))
        rig=RigAsset({'skeleton':skeleton},Geometry([mesh]),{'strip':skin})
        pose=rotate_bone(skeleton,neutral_pose(skeleton),'b0',axis_angle([0,0,1],.6))
        pose=rotate_bone(skeleton,pose,'b1',axis_angle([1,0,0],math.pi))
        before=evaluate_fk(skeleton,pose)
        self.assertLess(np.linalg.norm(before['b2'][:3,3]-before['b0'][:3,3]),1e-12)
        for solver in ('two-bone','fabrik'):
            with self.subTest(solver=solver):
                chain=ik_chain(solver=solver)
                targets=match_fk_to_ik(skeleton,pose,chain)
                self.assertTrue(np.isfinite(targets['pole']).all())
                result=solve_ik(skeleton,pose,chain,**targets)
                self.assertTrue(result.converged,result.report())
                after=evaluate_fk(skeleton,result.pose)
                for name in before:np.testing.assert_allclose(after[name],before[name],atol=1e-12)
                np.testing.assert_allclose(evaluate_deformation(rig,result.pose)['strip']['positions'],
                                           evaluate_deformation(rig,pose)['strip']['positions'],atol=1e-12)
        # A different pole still controls the singular elbow instead of being
        # discarded merely because the previous pose already reached target.
        other=solve_ik(skeleton,pose,ik_chain(),[0,0,0],pole=[0,0,2])
        np.testing.assert_allclose(evaluate_fk(skeleton,other.pose)['b1'][:3,3],[0,0,1],atol=1e-12)

    def test_closed_multisegment_matching_keeps_all_segments_and_weighted_geometry(self):
        from rig_models import Geometry, Mesh, RigAsset, SkinWeights
        from rig_skinning import evaluate_deformation
        skeleton=chain_skeleton(5);pose=neutral_pose(skeleton)
        for name in ('b1','b2','b3'):
            pose=rotate_bone(skeleton,pose,name,axis_angle([0,0,1],math.pi/2))
        before=evaluate_fk(skeleton,pose);rest=evaluate_fk(skeleton)
        positions=np.array([[.1,0,0],[.2,1,0],[.1,2,0],[.2,3,0],[.1,4,0]])
        mesh=Mesh('strip',positions,np.array([[0,1,2],[2,3,4]]))
        names=[f'b{i}' for i in range(5)]
        skin=SkinWeights('strip',names,np.arange(5)[:,None],np.ones((5,1)),
                         np.array([np.linalg.inv(rest[name]) for name in names]))
        rig=RigAsset({'skeleton':skeleton},Geometry([mesh]),{'strip':skin})
        chain=ik_chain(5,'fabrik');targets=match_fk_to_ik(skeleton,pose,chain)
        result=solve_ik(skeleton,pose,chain,**targets)
        self.assertTrue(result.converged,result.report())
        for name,world in evaluate_fk(skeleton,result.pose).items():
            np.testing.assert_allclose(world,before[name],atol=1e-12)
        np.testing.assert_allclose(evaluate_deformation(rig,result.pose)['strip']['positions'],
                                   evaluate_deformation(rig,pose)['strip']['positions'],atol=1e-12)
        limit=dict(schema_version=1,id='bend-limit',bone='b1',type='hinge',axis=[0,0,1],minimum=0.,maximum=.4)
        limited=solve_ik(skeleton,pose,chain,**targets,constraints=[limit])
        self.assertFalse(limited.converged)
        self.assertGreater(limited.residual_m,.1)

    def test_matched_fold_still_enforces_existing_joint_limits(self):
        skeleton=chain_skeleton()
        pose=rotate_bone(skeleton,neutral_pose(skeleton),'b1',axis_angle([1,0,0],math.pi))
        targets=match_fk_to_ik(skeleton,pose,ik_chain())
        limit=dict(schema_version=1,id='elbow-limit',bone='b1',type='hinge',axis=[1,0,0],minimum=0.,maximum=.4)
        result=solve_ik(skeleton,pose,ik_chain(),**targets,constraints=[limit])
        self.assertFalse(result.converged)
        self.assertGreater(result.residual_m,1.)
        self.assertLessEqual(qangle(result.pose['bones']['b1']['rotation']),.4+1e-12)

    def test_singular_pole_changes_control_both_solvers_off_origin(self):
        skeleton = chain_skeleton()
        for solver in ('two-bone', 'fabrik'):
            for folded in (False, True):
                with self.subTest(solver=solver, folded=folded):
                    pose = neutral_pose(skeleton)
                    if folded:
                        pose = rotate_bone(skeleton, pose, 'b1', axis_angle([1, 0, 0], math.pi))
                    origin = np.array([2., -3., .5])
                    pose['bones']['b0'] = dict(translation=origin.tolist())
                    result = solve_ik(skeleton, pose, ik_chain(solver=solver), origin,
                                      pole=origin+[2., 0., 0.])
                    self.assertTrue(result.converged, result.report())
                    self.assertLessEqual(result.iterations, 128)
                    world = evaluate_fk(skeleton, result.pose)
                    np.testing.assert_allclose(world['b1'][:3, 3], origin+[1., 0., 0.], atol=1e-12)
                    np.testing.assert_allclose(world['b2'][:3, 3], origin, atol=1e-12)

    def test_closed_multisegment_changed_pole_does_not_preserve_seed(self):
        skeleton = chain_skeleton(5)
        pose = neutral_pose(skeleton)
        for name in ('b1', 'b2', 'b3'):
            pose = rotate_bone(skeleton, pose, name, axis_angle([0, 0, 1], math.pi/2))
        before = evaluate_fk(skeleton, pose)
        result = solve_ik(skeleton, pose, ik_chain(5, 'fabrik'), [0, 0, 0], pole=[0, 0, 4])
        after = evaluate_fk(skeleton, result.pose)
        self.assertTrue(result.converged, result.report())
        self.assertGreater(result.iterations, 0)
        self.assertLessEqual(result.iterations, 128)
        self.assertGreater(np.linalg.norm(after['b1'][:3, 3]-before['b1'][:3, 3]), .1)
        for i in range(4):
            self.assertAlmostEqual(np.linalg.norm(after[f'b{i+1}'][:3, 3]-after[f'b{i}'][:3, 3]), 1.)
        self.assertAlmostEqual(result.residual_m, np.linalg.norm(after['b4'][:3, 3]), places=12)

    def test_folded_match_runs_orientation_limits_and_followers(self):
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                skeleton = orientation_skeleton(3)
                pose = rotate_bone(skeleton, neutral_pose(skeleton), 'b1', axis_angle([1, 0, 0], math.pi))
                chain = ik_chain(solver=solver)
                targets = match_fk_to_ik(skeleton, pose, chain)
                targets['orientation'] = axis_angle([1, 0, 0], .6).tolist()
                follower = dict(schema_version=1, id='follow', bone='follower',
                                type='copy-rotation', target='b2')
                for limited in (False, True):
                    constraints = [follower]
                    if limited:
                        constraints.append(dict(schema_version=1, id='endpoint-limit', bone='b2',
                                                type='hinge', axis=[1, 0, 0], minimum=0, maximum=.2))
                    result = solve_ik(skeleton, pose, chain, **targets, constraints=constraints)
                    world = evaluate_fk(skeleton, result.pose)
                    self.assertEqual(result.converged, not limited, result.report())
                    self.assertAlmostEqual(result.residual_m, 0., places=12)
                    self.assertAlmostEqual(result.orientation_residual_rad,
                                           qangle(targets['orientation'],
                                                  decompose(world['b2'])['rotation']), places=12)
                    if limited:self.assertGreater(result.orientation_residual_rad, .1)
                    np.testing.assert_allclose(world['follower'][:3, :3], world['b2'][:3, :3], atol=1e-12)
                    self.assertEqual(sum(c['constraint'] == 'follow' for c in result.constraints_applied), 1)
                with self.assertRaises(RigError):
                    solve_ik(skeleton, pose, chain, **dict(targets, orientation=[0, 0, 0, 0]))

    def test_folded_runtime_segment_length_guard_boundary(self):
        skeleton = chain_skeleton()
        for solver in ('two-bone', 'fabrik'):
            for length in (0., 1e-8, 2e-8):
                with self.subTest(solver=solver, length=length):
                    pose = rotate_bone(skeleton, neutral_pose(skeleton), 'b1', axis_angle([1, 0, 0], math.pi))
                    pose['bones']['b1']['translation'] = [0, length, 0]
                    pose['bones']['b2'] = dict(translation=[0, length, 0])
                    chain = ik_chain(solver=solver)
                    if length > 1e-8:
                        targets = match_fk_to_ik(skeleton, pose, chain)
                        result = solve_ik(skeleton, pose, chain, **targets)
                        self.assertTrue(result.converged, result.report())
                        self.assertTrue(np.isfinite(targets['pole']).all())
                    else:
                        for operation in (lambda: match_fk_to_ik(skeleton, pose, chain),
                                          lambda: solve_ik(skeleton, pose, chain, [0, 0, 0])):
                            with self.assertRaises(RigError) as error:operation()
                            self.assertEqual(error.exception.report['code'], 'RIG_IK_LENGTH')

    def test_folded_limit_does_not_make_unequal_segments_reachable(self):
        skeleton = chain_skeleton()
        pose = rotate_bone(skeleton, neutral_pose(skeleton), 'b1', axis_angle([1, 0, 0], math.pi))
        pose['bones']['b2'] = dict(translation=[0, .5, 0])
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                result = solve_ik(skeleton, pose, ik_chain(solver=solver), [0, 0, 0], pole=[0, 0, 2])
                self.assertFalse(result.reachable)
                self.assertFalse(result.converged)
                self.assertGreaterEqual(result.residual_m, .5-1e-12)
                self.assertTrue(np.isfinite(result.residual_m))

    def test_folded_threshold_keeps_strict_residual_and_degenerate_pole_guards(self):
        skeleton = chain_skeleton()
        pose = rotate_bone(skeleton, neutral_pose(skeleton), 'b1', axis_angle([1, 0, 0], math.pi))
        for solver in ('two-bone', 'fabrik'):
            chain = ik_chain(solver=solver)
            # A pole at the root has no direction: use the valid first segment.
            result = solve_ik(skeleton, pose, chain, [0, 0, 0], pole=[0, 0, 0])
            self.assertTrue(result.converged, result.report())
            np.testing.assert_allclose(evaluate_fk(skeleton, result.pose)['b1'][:3, 3], [0, 1, 0], atol=1e-12)
            for distance in (5e-10, 1e-9, 2e-9):
                with self.subTest(solver=solver, distance=distance):
                    chain['tolerance'] = 1e-12
                    result = solve_ik(skeleton, pose, chain, [0, distance, 0], pole=[0, 0, 2])
                    actual = evaluate_fk(skeleton, result.pose)['b2'][:3, 3]
                    measured = np.linalg.norm(actual-[0, distance, 0])
                    self.assertTrue(np.isfinite(actual).all())
                    self.assertAlmostEqual(result.residual_m, measured, places=15)
                    self.assertEqual(result.converged, result.reachable and measured <= chain['tolerance'])
                    self.assertLessEqual(result.iterations, chain['iterations'])

    def test_requested_endpoint_orientation_cannot_bypass_joint_limits(self):
        skeleton = chain_skeleton()
        original = neutral_pose(skeleton)
        limit = dict(schema_version=1, id='endpoint-hinge', bone='b2', type='hinge',
                     axis=[1, 0, 0], minimum=0, maximum=.2)
        for inherited in (False, True):
            with self.subTest(inherited=inherited):
                chain = ik_chain()
                kwargs = dict(constraints=[limit])
                orientation = axis_angle([1, 0, 0], 1.2).tolist()
                if inherited:
                    chain['orientation'] = orientation
                else:
                    kwargs['orientation'] = orientation
                result = solve_ik(skeleton, original, chain, [0, 2, 0], **kwargs)
                self.assertAlmostEqual(qangle(result.pose['bones']['b2']['rotation']), .2)
                np.testing.assert_allclose(evaluate_fk(skeleton, result.pose)['b2'][:3, 3],
                                           [0, 2, 0], atol=1e-8)
                self.assertFalse(result.converged)
                self.assertAlmostEqual(result.orientation_residual_rad, 1.)
                self.assertAlmostEqual(result.report()['orientation_residual_rad'], 1.)
                self.assertTrue(any(c['constraint'] == 'endpoint-hinge'
                                    for c in result.constraints_applied))
        self.assertEqual(original, neutral_pose(skeleton))

    def test_orientation_residual_distinguishes_satisfied_and_unrequested_goals(self):
        skeleton=chain_skeleton();pose=neutral_pose(skeleton)
        oriented=solve_ik(skeleton,pose,ik_chain(),[0,2,0],
                          orientation=axis_angle([0,1,0],.7))
        self.assertTrue(oriented.converged)
        self.assertLess(oriented.orientation_residual_rad,1e-5)
        positional=solve_ik(skeleton,pose,ik_chain(),[0,2,0])
        self.assertTrue(positional.converged)
        self.assertIsNone(positional.orientation_residual_rad)

    def test_orientation_goal_does_not_replay_unrelated_fractional_constraint(self):
        specs=[dict(id='b0',parent=None,head=[0,0,0],tail=[0,1,0]),
               dict(id='b1',parent='b0',head=[0,1,0],tail=[0,2,0]),
               dict(id='b2',parent='b1',head=[0,2,0],tail=[0,3,0]),
               dict(id='copy',parent='b0',head=[2,0,0],tail=[2,1,0]),
               dict(id='target',parent='b0',head=[4,0,0],tail=[4,1,0])]
        skeleton=skeleton_from_heads([dict(s,role=s['id']) for s in specs])
        constraint=dict(schema_version=1,id='fractional',bone='copy',type='copy-position',
                        target='target',influence=.5)
        for orientation in (None,[0,0,0,1]):
            with self.subTest(orientation=orientation):
                result=solve_ik(skeleton,neutral_pose(skeleton),ik_chain(),[0,2,0],
                                constraints=[constraint],orientation=orientation)
                np.testing.assert_allclose(evaluate_fk(skeleton,result.pose)['copy'][:3,3],[3,0,0],atol=1e-10)
                self.assertEqual(sum(c['constraint']=='fractional' for c in result.constraints_applied),1)

    def test_endpoint_orientation_precedes_direct_and_transitive_followers(self):
        # Full extension forces one pass even for FABRIK, so stale followers
        # cannot accidentally catch up on a later iteration.
        for count, solver in ((3, 'two-bone'), (4, 'fabrik')):
            skeleton = orientation_skeleton(count)
            endpoint = f'b{count-1}'
            original = rotate_bone(skeleton, neutral_pose(skeleton), endpoint,
                                   axis_angle([1, 0, 0], 1.2))
            for inherited in (False, True):
                for requested, maximum, final_angle in ((.2, .2, .2), (1.2, .2, .2),
                                                        (.7, None, .7)):
                    with self.subTest(solver=solver, inherited=inherited,
                                      requested=requested, maximum=maximum):
                        chain = ik_chain(count, solver)
                        goal = axis_angle([1, 0, 0], requested).tolist()
                        constraints = [
                            dict(schema_version=1, id='second', bone='transitive',
                                 type='copy-rotation', target='follower'),
                            dict(schema_version=1, id='first', bone='follower',
                                 type='copy-rotation', target=endpoint),
                        ]
                        if maximum is not None:
                            constraints.append(dict(schema_version=1, id='endpoint-limit',
                                                    bone=endpoint, type='hinge', axis=[1, 0, 0],
                                                    minimum=0, maximum=maximum))
                        kwargs = dict(constraints=constraints)
                        if inherited:chain['orientation'] = goal
                        else:kwargs['orientation'] = goal
                        result = solve_ik(skeleton, original, chain, [0, count-1, 0], **kwargs)
                        world = evaluate_fk(skeleton, result.pose)
                        expected = [[1, 0, 0],
                                    [0, math.cos(final_angle), -math.sin(final_angle)],
                                    [0, math.sin(final_angle), math.cos(final_angle)]]
                        for bone in (endpoint, 'follower', 'transitive'):
                            np.testing.assert_allclose(world[bone][:3, :3], expected, atol=1e-10)
                        self.assertEqual(result.iterations, 1)
                        self.assertTrue(result.reachable)
                        self.assertEqual(result.converged, requested == final_angle)
                        self.assertAlmostEqual(result.residual_m, 0., places=10)
                        self.assertAlmostEqual(result.orientation_residual_rad,
                                               abs(requested-final_angle), places=7)
                        self.assertAlmostEqual(result.report()['orientation_residual_rad'],
                                               abs(requested-final_angle), places=7)
            np.testing.assert_allclose(original['bones'][endpoint]['rotation'],
                                       axis_angle([1, 0, 0], 1.2), atol=1e-12)

    def test_endpoint_orientation_precedes_hierarchy_and_aim_consumers(self):
        for count, solver in ((3, 'two-bone'), (4, 'fabrik')):
            for inherited in (False, True):
                with self.subTest(solver=solver, inherited=inherited):
                    skeleton = orientation_skeleton(count)
                    endpoint = f'b{count-1}'
                    original = rotate_bone(skeleton, neutral_pose(skeleton), endpoint,
                                           axis_angle([1, 0, 0], 1.2))
                    point = np.array([2., count+2., 1.])
                    constraints = [
                        dict(schema_version=1, id='track-descendant', bone='tracker',
                             type='copy-position', target='tip-child'),
                        dict(schema_version=1, id='aim-at-descendant', bone='look',
                             type='aim', target='tip-child', axis=[0, 1, 0]),
                        dict(schema_version=1, id='aim-from-descendant', bone='aim-child',
                             type='aim', point=point.tolist(), axis=[0, 1, 0]),
                    ]
                    chain = ik_chain(count, solver)
                    goal = axis_angle([1, 0, 0], .6).tolist()
                    kwargs = dict(constraints=constraints)
                    if inherited:chain['orientation'] = goal
                    else:kwargs['orientation'] = goal
                    result = solve_ik(skeleton, original, chain, [0, count-1, 0], **kwargs)
                    self.assertTrue(result.converged, result.report())
                    world = evaluate_fk(skeleton, result.pose)
                    expected_tip = [0, count-1+2*math.cos(.6), 2*math.sin(.6)]
                    np.testing.assert_allclose(world['tip-child'][:3, 3], expected_tip, atol=1e-10)
                    np.testing.assert_allclose(world['tracker'][:3, 3], expected_tip, atol=1e-10)
                    for bone, target in (('look', np.array(expected_tip)), ('aim-child', point)):
                        direction = target-world[bone][:3, 3]
                        direction /= np.linalg.norm(direction)
                        np.testing.assert_allclose(world[bone][:3, 1], direction, atol=1e-10)

    def test_orientation_uses_constrained_parent_world_frame(self):
        for count, solver in ((3, 'two-bone'), (4, 'fabrik')):
            with self.subTest(solver=solver):
                skeleton = orientation_skeleton(count)
                original = rotate_bone(skeleton, neutral_pose(skeleton), 'anchor',
                                       axis_angle([0, 1, 0], .4))
                endpoint = f'b{count-1}'
                constraints = [
                    dict(schema_version=1, id='follower', bone='follower',
                         type='copy-rotation', target=endpoint),
                    dict(schema_version=1, id='parent', bone='b1',
                         type='copy-rotation', target='anchor'),
                ]
                result = solve_ik(skeleton, original, ik_chain(count, solver), [0, count-1, 0],
                                  constraints=constraints, orientation=axis_angle([1, 0, 0], .6))
                self.assertTrue(result.converged, result.report())
                world = evaluate_fk(skeleton, result.pose)
                expected = [[1, 0, 0], [0, math.cos(.6), -math.sin(.6)],
                            [0, math.sin(.6), math.cos(.6)]]
                np.testing.assert_allclose(world[endpoint][:3, :3], expected, atol=1e-10)
                np.testing.assert_allclose(world['follower'][:3, :3], expected, atol=1e-10)
                np.testing.assert_allclose(world['b1'][:3, :3],
                                           [[math.cos(.4), 0, math.sin(.4)], [0, 1, 0],
                                            [-math.sin(.4), 0, math.cos(.4)]], atol=1e-10)

    def test_fabrik_followers_observe_final_pose_after_multiple_passes(self):
        skeleton = orientation_skeleton(4)
        original = rotate_bone(skeleton, neutral_pose(skeleton), 'b3',
                               axis_angle([1, 0, 0], 1.2))
        constraints = [
            dict(schema_version=1, id='second', bone='transitive',
                 type='copy-rotation', target='follower'),
            dict(schema_version=1, id='first', bone='follower',
                 type='copy-rotation', target='b3'),
        ]
        target = np.array([1.2, 1.8, .2])
        goal = axis_angle([1, 0, 0], .6)
        result = solve_ik(skeleton, original, ik_chain(4, 'fabrik'), target,
                          constraints=constraints, orientation=goal)
        self.assertTrue(result.converged, result.report())
        self.assertGreater(result.iterations, 1)
        self.assertLessEqual(result.iterations, 128)
        world = evaluate_fk(skeleton, result.pose)
        expected = [[1, 0, 0], [0, math.cos(.6), -math.sin(.6)],
                    [0, math.sin(.6), math.cos(.6)]]
        for bone in ('b3', 'follower', 'transitive'):
            np.testing.assert_allclose(world[bone][:3, :3], expected, atol=1e-10)
        measured = float(np.linalg.norm(world['b3'][:3, 3]-target))
        self.assertAlmostEqual(result.residual_m, measured, places=12)
        self.assertLess(measured, 1e-5)

    def test_orientation_barrier_rejects_invalid_dependencies(self):
        skeleton = orientation_skeleton(3)
        follower = dict(schema_version=1, id='follow', bone='follower',
                        type='copy-rotation', target='b2')
        invalid = [
            [follower, dict(schema_version=1, id='cycle', bone='b2',
                            type='copy-rotation', target='follower')],
            [follower, dict(follower)],
            [dict(follower, target='missing')],
        ]
        for constraints in invalid:
            with self.subTest(constraints=constraints):
                with self.assertRaises(RigError):
                    solve_ik(skeleton, neutral_pose(skeleton), ik_chain(), [0, 2, 0],
                             constraints=constraints, orientation=axis_angle([1, 0, 0], .2))

    def test_orientation_barrier_applies_fractional_prefix_and_suffix_once(self):
        specs = [
            dict(id='b0', parent=None, head=[0, 0, 0], tail=[0, 1, 0]),
            dict(id='before', parent='b0', head=[2, 0, 0], tail=[2, 1, 0]),
            dict(id='before-target', parent='b0', head=[4, 0, 0], tail=[4, 1, 0]),
            dict(id='b1', parent='b0', head=[0, 1, 0], tail=[0, 2, 0]),
            dict(id='b2', parent='b1', head=[0, 2, 0], tail=[0, 3, 0]),
            dict(id='follower', parent='b0', head=[0, 0, 2], tail=[0, 1, 2]),
            dict(id='after', parent='b0', head=[6, 0, 0], tail=[6, 1, 0]),
            dict(id='after-target', parent='b0', head=[8, 0, 0], tail=[8, 1, 0]),
        ]
        skeleton = skeleton_from_heads([dict(s, role=s['id']) for s in specs])
        constraints = [
            dict(schema_version=1, id='before', bone='before', type='copy-position',
                 target='before-target', influence=.5),
            dict(schema_version=1, id='limit', bone='b2', type='hinge',
                 axis=[1, 0, 0], minimum=0, maximum=.2),
            dict(schema_version=1, id='follow', bone='follower', type='copy-rotation', target='b2'),
            dict(schema_version=1, id='after', bone='after', type='copy-position',
                 target='after-target', influence=.5),
        ]
        original = rotate_bone(skeleton, neutral_pose(skeleton), 'b2', axis_angle([1, 0, 0], 1.2))
        for orientation in (None, axis_angle([1, 0, 0], .2)):
            with self.subTest(orientation=orientation):
                result = solve_ik(skeleton, original, ik_chain(), [0, 2, 0],
                                  constraints=constraints, orientation=orientation)
                world = evaluate_fk(skeleton, result.pose)
                np.testing.assert_allclose(world['before'][:3, 3], [3, 0, 0], atol=1e-10)
                np.testing.assert_allclose(world['after'][:3, 3], [7, 0, 0], atol=1e-10)
                np.testing.assert_allclose(world['follower'][:3, :3], world['b2'][:3, :3], atol=1e-10)
                for name in ('before', 'after'):
                    self.assertEqual(sum(c['constraint'] == name for c in result.constraints_applied), 1)
                self.assertTrue(result.converged)
                if orientation is None:self.assertIsNone(result.orientation_residual_rad)

    def test_tiny_local_rotation_retains_all_components_in_either_sign(self):
        rest = np.full(4, .5)
        rotation = rest.copy()
        rotation[2] = math.nextafter(.5, 0.)
        # Inverse rest times a negative Z step has local signs (+, -, -).
        half_step = (.5 - rotation[2]) / 2
        expected = [half_step, -half_step, -half_step, 1.]
        for sign in (1, -1):
            with self.subTest(sign=sign):
                actual = _rotation_delta(rest, sign * rotation)
                np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0.)

    def test_rotational_limits_preserve_both_signs_of_stored_and_normalized_rest(self):
        skeleton = chain_skeleton()
        bone = next(b for b in skeleton['bones'] if b['id'] == 'b1')
        # Both forms leave a residual on Y when multiplied by the inverse rest.
        rest = np.array([.5, .011, .5, .7070212160890224]) * .999999
        bone['rest']['rotation'] = rest.tolist()
        normalized = quaternion(rest)
        for limit in (dict(type='locked', axes=[0, 2]), dict(type='ball', swing=1e-17),
                      dict(type='hinge', minimum=-1., maximum=1.),
                      dict(type='swing-twist', minimum=-1., maximum=1.)):
            constraint = dict(schema_version=1, id='limit', bone='b1', **limit)
            for rotation in (rest, -rest, normalized, -normalized):
                with self.subTest(kind=limit['type'], rotation=rotation):
                    pose = neutral_pose(skeleton)
                    pose['bones']['b1'] = dict(rotation=rotation.tolist())
                    fixed, _ = apply_constraints(skeleton, pose, [constraint])
                    actual = fixed['bones']['b1']['rotation']
                    expected = rotation if limit['type'] == 'ball' else normalized
                    np.testing.assert_array_equal(actual, expected)

    def test_position_limits_precede_aim_across_contact_release(self):
        from rig_animation import clip_from_poses, evaluate_animation
        from rig_models import Geometry, RigAsset

        specs = [dict(id='b0', parent=None, head=[0, 0, 0], tail=[0, 1, 0]),
                 dict(id='b1', parent='b0', head=[0, 1, 0], tail=[0, 2, 0]),
                 dict(id='b2', parent='b1', head=[0, 2, 0], tail=[0, 3, 0]),
                 dict(id='copy', parent='b0', head=[1, 0, 0], tail=[1, 1, 0]),
                 dict(id='source', parent='b0', head=[4, 0, 0], tail=[4, 1, 0]),
                 dict(id='target', parent='b0', head=[4, 2, 0], tail=[4, 3, 0]),
                 dict(id='child', parent='copy', head=[1, 1, 0], tail=[1, 2, 0])]
        skeleton = skeleton_from_heads([dict(s, role=s['id']) for s in specs])
        chain = ik_chain()
        contact = dict(schema_version=1, id='hold', chain='limb', start=0., end=.5,
                       target=[0, 2, 0], kind='hand')
        snapshots = []
        for reverse in (False, True):
            ids = ['a', 'b', 'c'] if not reverse else ['z', 'y', 'x']
            controls = [dict(schema_version=1, id=ids[0], bone='copy', type='copy-position',
                             target='source', influence=.5),
                        dict(schema_version=1, id=ids[1], bone='copy', type='translation',
                             axes=[0], minimum=0., maximum=.5),
                        dict(schema_version=1, id=ids[2], bone='copy', type='aim',
                             target='target', axis=[0, 1, 0])]
            if reverse: controls.reverse()
            rig = RigAsset(dict(id='test', skeleton=skeleton,
                                controllers=dict(ik=[chain], constraints=controls)), Geometry([]))
            pose = neutral_pose(skeleton)
            clip = clip_from_poses(rig, 'release', [0., 1.], [pose, pose], contacts=[contact])
            frames = []
            for time in (.499999, .5):
                sample = evaluate_animation(rig, clip, time)
                world = evaluate_fk(skeleton, sample['pose'])
                np.testing.assert_allclose(world['copy'][:3, 3], [1.5, 0, 0], atol=1e-10)
                direction = world['target'][:3, 3] - world['copy'][:3, 3]
                direction /= np.linalg.norm(direction)
                np.testing.assert_allclose(world['copy'][:3, 1], direction, atol=1e-10)
                residual = np.linalg.norm(world['b2'][:3, 3] - contact['target'])
                self.assertLess(residual, 1e-8)
                if time < .5:
                    self.assertAlmostEqual(sample['contacts'][0]['residual_m'], residual, places=10)
                else:
                    self.assertEqual(sample['contacts'], [])
                frames.append((world, residual))
            for name in world:
                np.testing.assert_allclose(frames[0][0][name], frames[1][0][name], atol=1e-10)
            snapshots.append(frames)
        for before, after in zip(*snapshots):
            for name in before[0]:
                np.testing.assert_allclose(before[0][name], after[0][name], atol=1e-10)
            self.assertAlmostEqual(before[1], after[1], places=10)

    def test_hinge_and_prismatic_limits_act_on_actual_pose(self):
        skeleton = chain_skeleton();pose = rotate_bone(skeleton, neutral_pose(skeleton), 'b1', axis_angle([1, 0, 0], 1.2))
        pose['bones']['b1']['translation'] = [0, 3, 0]
        constraints = [dict(schema_version=1, id='hinge', bone='b1', type='hinge', axis=[1, 0, 0], minimum=0, maximum=.4),
                       dict(schema_version=1, id='slide', bone='b1', type='translation', axes=[1], minimum=0, maximum=.2)]
        fixed, changes = apply_constraints(skeleton, pose, constraints)
        self.assertAlmostEqual(qangle(fixed['bones']['b1']['rotation']), .4)
        self.assertAlmostEqual(fixed['bones']['b1']['translation'][1], 1.2)
        self.assertEqual(len(changes), 2)

    def test_constraint_cycles_and_invalid_chains_fail(self):
        skeleton = chain_skeleton()
        with self.assertRaises(RigError):constraint_order(skeleton, [dict(schema_version=1, id='copy', bone='b0', type='copy-position', target='b2')])
        chain = ik_chain();chain['bones'] = ['b0', 'b2', 'b1']
        with self.assertRaises(RigError):solve_ik(skeleton, neutral_pose(skeleton), chain, [1, 1, 0])
