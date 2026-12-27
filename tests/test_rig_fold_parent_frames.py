"""A representable pole change below a scaled parent must retain a rigid fold."""
from copy import deepcopy
import math
import unittest

import numpy as np

from rig_animation import clip_from_poses, evaluate_animation
from rig_errors import RigError
from rig_ik import _fold_axis_permutations, _fold_finite_twists, solve_ik, validate_chain
from rig_math import qmatrix, qmul
from rig_skeleton import evaluate_fk, neutral_pose
from rig_skinning import evaluate_deformation
from test_rig_fold_matching_boundaries import chain, explicit_lbs, quaternion, skinned_rig
from test_rig_math import chain_skeleton


class FoldParentFrameTests(unittest.TestCase):
    def assert_rigid_skin(self, rig, pose, original, origin):
        world = evaluate_fk(rig.skeleton, pose)
        # b0 is outside the IK chain. Every other joint and its influences
        # undergo the same rigid world rotation about the head of b1.
        np.testing.assert_array_equal(world['b0'], original['b0'])
        turn = world['b1'][:3, :3] @ np.linalg.inv(original['b1'][:3, :3])
        np.testing.assert_allclose(turn.T @ turn, np.eye(3), rtol=0, atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(turn), 1., delta=1e-12)
        motion = np.eye(4)
        motion[:3, :3] = turn
        motion[:3, 3] = origin - turn @ origin
        expected = {name: matrix if name == 'b0' else motion @ matrix
                    for name, matrix in original.items()}
        for name in original:
            np.testing.assert_allclose(world[name], expected[name], rtol=0, atol=1e-12,
                                       err_msg=name)
        mesh_id = rig.geometry.meshes[0].id
        actual = evaluate_deformation(rig, pose)[mesh_id]['positions']
        np.testing.assert_allclose(actual, explicit_lbs(rig, expected), rtol=0, atol=1e-12)
        return world

    def assert_attainable_pole(self, solver, parent_scale, parent_rotation, first_offset):
        count = 3 if solver == 'two-bone' else 5
        skeleton = chain_skeleton(count + 1)
        pose = neutral_pose(skeleton)
        pose['bones']['b0'] = dict(scale=parent_scale, rotation=parent_rotation,
                                   translation=[13., -7., 2.])
        first = np.array(first_offset)
        side = np.array([0., 0., 1.])
        offsets = (first, -first) if count == 3 else (first, side, -first, -side)
        for index, offset in enumerate(offsets, 2):
            pose['bones'][f'b{index}'] = dict(translation=offset.tolist())

        original = evaluate_fk(skeleton, pose)
        origin = original['b1'][:3, 3]
        endpoint = f'b{count}'
        np.testing.assert_allclose(original[endpoint][:3, 3], origin, rtol=0, atol=1e-12)
        rig = skinned_rig(skeleton)
        # A literal local quarter turn commutes with the parent's equal Y/Z
        # scales. This finite TRS witnesses an attainable pole and exact closure.
        reference = deepcopy(pose)
        reference['bones']['b1'] = dict(rotation=quaternion([1., 0., 0.], math.pi / 2))
        witness = self.assert_rigid_skin(rig, reference, original, origin)
        pole = witness['b2'][:3, 3]
        np.testing.assert_allclose(witness[endpoint][:3, 3], origin, rtol=0, atol=1e-12)
        self.assertGreater(np.linalg.norm(pole - original['b2'][:3, 3]), 1.)

        declaration = chain(count)
        declaration.update(bones=[f'b{i}' for i in range(1, count + 1)],
                           solver=solver, pole=pole.tolist())
        validate_chain(skeleton, declaration)
        result = solve_ik(skeleton, pose, declaration, origin)
        # The chosen rigid turn may have a different twist from the witness.
        # Check the requested elbow and the whole shape under the returned turn.
        observed = self.assert_rigid_skin(rig, result.pose, original, origin)
        np.testing.assert_allclose(observed['b2'][:3, 3], pole, rtol=0, atol=1e-12)
        measured = np.linalg.norm(observed[endpoint][:3, 3] - origin)
        self.assertAlmostEqual(result.residual_m, measured, delta=1e-15)
        self.assertLess(measured, 1e-12)
        self.assertTrue(result.reachable)
        self.assertTrue(result.converged, result.report())

    def closed_parent_case(self, solver, parent_scale, parent_rotation, root_rotation, first):
        count = 3 if solver == 'two-bone' else 5
        skeleton = chain_skeleton(count + 1)
        pose = neutral_pose(skeleton)
        pose['bones']['b0'] = dict(scale=parent_scale, rotation=parent_rotation)
        pose['bones']['b1'] = dict(translation=[0., 0., 0.], rotation=root_rotation)
        first = np.array(first)
        side = np.array([0., 0., 1.])
        offsets = (first, -first) if count == 3 else (first, side, -first, -side)
        for index, offset in enumerate(offsets, 2):
            pose['bones'][f'b{index}'] = dict(translation=offset.tolist())
        declaration = chain(count)
        declaration.update(bones=[f'b{i}' for i in range(1, count + 1)], solver=solver)
        return skeleton, pose, declaration

    def assert_local_turn_witness(self, case, angle, axis=(1., 0., 0.), scale=None):
        skeleton, pose, declaration = case
        original = evaluate_fk(skeleton, pose)
        origin = original['b1'][:3, 3]
        endpoint = declaration['bones'][-1]
        reference = deepcopy(pose)
        reference['bones']['b1']['rotation'] = qmul(
            quaternion(axis, angle), pose['bones']['b1']['rotation']).tolist()
        if scale is not None:
            reference['bones']['b1']['scale'] = scale
        witness = evaluate_fk(skeleton, reference)
        pole = witness['b2'][:3, 3]
        np.testing.assert_allclose(witness[endpoint][:3, 3], origin, rtol=0, atol=1e-12)

        result = solve_ik(skeleton, pose, declaration, origin, pole=pole)
        observed = self.assert_rigid_skin(skinned_rig(skeleton), result.pose, original, origin)
        np.testing.assert_allclose(observed['b2'][:3, 3], pole, rtol=0, atol=1e-12)
        measured = np.linalg.norm(observed[endpoint][:3, 3] - origin)
        self.assertAlmostEqual(result.residual_m, measured, delta=1e-15)
        self.assertLess(measured, 1e-12)
        self.assertTrue(result.converged, result.report())

    def test_fold_twist_keeps_world_entries_finite(self):
        # The shortest swing puts too much of the stretched X column on one
        # axis. A 45-degree world twist shares it equally between X and Z.
        for phase, stretch in ((0., 2.), (math.radians(17), 2.48)):
            with self.subTest(phase=phase):
                rotation = qmul(quaternion([0., 1., 0.], phase),
                                quaternion([0., 0., 1.], math.pi / 4))
                skeleton, pose, declaration = self.closed_parent_case(
                    'two-bone', [1e308] * 3, [0., 0., 0., 1.], rotation.tolist(), [0., 1e-308, 0.])
                pose['bones']['b1']['scale'] = [stretch, 1., 1.]
                witness = deepcopy(pose)
                witness['bones']['b1']['rotation'] = quaternion([0., 1., 0.], math.pi / 4)
                pole = [0., 1., 0.]
                result = solve_ik(skeleton, pose, declaration, np.zeros(3), pole=pole)
                self.assertTrue(result.converged, result.report())
                for candidate in (witness, result.pose):
                    world = evaluate_fk(skeleton, candidate)
                    self.assertTrue(all(np.isfinite(matrix).all() for matrix in world.values()))
                    np.testing.assert_allclose(world['b2'][:3, 3], pole, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(world['b3'][:3, 3], 0., rtol=0, atol=1e-12)
                    self.assertAlmostEqual(math.hypot(*(world['b1'][:3, 0] / 1e308)), stretch)

    def test_fold_twist_keeps_descendant_entries_finite(self):
        # At 45 degrees the root fits, but the rotated descendant's X
        # column overflows. A 30-degree twist keeps both frames finite.
        for descendant in ('b2', 'b3', 'branch'):
            with self.subTest(descendant=descendant):
                skeleton, pose, declaration = self.closed_parent_case(
                    'two-bone', [1e308] * 3, [0., 0., 0., 1.],
                    quaternion([0., 0., 1.], math.pi / 4), [0., 1e-308, 0.])
                if descendant == 'branch':
                    skeleton['bones'].append(dict(skeleton['bones'][-1], id='branch'))
                    pose['bones']['branch'] = dict(translation=[0., 0., 0.])
                pose['bones']['b1']['scale'] = [2., 1., 1.]
                pose['bones'][descendant].update(
                    rotation=quaternion([0., 1., 0.], math.atan(2)), scale=[1.46, 1., .5])
                witness = deepcopy(pose)
                witness['bones']['b1']['rotation'] = quaternion([0., 1., 0.], math.pi / 6)
                pole = [0., 1., 0.]
                result = solve_ik(skeleton, pose, declaration, np.zeros(3), pole=pole)
                self.assertTrue(result.converged, result.report())
                for candidate in (witness, result.pose):
                    world = evaluate_fk(skeleton, candidate)
                    self.assertTrue(all(np.isfinite(matrix).all() for matrix in world.values()))
                    np.testing.assert_allclose(world['b2'][:3, 3], pole, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(world['b3'][:3, 3], 0., rtol=0, atol=1e-12)

    def test_fold_twist_retries_when_only_branch_position_overflows(self):
        skeleton, pose, declaration = self.closed_parent_case(
            'two-bone', [1e308] * 3, [0., 0., 0., 1.],
            quaternion([0., 0., 1.], math.pi / 4), [0., 1e-308, 0.])
        skeleton['bones'].append(dict(skeleton['bones'][-1], id='branch', parent='b1'))
        # The shortest swing puts the branch at 2e308 on X. No linear
        # column approaches the limit, so only its position splits the arc.
        pose['bones']['branch'] = dict(translation=[2., 0., 0.])
        result = solve_ik(skeleton, pose, declaration, np.zeros(3), pole=[0., 1., 0.])
        self.assertTrue(result.converged, result.report())
        world = evaluate_fk(skeleton, result.pose)
        self.assertAlmostEqual(math.hypot(*(world['branch'][:3, 3] / 1e308)), 2.)
        np.testing.assert_allclose(world['b2'][:3, 3], [0., 1., 0.], rtol=0, atol=1e-12)
        np.testing.assert_allclose(world['b3'][:3, 3], 0., rtol=0, atol=1e-12)

    def test_fold_twist_splits_at_parent_product_limit(self):
        # A 45-degree twist fits in world space, but the first product
        # of the tilted parent and local X column overflows until about
        # 46 degrees. The completed column then overflows near 51 degrees.
        tilt = math.radians(7.5)
        parent = qmatrix(quaternion([0., 1., 0.], tilt))
        turns = np.array([np.diag([0., 1., 0.]), np.diag([1., 0., 1.]),
                          [[0., 0., 1.], [0., 0., 0.], [-1., 0., 0.]]])
        # Store the seed at 45 degrees about Z so it fits before the swing.
        swing = qmatrix(quaternion([0., 0., 1.], -math.pi / 4))
        frame = np.eye(4)
        frame[:3, :3] = swing.T * 1e308 * [2.3, 1., 1.]
        local = (parent.T @ turns) * (1e308 / np.finfo(float).max) * [2.3, 1., 1.]
        angles = _fold_finite_twists(turns @ swing, [frame], np.zeros(3), [], parent, local)
        limit = np.finfo(float).max / 1e308 / 2.3
        start = tilt + math.acos(limit / math.cos(tilt))
        end = math.asin(limit)
        self.assertTrue(any(start + 1e-12 < angle < end - 1e-12 for angle in angles))

    def test_fold_twist_avoids_overflow_before_branch_cancellation(self):
        # The branch moves -X then +2X. At the shortest swing, FK forms
        # 2e308 before adding the parent position. Rotating the branch
        # splits that displacement across two individually finite products.
        for angle in (0., math.pi / 4):
            with self.subTest(angle=angle):
                skeleton, pose, declaration = self.closed_parent_case(
                    'two-bone', [1e308] * 3, [0., 0., 0., 1.],
                    quaternion([0., 0., 1.], math.pi / 4), [0., 1e-308, 0.])
                for name, parent in (('branch', 'b1'), ('tip', 'branch')):
                    skeleton['bones'].append(dict(skeleton['bones'][-1], id=name, parent=parent))
                pose['bones']['branch'] = dict(translation=[-1., 0., 0.],
                                               rotation=quaternion([0., 0., 1.], angle))
                pose['bones']['tip'] = dict(translation=[2 * math.cos(angle), -2 * math.sin(angle), 0.])
                witness = deepcopy(pose)
                witness['bones']['b1']['rotation'] = quaternion([0., 1., 0.], math.pi / 4)
                expected = evaluate_fk(skeleton, witness)
                pole = expected['b2'][:3, 3]
                np.testing.assert_allclose(pole, [0., 1., 0.], rtol=0, atol=1e-12)
                np.testing.assert_allclose(expected['b3'][:3, 3], 0., rtol=0, atol=1e-12)

                result = solve_ik(skeleton, pose, declaration, np.zeros(3), pole=pole)
                self.assertTrue(result.converged, result.report())
                world = evaluate_fk(skeleton, result.pose)
                for name in ('b2', 'b3'):
                    np.testing.assert_allclose(world[name][:3, 3], expected[name][:3, 3],
                                               rtol=0, atol=1e-12)
                for name, sign in (('branch', -1.), ('tip', 1.)):
                    self.assertTrue(np.isfinite(world[name]).all())
                    np.testing.assert_allclose(world[name][:3, 3] / 1e308,
                                               sign * (world['b1'][:3, 0] / 1e308), rtol=0, atol=1e-12)

    def test_polynomial_pole_search_keeps_frame_scale(self):
        skeleton, pose, declaration = self.closed_parent_case(
            'two-bone', [2.523638791860366, 1.346941131384112, 0.90387877328945],
            [0., 0., 0., 1.],
            [-0.6682218947990906, 0.05452169744866018,
             -0.6975697839088318, 0.25279098163466085], [1., 2., 3.])
        original = evaluate_fk(skeleton, pose)
        origin = original['b1'][:3, 3]
        reference = deepcopy(pose)
        reference['bones']['b1'].update(
            rotation=[-0.129465390105916, -0.0010804410317215064,
                      -0.6260972699025007, 0.7689211624298912],
            scale=[1 / math.sqrt(2), 1 / math.sqrt(3), math.sqrt(6)])
        witness = evaluate_fk(skeleton, reference)
        seed_frame, witness_frame = original['b1'][:3, :3], witness['b1'][:3, :3]
        np.testing.assert_allclose(seed_frame.T @ seed_frame, witness_frame.T @ witness_frame,
                                   rtol=0, atol=3e-15)
        pole = witness['b2'][:3, 3]
        result = solve_ik(skeleton, pose, declaration, origin, pole=pole)
        observed = self.assert_rigid_skin(skinned_rig(skeleton), result.pose, original, origin)
        np.testing.assert_allclose(observed['b2'][:3, 3], pole, rtol=0, atol=1e-12)
        np.testing.assert_allclose(observed['b3'][:3, 3], origin, rtol=0, atol=1e-12)
        self.assertTrue(result.converged, result.report())

    def test_extreme_seed_axis_exchange_has_local_witness(self):
        skeleton, pose, declaration = self.closed_parent_case(
            'two-bone', [.8, 1., .9], quaternion([1., 0., 0.], math.pi / 4),
            [0., 0., 0., 1.], [3e-308, 1., 1.])
        pose['bones']['b1']['scale'] = [1.5e308, 1., 1.]
        reference = deepcopy(pose)
        reference['bones']['b1'].update(
            rotation=quaternion([0., 0., 1.], math.pi / 2), scale=[1.2e308, 1.25, 1.])
        witness = evaluate_fk(skeleton, reference)
        result = solve_ik(skeleton, pose, declaration, witness['b1'][:3, 3],
                          pole=witness['b2'][:3, 3])
        self.assertTrue(result.converged, result.report())
        observed = evaluate_fk(skeleton, result.pose)
        for name in declaration['bones']:
            np.testing.assert_allclose(observed[name][:3, 3], witness[name][:3, 3],
                                       rtol=0, atol=1e-12)
        np.testing.assert_allclose(result.pose['bones']['b1']['scale'],
                                   [1.2e308, 1.25, 1.], rtol=1e-14)

    def test_extreme_seed_skips_unrepresentable_permutations(self):
        seed = dict(scale=[1.5e308, 1., 1.], rotation=[0., 0., 0., 1.])
        # Moving X to Y would require 3e308. Moving X to Z still works.
        candidates = _fold_axis_permutations(np.diag([1.5e308, .5, 1.]), seed, [1., 0., 0.])
        axes = []
        for local, axis in candidates:
            self.assertTrue(np.isfinite(local['scale']).all())
            axes.append(axis.tolist())
        self.assertIn([0., 0., 1.], axes)

    def test_extreme_seed_skips_unrepresentable_swing_length(self):
        skeleton, pose, declaration = self.closed_parent_case(
            'two-bone', [1., .7, 1.1], [0., 0., 0., 1.],
            [0., 0., 0., 1.], [2e-308, 2., 0.])
        pose['bones']['b1']['scale'] = [1.7e308, 1., 1.]
        # The shortest swing has finite entries but its first column is too
        # long. A half turn about Y reaches the same pole at the seed scale.
        pole = [-3.4, 1.4, 0.]
        result = solve_ik(skeleton, pose, declaration, [0., 0., 0.], pole=pole)
        self.assertTrue(result.converged, result.report())
        observed = evaluate_fk(skeleton, result.pose)
        np.testing.assert_allclose(observed['b2'][:3, 3], pole, rtol=0, atol=1e-12)
        np.testing.assert_allclose(observed['b3'][:3, 3], 0., rtol=0, atol=1e-12)

    def test_extreme_parent_axis_exchange_has_local_witness(self):
        parent = (np.array([1., 2., 3., 4.]) / math.sqrt(30.)).tolist()
        for magnitude in (1., 1e155, 5e307):
            with self.subTest(magnitude=magnitude):
                skeleton, pose, declaration = self.closed_parent_case(
                    'two-bone', [3*magnitude, 2*magnitude, magnitude], parent,
                    [0., 0., 0., 1.], [1/magnitude]*3)
                reference = deepcopy(pose)
                reference['bones']['b1'].update(
                    rotation=quaternion([0., 0., 1.], math.pi/2), scale=[1.5, 2/3, 1.])
                witness = evaluate_fk(skeleton, reference)
                target = witness['b1'][:3, 3]
                pole = witness['b2'][:3, 3]
                result = solve_ik(skeleton, pose, declaration, target, pole=pole)
                self.assertTrue(result.converged, result.report())
                observed = evaluate_fk(skeleton, result.pose)
                for name in declaration['bones']:
                    np.testing.assert_allclose(observed[name][:3, 3], witness[name][:3, 3],
                                               rtol=0, atol=1e-12)

    def test_extreme_parent_native_contact_and_skin(self):
        parent = (np.array([1., 2., 3., 4.]) / math.sqrt(30.)).tolist()
        for magnitude in (1., 1e155, 5e307):
            with self.subTest(magnitude=magnitude):
                count = 37
                skeleton = chain_skeleton(count + 4)
                for bone in skeleton['bones'][1:count + 2]:
                    bone['rest']['translation'] = [0., 0., 0.]
                pose = neutral_pose(skeleton)
                factor = magnitude ** (1/count)
                for index in range(1, count + 1):
                    pose['bones'][f'b{index}'] = dict(scale=[factor]*3)
                pose['bones'][f'b{count}'].update(rotation=parent,
                                                   scale=[3*factor, 2*factor, factor])
                root, mid, end = (f'b{count+i}' for i in (1, 2, 3))
                pose['bones'][root] = dict(translation=[0., 0., 0.])
                pose['bones'][mid] = dict(translation=[1/magnitude]*3)
                pose['bones'][end] = dict(translation=[-1/magnitude]*3)
                reference = deepcopy(pose)
                reference['bones'][root].update(rotation=quaternion([0, 0, 1], math.pi/2),
                                                scale=[1.5, 2/3, 1.])
                witness = evaluate_fk(skeleton, reference)
                target, pole = witness[root][:3, 3], witness[mid][:3, 3]
                declaration = chain(3)
                declaration.update(bones=[root, mid, end], solver='two-bone', pole=pole.tolist())
                rig = skinned_rig(skeleton)
                rig.manifest.update(id='fixture', controllers=dict(ik=[declaration], constraints=[]))
                mesh = rig.geometry.meshes[0]
                mesh.positions[:] = [.1, 0., .1]
                skin = rig.weights[mesh.id]
                skin.joints = [root]
                skin.inverse_bind = np.array([np.eye(4)])
                skin.indices[:] = 0
                expected_skin = evaluate_deformation(rig, reference)[mesh.id]['positions'] / magnitude
                direct = solve_ik(skeleton, pose, declaration, target, pole=pole)
                contact = dict(schema_version=1, id='hold', chain=declaration['id'], start=0.,
                               end=1., kind='hand', target=target.tolist())
                clip = clip_from_poses(rig, 'fold', [0., 1.], [pose, pose], contacts=[contact])
                animation = evaluate_animation(rig, clip, .5)
                self.assertTrue(direct.converged, direct.report())
                self.assertTrue(animation['contacts'][0]['converged'])
                for observed_pose in (direct.pose, animation['pose']):
                    observed = evaluate_fk(skeleton, observed_pose)
                    for name in declaration['bones']:
                        np.testing.assert_allclose(observed[name][:3, 3], witness[name][:3, 3],
                                                   rtol=0, atol=1e-11)
                    actual_skin = evaluate_deformation(rig, observed_pose)[mesh.id]['positions'] / magnitude
                    np.testing.assert_allclose(actual_skin, expected_skin, rtol=0, atol=1e-11)

    def test_invalid_parent_scale_is_rejected(self):
        skeleton, pose, declaration = self.closed_parent_case(
            'two-bone', [3., 0., 1.], [0., 0., 0., 1.], [0., 0., 0., 1.], [1., 1., 1.])
        with self.assertRaises(RigError):
            solve_ik(skeleton, pose, declaration, [0., 0., 0.], pole=[1., 0., 0.])

    def test_small_attainable_turn_is_rigid(self):
        identity = [0., 0., 0., 1.]
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                case = self.closed_parent_case(solver, [2., 1., 1.], identity, identity, [1., 1., 0.])
                self.assert_local_turn_witness(case, 1e-6)

    def test_adjacent_unattainable_direction_reports_shear(self):
        identity = [0., 0., 0., 1.]
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                skeleton, pose, declaration = self.closed_parent_case(
                    solver, [2., 1., 1.], identity, identity, [1., 1., 0.])
                with self.assertRaises(RigError) as error:
                    solve_ik(skeleton, pose, declaration, [0., 0., 0.], pole=[2., 1.0000002, 0.])
                self.assertEqual(error.exception.report['code'], 'RIG_SHEAR')

    def test_attainable_turn_under_rotated_highly_axial_parent(self):
        parent = (np.array([1., 2., 3., 4.]) / math.sqrt(30.)).tolist()
        root = (np.array([-1., 2., -1., 1.]) / math.sqrt(7.)).tolist()
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                case = self.closed_parent_case(solver, [128., 1., 1.], parent, root, [1., 2., 1.])
                self.assert_local_turn_witness(case, 1.1)

    def test_turn_reversing_compressed_parent_axis(self):
        parent = (np.array([1., 2., 3., 4.]) / math.sqrt(30.)).tolist()
        root = (np.array([-1., 2., -1., 1.]) / math.sqrt(7.)).tolist()
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                case = self.closed_parent_case(solver, [1 / 128., 1., 1.], parent, root, [1., 2., 1.])
                self.assert_local_turn_witness(case, math.pi, [0., 1., 2.])

    def test_triaxial_parent_accepts_principal_axis_half_turn(self):
        parent = (np.array([1., 2., 3., 4.]) / math.sqrt(30.)).tolist()
        root = (np.array([-1., 2., -1., 1.]) / math.sqrt(7.)).tolist()
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                case = self.closed_parent_case(solver, [128., 2., 1.], parent, root, [1., 2., 1.])
                self.assert_local_turn_witness(case, math.pi)

    def test_triaxial_parent_accepts_turn_with_changed_local_scales(self):
        identity = [0., 0., 0., 1.]
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                skeleton, pose, declaration = self.closed_parent_case(
                    solver, [3., 2., 1.], identity, identity, [1., 1., 1.])
                original = evaluate_fk(skeleton, pose)
                origin = original['b1'][:3, 3]
                # A world Z quarter turn maps the elbow (3, 2, 1) here and
                # is representable with local scales (3/2, 2/3, 1).
                pole = [-2., 3., 1.]
                result = solve_ik(skeleton, pose, declaration, origin, pole=pole)
                observed = self.assert_rigid_skin(skinned_rig(skeleton), result.pose, original, origin)
                np.testing.assert_allclose(observed['b2'][:3, 3], pole, rtol=0, atol=1e-12)
                self.assertTrue(result.converged, result.report())

    def test_rotated_triaxial_parent_accepts_scaled_quarter_turn(self):
        parent = (np.array([1., 2., 3., 4.]) / math.sqrt(30.)).tolist()
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                case = self.closed_parent_case(
                    solver, [128., 2., 1.], parent, [0., 0., 0., 1.], [1., 2., 1.])
                self.assert_local_turn_witness(case, -math.pi / 2, scale=[1., 2., .5])

    def test_axial_permutation_followed_by_parent_axis_turn(self):
        parent = (np.array([1., 2., 3., 4.]) / math.sqrt(30.)).tolist()
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                skeleton, pose, declaration = self.closed_parent_case(
                    solver, [128., 1., 1.], parent, [0., 0., 0., 1.], [1., 2., 1.])
                original = evaluate_fk(skeleton, pose)
                origin = original['b1'][:3, 3]
                reference = deepcopy(pose)
                rotation = qmul(quaternion([1., 0., 0.], 1.1), quaternion([0., 0., 1.], math.pi / 2))
                reference['bones']['b1'].update(rotation=rotation.tolist(), scale=[128., 1 / 128., 1.])
                pole = evaluate_fk(skeleton, reference)['b2'][:3, 3]
                result = solve_ik(skeleton, pose, declaration, origin, pole=pole)
                observed = self.assert_rigid_skin(skinned_rig(skeleton), result.pose, original, origin)
                np.testing.assert_allclose(observed['b2'][:3, 3], pole, rtol=0, atol=1e-12)
                self.assertTrue(result.converged, result.report())

    def test_triaxial_axis_exchange_with_roundoff_in_the_returned_pose(self):
        parent = (np.array([1., 2., 3., 4.]) / math.sqrt(30.)).tolist()
        for solver in ('two-bone', 'fabrik'):
            with self.subTest(solver=solver):
                skeleton, pose, declaration = self.closed_parent_case(
                    solver, [32., 2., 1.], parent, [0., 0., 0., 1.], [1., 2., 1.])
                original = evaluate_fk(skeleton, pose)
                origin = original['b1'][:3, 3]
                # Exchange X and Z and negate all three axes. The explicit
                # world half turn is attainable with local scales (32, 1, 1/32).
                frame = qmatrix(parent)
                turn = frame @ (-np.eye(3)[:, [2, 1, 0]]) @ frame.T
                pole = origin + turn @ (original['b2'][:3, 3] - origin)
                result = solve_ik(skeleton, pose, declaration, origin, pole=pole)
                observed = self.assert_rigid_skin(skinned_rig(skeleton), result.pose, original, origin)
                np.testing.assert_allclose(observed['b2'][:3, 3], pole, rtol=0, atol=1e-12)
                self.assertTrue(result.converged, result.report())

    def test_two_bone_oblique_first_segment_under_axial_scale(self):
        self.assert_attainable_pole('two-bone', [2., 1., 1.], [0., 0., 0., 1.], [1., 1., 0.])

    def test_fabrik_oblique_first_segment_under_axial_scale(self):
        self.assert_attainable_pole('fabrik', [2., 1., 1.], [0., 0., 0., 1.], [1., 1., 0.])

    def test_rotated_uniform_parent(self):
        self.assert_attainable_pole('fabrik', [2., 2., 2.],
                                    quaternion([0., 0., 1.], .6), [0., 1., 0.])

    def test_perpendicular_first_segment_under_axial_scale(self):
        self.assert_attainable_pole('fabrik', [2., 1., 1.], [0., 0., 0., 1.], [0., 1., 0.])

    def test_oblique_first_segment_under_uniform_parent(self):
        self.assert_attainable_pole('fabrik', [1., 1., 1.], [0., 0., 0., 1.], [1., 1., 0.])


if __name__ == '__main__':
    unittest.main()
