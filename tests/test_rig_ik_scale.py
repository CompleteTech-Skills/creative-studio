"""Non-uniform bone scale must never surface from IK as a mesh defect (#662)."""
from copy import deepcopy
import math
import json
import unittest
from unittest.mock import patch

import numpy as np

from test_rig_math import chain_skeleton
from rig_errors import RigError
from rig_ik import (_ik_distance, _placement_error, _scaled_segment_rotation, _scales_uniformly,
                    match_fk_to_ik, solve_ik)
from rig_math import axis_angle, decompose, qangle
from rig_skeleton import evaluate_fk, neutral_pose, skeleton_from_heads
from test_rig_controls import ik_chain

SOLVERS = ('two-bone', 'fabrik')


def scaled_pose(skeleton, scales, bends=()):
    pose = neutral_pose(skeleton)
    for name, scale in scales.items():
        pose['bones'].setdefault(name, {})['scale'] = scale
    for name, (axis, angle) in dict(bends).items():
        pose['bones'].setdefault(name, {})['rotation'] = axis_angle(axis, angle).tolist()
    return pose


class RigIkScaleTests(unittest.TestCase):
    def test_nested_fold_preserves_large_scale_and_reports_endpoint_shear(self):
        skeleton = chain_skeleton(4)
        chain = ik_chain(4, 'fabrik')
        # Stretch perpendicular to the bend plane leaves the matched fold intact.
        bend = ([1, 0, 0], math.pi - .001)
        pose = scaled_pose(skeleton, dict(b2=[1e160, 1, 1]), dict(b1=bend, b2=bend))
        with np.errstate(over='raise'):
            controls = match_fk_to_ik(skeleton, pose, chain)
            result = solve_ik(skeleton, pose, chain, **controls)
        self.assertTrue(result.converged, result.report())
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.residual_m, 0.)
        self.assertEqual(result.pose['bones']['b2'], pose['bones']['b2'])

        # Turning across the stretch shears the endpoint on both the matched
        # trial and the ordinary FABRIK pass.
        controls['orientation'] = axis_angle([0, 1, 0], .3).tolist()
        error = self.assert_scale_error(skeleton, pose, chain, **controls)
        self.assertEqual(error.report['asset'], 'b3')

    def test_scaled_ik_clamps_endpoint_twist_across_half_turn(self):
        skeleton = chain_skeleton()
        pose = scaled_pose(skeleton, dict(b0=[1, 1, 2]))
        axis = [0, 0, 1]
        limit = dict(schema_version=1, id='limit', bone='b2', type='hinge', axis=axis,
                     minimum=0, maximum=math.radians(150))
        goal = axis_angle(axis, math.radians(190)).tolist()
        for solver in SOLVERS:
            with self.subTest(solver=solver):
                result = solve_ik(skeleton, pose, ik_chain(solver=solver), [0, 2, 0],
                                  orientation=goal, constraints=[limit])
                self.assertAlmostEqual(result.residual_m, 0.)
                self.assertAlmostEqual(result.orientation_residual_rad, math.radians(40))
                self.assertLess(qangle(result.pose['bones']['b2']['rotation'],
                                       axis_angle(axis, limit['maximum'])), 1e-8)

    def test_fabrik_translation_limit_shortens_reach_without_scale_error(self):
        skeleton = chain_skeleton()
        chain = dict(ik_chain(solver='fabrik'), iterations=4)
        limit = dict(schema_version=1, id='pin', bone='b2', type='translation', minimum=0, maximum=0)
        for scale in ([1, 1.0000001, 1], [1, 1, 2]):
            with self.subTest(scale=scale):
                pose = scaled_pose(skeleton, dict(b0=scale))
                pose['bones']['b2'] = dict(translation=[0, 1.5, 0])
                result = solve_ik(skeleton, pose, chain, [2.2, 0, 0], pole=[0, 1, 0], constraints=[limit])
                self.assertTrue(result.reachable)
                self.assertFalse(result.converged)
                self.assertEqual(result.iterations, chain['iterations'])
                self.assertGreater(result.residual_m, .19)
                self.assertEqual(result.constraints_applied,
                                 [dict(constraint='pin', bone='b2', type='translation')])

    def test_fabrik_scale_error_uses_constrained_offset(self):
        skeleton = chain_skeleton()
        pose = scaled_pose(skeleton, dict(b0=[1, 2, 1]))
        pose['bones']['b2'] = dict(translation=[0, 1.5, 0])
        chain = dict(ik_chain(solver='fabrik'), iterations=4)
        limit = dict(schema_version=1, id='pin', bone='b2', type='translation', minimum=0, maximum=0)
        error = self.assert_scale_error(skeleton, pose, chain, [2.2, 0, 0], pole=[0, 1, 0], constraints=[limit])
        self.assertEqual(error.report['asset'], 'b1')
        self.assertAlmostEqual(error.report['expected'], 2.)

    def test_world_swing_recovers_endpoint_after_translation_limits(self):
        segment = 3e-5
        skeleton = skeleton_from_heads([
            dict(id=f'b{i}', role=f'b{i}', parent=f'b{i-1}' if i else None,
                 head=[0, i * segment, 0], tail=[0, (i + 1) * segment, 0])
            for i in range(3)
        ])
        pose = scaled_pose(skeleton, dict(b0=[2, 1, 1]))
        original = deepcopy(pose)
        constraints = [dict(schema_version=1, id=f'limit-{axis}', bone='b2', type='translation',
                            axes=[axis], minimum=offset, maximum=offset)
                       for axis, offset in enumerate([7.5e-6, -7.5e-6])]
        chain = ik_chain()
        target = [0, 5.54327719506772e-5, 0]

        result = solve_ik(skeleton, pose, chain, target, pole=[1, 0, 0], constraints=constraints)

        self.assertTrue(result.converged, result.report())
        endpoint = evaluate_fk(skeleton, result.pose)['b2'][:3, 3]
        self.assertLessEqual(math.dist(endpoint, target), chain['tolerance'])
        self.assertEqual([change['constraint'] for change in result.constraints_applied], ['limit-0', 'limit-1'])
        self.assertEqual(pose, original)

    def test_fabrik_copies_pose_once_per_ordered_constraint_batch(self):
        skeleton = chain_skeleton()
        pose = neutral_pose(skeleton)
        pose['morphs']['smile'] = .5
        chain = dict(ik_chain(solver='fabrik'), iterations=3)
        constraints = [dict(schema_version=1, id=f'lock-{i}', bone=f'b{i}', type='locked')
                       for i in range(3)]
        constraints.append(dict(schema_version=1, id='pin', bone='b2', type='translation',
                                minimum=0, maximum=0))

        for orientation, batches in ((None, 1), ([0, 0, 0, 1], 2)):
            with self.subTest(orientation=orientation):
                with patch('rig_constraints.deepcopy', wraps=deepcopy) as copy_pose:
                    result = solve_ik(skeleton, pose, chain, [1, 1, 0], constraints=constraints,
                                      orientation=orientation)

                self.assertTrue(result.reachable)
                self.assertFalse(result.converged)
                self.assertEqual(result.iterations, chain['iterations'])
                self.assertEqual(copy_pose.call_count, batches * result.iterations)
                self.assertEqual(result.pose['morphs'], pose['morphs'])
                self.assertIsNot(result.pose['morphs'], pose['morphs'])

    def test_world_swing_segment_misses_can_cancel(self):
        skeleton = chain_skeleton(4)
        pose = scaled_pose(skeleton, dict(b0=[2, 1, 1]))
        pose['bones'].update(b1=dict(translation=[0, 0, 0]), b2=dict(translation=[0, -.6, 0]))
        chain = dict(ik_chain(), bones=['b1', 'b2', 'b3'])
        target = [0, -.8, 0]
        result = solve_ik(skeleton, pose, chain, target, pole=[1, 0, 0])
        self.assertTrue(result.converged, result.report())
        endpoint = evaluate_fk(skeleton, result.pose)['b3'][:3, 3]
        self.assertLessEqual(math.dist(endpoint, target), chain['tolerance'])

    def test_scaled_contact_retry_keeps_travel_and_bend_direction(self):
        # Only the world swings cancel the two segment errors. On retry the
        # rest pole is behind the translated root unless it travels too.
        skeleton = chain_skeleton(4)
        pose = scaled_pose(skeleton, dict(b0=[2, 1, 1]))
        pose['bones']['b0']['translation'] = [10, 0, 0]
        pose['bones'].update(b1=dict(translation=[0, 0, 0]), b2=dict(translation=[0, -.6, 0]))
        chain = dict(ik_chain(), bones=['b1', 'b2', 'b3'], pole=[1, 0, 0])
        target = [10, -.8, 0]
        result = solve_ik(skeleton, pose, chain, target, contact_pose=pose)
        world = evaluate_fk(skeleton, result.pose)
        self.assertTrue(result.converged, result.report())
        self.assertGreater(world['b2'][0, 3], 10)
        self.assertLessEqual(math.dist(world['b3'][:3, 3], target), chain['tolerance'])

    def test_world_swing_recovers_coincident_aim(self):
        specs = [dict(id=f'b{i}', role=f'b{i}', parent=f'b{i-1}' if i else None,
                      head=[0, i, 0], tail=[0, i+1, 0]) for i in range(4)]
        # The parent-space swings put b3 at the marker's head. The original
        # world swings cancel their placement errors and leave a valid aim.
        x, y = .2488765584116083, -.9363291775690445
        specs.append(dict(id='marker', role='marker', parent='b0', head=[x, y, 0], tail=[x, y+1, 0]))
        skeleton = skeleton_from_heads(specs)
        pose = scaled_pose(skeleton, dict(b0=[2, 1, 1]))
        pose['bones'].update(b1=dict(translation=[0, 0, 0]), b2=dict(translation=[0, -.6, 0]))
        chain = dict(ik_chain(), bones=['b1', 'b2', 'b3'])
        aim = dict(schema_version=1, id='aim', bone='marker', type='aim', axis=[0, 1, 0], target='b3')
        target = [0, -.8, 0]
        result = solve_ik(skeleton, pose, chain, target, pole=[1, 0, 0], constraints=[aim])
        self.assertTrue(result.converged, result.report())
        self.assertLessEqual(math.dist(evaluate_fk(skeleton, result.pose)['b3'][:3, 3], target), chain['tolerance'])
        self.assertEqual(result.constraints_applied[0]['constraint'], 'aim')

    def test_distant_origin_does_not_turn_unreachable_target_into_scale_error(self):
        skeleton = chain_skeleton()
        origin = 900000000
        for solver in SOLVERS:
            for stretch in (2, 1.0000005):
                with self.subTest(solver=solver, stretch=stretch):
                    pose = scaled_pose(skeleton, dict(b0=[1, 1, stretch]))
                    pose['bones']['b0']['translation'] = [origin, 0, 0]
                    chain = dict(ik_chain(solver=solver), tolerance=1e-8)
                    result = solve_ik(skeleton, pose, chain, [origin+3, 4, 0], pole=[origin, 1, 0])
                    self.assertFalse(result.reachable)
                    self.assertFalse(result.converged)
                    self.assertAlmostEqual(result.residual_m, 3, delta=1e-6)

    def test_world_swing_avoids_shear_for_endpoint_copy_position_and_orientation(self):
        specs = [dict(id=f'b{i}', parent=f'b{i-1}' if i else None,
                      head=[0, i, 0], tail=[0, i+1, 0]) for i in range(3)]
        specs.append(dict(id='marker', parent='b0', head=[-.5, 3, 0], tail=[-.5, 4, 0]))
        skeleton = skeleton_from_heads([dict(spec, role=spec['id']) for spec in specs])
        pose = scaled_pose(skeleton, dict(b0=[2, 1, 1]))
        pose['bones']['b2'] = dict(translation=[1, 1, 0])
        copy = dict(schema_version=1, id='copy', bone='b2', type='copy-position', target='marker')
        chain = ik_chain()
        target = [-1, 3, 0]
        for orientation in (None, [0, 0, 0, 1]):
            with self.subTest(orientation=orientation):
                result = solve_ik(skeleton, pose, chain, target, pole=[0, 1, 0],
                                  constraints=iter([copy]), orientation=orientation)
                self.assertTrue(result.converged, result.report())
                endpoint = evaluate_fk(skeleton, result.pose)['b2']
                self.assertLessEqual(math.dist(endpoint[:3, 3], target), chain['tolerance'])
                self.assertTrue(result.constraints_applied)
                if orientation is not None:
                    np.testing.assert_allclose(decompose(endpoint)['rotation'], orientation, atol=1e-7)

        # The tilted goal also shears the endpoint on retry. Keep the first
        # diagnosis, which identifies the parent read to set orientation.
        tilted = axis_angle([0, 0, 1], math.pi / 4).tolist()
        error = self.assert_scale_error(skeleton, pose, chain, target, pole=[0, 1, 0],
                                        constraints=[copy], orientation=tilted)
        self.assertEqual(error.report['asset'], 'b1')

    def test_world_swing_recovers_unreadable_constraint_frame(self):
        # Only the world swing turns the small local Y column far enough
        # toward the stretched X axis for the copy to read the endpoint.
        specs = [dict(id=f'b{i}', role=f'b{i}', parent=f'b{i-1}' if i else None,
                      head=[0, i, 0], tail=[0, i+1, 0]) for i in range(3)]
        specs.append(dict(id='marker', role='marker', parent='b0', head=[-.5, 3, 0], tail=[-.5, 4, 0]))
        skeleton = skeleton_from_heads(specs)
        pose = scaled_pose(skeleton, dict(b0=[2, 1, 1], b1=[.5, .5, .5], b2=[1, 1.05e-10, 1]))
        pose['bones']['b2']['translation'] = [2, 2, 0]
        copy = dict(schema_version=1, id='copy', bone='b2', type='copy-position', target='marker')
        target = [-1, 3, 0]
        result = solve_ik(skeleton, pose, ik_chain(), target, pole=[0, 1, 0], constraints=[copy])
        self.assertTrue(result.converged, result.report())
        np.testing.assert_allclose(evaluate_fk(skeleton, result.pose)['b2'][:3, 3], target, atol=1e-5)

    def test_extended_chain_ignores_roundoff_in_unstretched_plane(self):
        skeleton = chain_skeleton()
        for solver in SOLVERS:
            for stretch in (2., 1.0000005):
                with self.subTest(solver=solver, stretch=stretch):
                    pose = scaled_pose(skeleton, dict(b0=[1, 1, stretch]))
                    pose['bones'].update(b1=dict(translation=[0, 1e8, 0]),
                                         b2=dict(translation=[0, 1e8, 0]))
                    chain = dict(ik_chain(solver=solver), tolerance=1e-8)
                    result = solve_ik(skeleton, pose, chain, [3e8, 3e8, 0], pole=[0, 1, 0])
                    self.assertFalse(result.reachable)
                    self.assertAlmostEqual(result.residual_m, math.hypot(3e8, 3e8) - 2e8, delta=1e-6)

    def test_extreme_orthogonal_frames_are_readable(self):
        skeleton = chain_skeleton(23)
        pose = scaled_pose(skeleton, {f'b{i}': [1e9, 1, 1] for i in range(20)})
        copy = dict(schema_version=1, id='copy', bone='b22', type='copy-rotation', target='b20')
        for solver in SOLVERS:
            with self.subTest(solver=solver):
                chain = dict(ik_chain(solver=solver), bones=['b20', 'b21', 'b22'])
                result = solve_ik(skeleton, pose, chain, [0, 22, 0],
                                  constraints=[copy], orientation=[0, 0, 0, 1])
                self.assertTrue(result.converged, result.report())
                json.dumps(result.report(), allow_nan=False)

    def test_unmodified_world_swings_do_not_repeat_constraint_batch(self):
        skeleton = chain_skeleton()
        pose = scaled_pose(skeleton, dict(b1=[1, 2, 1]), dict(b2=([1, 0, 0], .5)))
        aim = dict(schema_version=1, id='aim', bone='b2', type='aim', point=[3, 3, 0])
        with patch('rig_constraints.deepcopy', wraps=deepcopy) as copy_pose:
            self.assert_scale_error(skeleton, pose, ik_chain(), [1.2, .9, 0], constraints=[aim])
        self.assertEqual(copy_pose.call_count, 1)

    def test_constraints_can_correct_original_world_swing(self):
        skeleton = chain_skeleton()
        pose = scaled_pose(skeleton, dict(b0=[.25, 1, 1]))
        constraints = [dict(schema_version=1, id='lock', bone='b0', type='locked'),
                       dict(schema_version=1, id='hinge', bone='b1', type='hinge',
                            axis=[0, 0, 1], minimum=0, maximum=3*math.pi/4)]
        target = [-math.sqrt(2)/8, 1-math.sqrt(2)/2, 0]
        result = solve_ik(skeleton, pose, ik_chain(), target, pole=[1, 0, 0], constraints=constraints)
        self.assertTrue(result.converged, result.report())
        np.testing.assert_allclose(evaluate_fk(skeleton, result.pose)['b2'][:3, 3], target, atol=1e-5)
        self.assertTrue(result.constraints_applied)

    def test_large_finite_segment_report_is_json_serializable(self):
        skeleton = chain_skeleton(23)
        pose = scaled_pose(skeleton, {f'b{i}': [1e9, 1, 1] for i in range(20)})
        for solver in SOLVERS:
            with self.subTest(solver=solver):
                chain = dict(ik_chain(solver=solver), bones=['b20', 'b21', 'b22'])
                error = self.assert_scale_error(skeleton, pose, chain, [0, 20, 0], pole=[0, 21, 0])
                json.dumps(error.report, allow_nan=False)
                self.assertTrue(math.isfinite(error.report['observed']))
                self.assertGreater(error.report['observed'], 1e150)

    def test_unrepresentable_distances_raise_finite_diagnostics(self):
        self.assertEqual(_ik_distance([1e200, 0, 0], [0, 0, 0]), 1e200)
        for operation in (lambda: _ik_distance([1e308, 0, 0], [-1e308, 0, 0]),
                          lambda: _placement_error('b1', [1, 0, 0], [float('inf'), 0, 0])):
            with self.assertRaises(RigError) as caught:
                operation()
            self.assertEqual(caught.exception.report['code'], 'RIG_NONFINITE')
            json.dumps(caught.exception.report, allow_nan=False)

    def test_fold_preserves_half_turn_allowed_by_hinge(self):
        skeleton = chain_skeleton()
        pose = scaled_pose(skeleton, dict(b0=[1., 2., 1.]), dict(b0=([0, 1, 0], math.pi / 2)))
        hinge = dict(schema_version=1, id='hinge', bone='b1', type='hinge',
                     axis=[1, 0, 0], minimum=-math.pi, maximum=math.pi)
        for solver in SOLVERS:
            with self.subTest(solver=solver):
                result = solve_ik(skeleton, pose, ik_chain(solver=solver), [0, 0, 0],
                                  pole=[0, 1, 0], constraints=[hinge])
                self.assertTrue(result.converged, result.report())
                np.testing.assert_allclose(evaluate_fk(skeleton, result.pose)['b2'][:3, 3], [0, 0, 0], atol=1e-5)

    def test_large_finite_parent_frame_has_structured_result(self):
        skeleton = chain_skeleton(4)
        pose = scaled_pose(skeleton, dict(b0=[1e155, 1, 1]), dict(b1=([0, 1, 0], math.pi / 4)))
        for solver in SOLVERS:
            with self.subTest(solver=solver):
                chain = dict(ik_chain(solver=solver), bones=['b1', 'b2', 'b3'])
                try:
                    result = solve_ik(skeleton, pose, chain, [0, 2, 1])
                    self.assertTrue(math.isfinite(result.residual_m))
                except RigError as exc:
                    self.assertIn(exc.report['code'], ('RIG_SHEAR', 'RIG_IK_SCALE', 'RIG_SINGULAR_TRANSFORM'))

        for frame in (np.zeros((3, 3)), np.full((3, 3), np.inf)):
            with self.subTest(frame=frame):
                with self.assertRaises(RigError) as caught:
                    _scales_uniformly(frame)
                self.assertEqual(caught.exception.report['code'], 'RIG_SINGULAR_TRANSFORM')
        with self.assertRaises(RigError) as caught:
            _scaled_segment_rotation(np.diag([1., 1., 0.]), skeleton['bones'][1], {},
                                     np.array([0., 1., 0.]), np.array([0., 1., 0.]), 1e-5)
        self.assertEqual(caught.exception.report['code'], 'RIG_SINGULAR_TRANSFORM')

    def test_rounded_scale_miss_reports_segment(self):
        skeleton = chain_skeleton()
        pose = scaled_pose(skeleton, dict(b0=[1, 1.0000005, 1]))
        for solver in SOLVERS:
            with self.subTest(solver=solver):
                declaration = dict(ik_chain(solver=solver), tolerance=1e-7)
                error = self.assert_scale_error(skeleton, pose, declaration, [1, 1, 0], pole=[1, 0, 0])
                self.assertEqual(error.report['asset'], 'b1')

    def test_rounded_scale_can_change_direction_without_changing_length(self):
        # Mirror the diagonal endpoint offset. The rigid swing misses in
        # direction even though the two diagonals are equally long.
        skeleton = chain_skeleton()
        stretch = 1.0000005
        pose = scaled_pose(skeleton, dict(b0=[stretch, 1, 1]))
        pose['bones']['b2'] = dict(translation=[1, 1, 0])
        chain = dict(ik_chain(), tolerance=1e-7)
        error = self.assert_scale_error(skeleton, pose, chain, [-stretch, 2, 0], pole=[0, 1, 0])
        self.assertAlmostEqual(error.report['expected'], error.report['observed'], delta=chain['tolerance'])
        self.assertIn('direction', error.report['message'])

    def test_constraint_shear_identifies_separate_branch(self):
        specs = [dict(id=f'b{i}', parent=f'b{i-1}' if i else None,
                      head=[0, i, 0], tail=[0, i+1, 0]) for i in range(3)]
        specs += [dict(id='other', parent='b0', head=[3, 0, 0], tail=[3, 1, 0]),
                  dict(id='child', parent='other', head=[3, 1, 0], tail=[3, 2, 0]),
                  dict(id='tip', parent='child', head=[3, 2, 0], tail=[3, 3, 0])]
        for spec in specs:
            spec.update(role=spec['id'], deform=True)
        skeleton = skeleton_from_heads(specs, source='procedural-fixture', reference='branch', confidence=1.)
        pose = scaled_pose(skeleton, dict(other=[1, 2, 1]),
                           dict(child=([0, 0, 1], .6), tip=([0, 0, 1], -.6)))
        aim = dict(schema_version=1, id='aim', bone='child', type='aim', axis=[0, 1, 0], point=[4, 3, 0])
        for solver in SOLVERS:
            with self.subTest(solver=solver):
                error = self.assert_scale_error(skeleton, pose, ik_chain(solver=solver), [1, 1, 0], constraints=[aim])
                self.assertEqual(error.report['asset'], 'child')
                self.assertIn('ancestors', error.report['correction'])
                copy = dict(schema_version=1, id='copy', bone='b2', type='copy-rotation', target='child')
                error = self.assert_scale_error(skeleton, pose, ik_chain(solver=solver), [1, 1, 0], constraints=[copy])
                self.assertEqual(error.report['asset'], 'child')
                # The counter-rotated tip is readable, but its parent is sheared.
                tip_aim = dict(aim, bone='tip')
                error = self.assert_scale_error(skeleton, pose, ik_chain(solver=solver), [1, 1, 0], constraints=[tip_aim])
                self.assertEqual(error.report['asset'], 'child')
                # The preceding lock changes which frame fails in the same batch.
                lock = dict(schema_version=1, id='lock', bone='child', type='locked')
                error = self.assert_scale_error(skeleton, pose, ik_chain(solver=solver), [1, 1, 0],
                                                constraints=[tip_aim, lock])
                self.assertEqual(error.report['asset'], 'tip')

    def assert_scale_error(self, *args, **options):
        with self.assertRaises(RigError) as caught:
            solve_ik(*args, **options)
        self.assertEqual(caught.exception.report['code'], 'RIG_IK_SCALE')
        self.assertNotIn('mesh repair', str(caught.exception))
        self.assertIn('uniform scale', caught.exception.report['correction'])
        return caught.exception

    def assert_joints(self, skeleton, result, lengths, target, tolerance=1e-5):
        self.assertTrue(result.converged, result.report())
        world = evaluate_fk(skeleton, result.pose)
        points = np.array([world[f'b{i}'][:3, 3] for i in range(3)])
        np.testing.assert_allclose(points[2], target, atol=tolerance)
        np.testing.assert_allclose(np.linalg.norm(np.diff(points, axis=0), axis=1), lengths, atol=1e-9)

    def test_length_changing_scale_is_rejected_by_both_solvers(self):
        skeleton = chain_skeleton()
        pose = scaled_pose(skeleton, dict(b0=[1., 2., 1.]))
        original = deepcopy(pose)
        for solver in SOLVERS:
            for target in ([1., 1., 0.], [1.2, .9, 0.], [0., 0., 1.5]):
                with self.subTest(solver=solver, target=target):
                    error = self.assert_scale_error(skeleton, pose, ik_chain(solver=solver), target)
                    self.assertEqual(error.report['asset'], 'b1')
                    self.assertEqual(pose, original)

    def test_rest_and_ancestor_scale_are_rejected_like_pose_scale(self):
        rest = chain_skeleton()
        rest['bones'][0]['rest']['scale'] = [1., 2., 1.]
        for solver in SOLVERS:
            with self.subTest(solver=solver, source='rest'):
                self.assert_scale_error(rest, neutral_pose(rest), ik_chain(solver=solver), [1., 1., 0.])
            with self.subTest(solver=solver, source='ancestor'):
                skeleton = chain_skeleton(4)
                declaration = dict(ik_chain(solver=solver), bones=['b1', 'b2', 'b3'])
                self.assert_scale_error(skeleton, scaled_pose(skeleton, dict(b0=[1., 2., 1.])),
                                        declaration, [1., 2., 0.])

    def test_longer_fabrik_chain_is_rejected(self):
        skeleton = chain_skeleton(5)
        pose = scaled_pose(skeleton, dict(b1=[1., 2., 1.]))
        self.assert_scale_error(skeleton, pose, ik_chain(5, 'fabrik'), [2., 2., 0.])

    def test_fabrik_continues_past_an_unfinished_pass(self):
        # The first pass aims b3 where the scale of b2 changes its length. Later
        # passes find joint positions that keep every segment length.
        skeleton = chain_skeleton(5)
        target = [1., 2., 0.]
        result = solve_ik(skeleton, scaled_pose(skeleton, dict(b2=[1., 1., 2.])), ik_chain(5, 'fabrik'), target)
        self.assertTrue(result.converged, result.report())
        self.assertGreater(result.iterations, 1)
        world = evaluate_fk(skeleton, result.pose)
        points = np.array([world[f'b{i}'][:3, 3] for i in range(5)])
        np.testing.assert_allclose(points[-1], target, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(np.diff(points, axis=0), axis=1), np.ones(4), atol=1e-5)

    def test_rounded_uniform_scale_within_tolerance_converges(self):
        # Imported single-precision scales are rarely exactly uniform.
        skeleton = chain_skeleton(4)
        pose = scaled_pose(skeleton, dict(b1=[1., 1.0000001, 1.]))
        declaration = dict(ik_chain(4, 'fabrik'), tolerance=1e-7)
        result = solve_ik(skeleton, pose, declaration, [1., 2., 0.])
        self.assertTrue(result.converged, result.report())
        self.assertLessEqual(result.residual_m, 1e-7)

    def test_scale_that_does_not_reach_a_solved_segment_is_solved(self):
        # The last solved bone only scales the endpoint offset, and the
        # endpoint scales nothing in the chain. Neither length depends on pose.
        skeleton = chain_skeleton()
        for solver in SOLVERS:
            for bone, lengths in (('b1', [1., 2.]), ('b2', [1., 1.])):
                with self.subTest(solver=solver, bone=bone):
                    target = [1.2, .9, 0.]
                    result = solve_ik(skeleton, scaled_pose(skeleton, {bone: [1., 2., 1.]}),
                                      ik_chain(solver=solver), target)
                    self.assert_joints(skeleton, result, lengths, target)

    def test_scale_across_the_bend_plane_is_solved(self):
        # A Z stretch commutes with every rotation in the XY bend plane.
        skeleton = chain_skeleton()
        target = [1.2, .9, 0.]
        for solver in SOLVERS:
            with self.subTest(solver=solver):
                result = solve_ik(skeleton, scaled_pose(skeleton, dict(b0=[1., 1., 2.])),
                                  ik_chain(solver=solver), target, pole=[2., 0., 0.])
                self.assert_joints(skeleton, result, [1., 1.], target)
                self.assertAlmostEqual(evaluate_fk(skeleton, result.pose)['b1'][2, 3], 0.)

    def test_already_matched_seed_keeps_its_pose(self):
        skeleton = chain_skeleton()
        # The root rotates freely. Only bends below its scale are constrained.
        pose = scaled_pose(skeleton, dict(b0=[1., 2., 1.]), dict(b0=([1., 2., 3.], .7)))
        expected = evaluate_fk(skeleton, pose)
        for solver in SOLVERS:
            with self.subTest(solver=solver):
                declaration = ik_chain(solver=solver)
                match = match_fk_to_ik(skeleton, pose, declaration)
                result = solve_ik(skeleton, pose, declaration, match['target'], pole=match['pole'])
                self.assertTrue(result.converged, result.report())
                for name, matrix in evaluate_fk(skeleton, result.pose).items():
                    np.testing.assert_allclose(matrix, expected[name], atol=1e-7, err_msg=name)

    def test_seed_that_is_already_sheared_reports_scale(self):
        skeleton = chain_skeleton()
        pose = scaled_pose(skeleton, dict(b0=[1., 2., 1.]), dict(b1=([0., 0., 1.], .6)))
        with self.assertRaisesRegex(RigError, 'mesh repair'):
            decompose(evaluate_fk(skeleton, pose)['b1'])
        for solver in SOLVERS:
            with self.subTest(solver=solver):
                self.assert_scale_error(skeleton, pose, ik_chain(solver=solver), [1.2, .9, 0.])

    def test_orientation_and_constraint_shear_reports_scale(self):
        # The endpoint position is reachable, but turning its frame below the
        # scaled bone is not representable as a rotation and scale.
        skeleton = chain_skeleton()
        pose = scaled_pose(skeleton, dict(b1=[1., 2., 1.]))
        aim = dict(schema_version=1, id='aim', bone='b2', type='aim', axis=[0., 1., 0.], point=[3., 3., 0.])
        for solver in SOLVERS:
            declaration = ik_chain(solver=solver)
            with self.subTest(solver=solver, goal='orientation'):
                self.assert_scale_error(skeleton, pose, declaration, [1.2, .9, 0.],
                                        orientation=axis_angle([1., 0., 0.], .5).tolist())
            with self.subTest(solver=solver, goal='constraint'):
                bent = deepcopy(pose)
                bent['bones']['b2'] = dict(rotation=axis_angle([1., 0., 0.], .5).tolist())
                self.assert_scale_error(skeleton, bent, declaration, [1.2, .9, 0.], constraints=[aim])

    def test_uniform_scale_still_solves(self):
        skeleton = chain_skeleton()
        target = [1.2, .9, 0.]
        for solver in SOLVERS:
            for bone, lengths in (('b0', [2., 2.]), ('b1', [1., 2.]), ('b2', [1., 1.])):
                with self.subTest(solver=solver, bone=bone):
                    result = solve_ik(skeleton, scaled_pose(skeleton, {bone: [2., 2., 2.]}),
                                      ik_chain(solver=solver), target)
                    self.assert_joints(skeleton, result, lengths, target)


if __name__ == '__main__':
    unittest.main()
