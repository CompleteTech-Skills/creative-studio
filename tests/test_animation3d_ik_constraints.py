"""Native Animation3D IK constraint execution on real rig fixtures."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from rig_skeleton import evaluate_fk, neutral_pose
from rig_skinning import evaluate_deformation
from rig_test_helpers import fixture
from test_rig_math import chain_skeleton
from animation3d_ik_constraints import evaluate_ik_constraint


class Animation3DIKConstraintTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rig = fixture(Path(self.tmp.name), animated=False)
        self.pose = neutral_pose(self.rig.skeleton)

    @staticmethod
    def constraint(chain=('b0', 'b1', 'b2'), **changes):
        result = dict(id='reach', type='two_bone_ik', chain_bones=list(chain),
                      source={'kind': 'bone', 'actor_id': 'actor', 'bone_id': chain[-1], 'property': 'translation'},
                      target_position=[1.0, 1.5, 0.0], pole_target=[1.0, 1.0, 1.0],
                      enabled=True, weight=1.0, start_frame=0, end_frame=24)
        result.update(changes)
        return result

    def test_two_bone_reachable_goal_returns_detached_pose_and_fk_residual(self):
        before = deepcopy(self.pose)
        result = evaluate_ik_constraint(self.rig, self.pose, self.constraint(), 5)
        self.assertTrue(result['applied'])
        self.assertTrue(result['reachable'])
        self.assertTrue(result['converged'])
        self.assertIsNot(result['pose'], self.pose)
        self.assertEqual(self.pose, before)
        world = evaluate_fk(self.rig.skeleton, result['pose'])
        endpoint = world['b2'][:3, 3]
        self.assertAlmostEqual(result['residual_m'], float(np.linalg.norm(endpoint - [1.0, 1.5, 0.])), places=7)
        self.assertLess(result['residual_m'], 1e-5)

    def test_impossible_goal_reports_actual_residual_and_non_reachability(self):
        result = evaluate_ik_constraint(self.rig, self.pose,
            self.constraint(target_position=[20.0, 0.0, 0.0]), 5)
        self.assertFalse(result['reachable'])
        self.assertGreater(result['residual_m'], 10.0)
        world = evaluate_fk(self.rig.skeleton, result['pose'])
        endpoint = world['b2'][:3, 3]
        self.assertAlmostEqual(result['residual_m'], float(np.linalg.norm(endpoint - [20., 0., 0.])), places=7)

    def test_alternate_poles_produce_distinct_bend_and_weighted_vertex_motion(self):
        first = evaluate_ik_constraint(self.rig, self.pose, self.constraint(pole_target=[1., 1., 1.]), 5)
        second = evaluate_ik_constraint(self.rig, self.pose, self.constraint(pole_target=[-1., 1., 1.]), 5)
        a, b = evaluate_fk(self.rig.skeleton, first['pose']), evaluate_fk(self.rig.skeleton, second['pose'])
        self.assertGreater(float(np.linalg.norm(a['b1'][:3, 3] - b['b1'][:3, 3])), 1e-3)
        baseline = evaluate_deformation(self.rig, self.pose)
        moved = evaluate_deformation(self.rig, first['pose'])
        self.assertTrue(any(np.max(np.linalg.norm(moved[m.id]['positions'] - baseline[m.id]['positions'], axis=1)) > 1e-3
                            for m in self.rig.geometry.meshes))

    def test_active_ik_applies_and_reports_rig_controller_limits(self):
        self.rig.manifest['controllers']['constraints'] = [dict(
            schema_version=1, id='b1-hinge', bone='b1', type='hinge', axis=[0., 0., 1.],
            minimum=0., maximum=0.)]
        result = evaluate_ik_constraint(self.rig, self.pose, self.constraint(), 5)
        self.assertTrue(any(item['constraint'] == 'b1-hinge'
                            for item in result['constraints_applied']))

    def test_multi_bone_chain_executes_and_rejects_wrong_order(self):
        self.rig.manifest['skeleton'] = chain_skeleton(5)
        self.rig.manifest['controllers']['ik'] = [dict(schema_version=1, id='long',
            bones=['b0', 'b1', 'b2', 'b3', 'b4'], solver='fabrik', pole=[1, 0, 1], tolerance=1e-5, iterations=64)]
        pose = neutral_pose(self.rig.skeleton)
        chain = ['b0', 'b1', 'b2', 'b3', 'b4']
        goal = evaluate_ik_constraint(self.rig, pose,
            self.constraint(chain, type='multi_bone_ik', target_position=[1.0, 3.5, 0.0]), 5)
        self.assertTrue(goal['reachable'])
        self.assertTrue(goal['converged'])
        impossible = evaluate_ik_constraint(self.rig, pose,
            self.constraint(chain, type='multi_bone_ik', target_position=[20., 0., 0.]), 5)
        self.assertFalse(impossible['reachable'])
        self.assertFalse(impossible['converged'])
        self.assertGreater(impossible['residual_m'], 10.)
        with self.assertRaises(RigError):
            evaluate_ik_constraint(self.rig, pose,
                self.constraint(['b0', 'b2', 'b1', 'b3', 'b4'], type='multi_bone_ik'), 5)

    def test_disabled_and_inactive_constraints_return_unchanged_detached_pose(self):
        for values, frame in (({'enabled': False}, 5), ({'start_frame': 6}, 5), ({'end_frame': 5}, 5)):
            result = evaluate_ik_constraint(self.rig, self.pose, self.constraint(**values), frame)
            self.assertFalse(result['applied'])
            self.assertEqual(result['pose'], self.pose)
            self.assertIsNot(result['pose'], self.pose)

    def test_invalid_target_space_and_failed_evaluation_preserve_inputs(self):
        pose = deepcopy(self.pose)
        bad_space = self.constraint(coordinate_space='parent')
        with self.assertRaises(RigError):
            evaluate_ik_constraint(self.rig, pose, bad_space, 5)
        bad_target = self.constraint(target_position=[float('nan'), 0., 0.])
        with self.assertRaises(RigError):
            evaluate_ik_constraint(self.rig, pose, bad_target, 5)
        self.assertEqual(pose, self.pose)

    def test_unsupported_object_target_and_record_limits_fail_closed(self):
        for field, value in (
                ('target_object_id', 'crate-1'),
                ('position_limits', {'minimum': [0., 0., 0.], 'maximum': [1., 1., 1.]}),
                ('rotation_limits', {'minimum_rad': [0., 0., 0.], 'maximum_rad': [1., 1., 1.]})):
            with self.subTest(field=field):
                with self.assertRaises(RigError) as raised:
                    evaluate_ik_constraint(self.rig, self.pose, self.constraint(**{field: value}), 5)
                self.assertEqual(raised.exception.report['code'], 'ANIMATION_IK_SPACE')

    def test_target_bone_must_resolve_and_supported_partial_blend_is_measured(self):
        target = self.constraint(target={'kind': 'bone', 'actor_id': 'other', 'bone_id': 'b2'})
        with self.assertRaises(RigError):
            evaluate_ik_constraint(self.rig, self.pose, target, 5)
        conflicting_targets = self.constraint(target={
            'kind': 'bone', 'actor_id': 'other', 'bone_id': 'b2', 'property': 'translation'})
        with self.assertRaises(RigError) as raised:
            evaluate_ik_constraint(self.rig, self.pose, conflicting_targets, 5)
        self.assertEqual(raised.exception.report['code'], 'ANIMATION_IK_TARGET')
        partial = evaluate_ik_constraint(self.rig, self.pose, self.constraint(weight=.5), 5)
        self.assertTrue(partial['applied'])
        self.assertGreater(partial['residual_m'], 0.)


if __name__ == '__main__':
    unittest.main()
