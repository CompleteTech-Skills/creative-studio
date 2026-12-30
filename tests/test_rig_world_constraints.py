"""World-space copy and aim constraint regression tests."""
from contextlib import contextmanager
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_constraints import apply_constraints
from rig_errors import RigError
from rig_math import axis_angle, decompose, qangle, slerp
from rig_skeleton import evaluate_fk, neutral_pose, skeleton_from_heads


def small_skeleton():
    specs = [
        dict(id='root', role='root', parent=None, head=[0, 0, 0], tail=[0, 1, 0]),
        dict(id='affected', role='affected', parent='root', head=[0, 1, 0], tail=[0, 2, 0]),
        dict(id='target', role='target', parent='root', head=[2, 1, 0], tail=[2, 2, 0]),
        dict(id='anchor', role='anchor', parent='root', head=[4, 1, 0], tail=[4, 2, 0]),
    ]
    return skeleton_from_heads(specs, source='procedural-fixture',
                               reference='Synthetic world-constraint test', confidence=1.)


def constraint(identifier, bone, kind, **fields):
    return dict(schema_version=1, id=identifier, bone=bone, type=kind, **fields)


class WorldConstraintTests(unittest.TestCase):
    def test_copy_rotation_interpolates_in_world_under_rotated_parent(self):
        skeleton = small_skeleton()
        pose = neutral_pose(skeleton)
        pose['bones'] = {
            'root': {'rotation': axis_angle([0, 0, 1], math.pi / 2).tolist()},
            'target': {'rotation': axis_angle([1, 0, 0], math.pi / 2).tolist()},
        }
        before = deepcopy(pose)
        start = decompose(evaluate_fk(skeleton, pose)['affected'])['rotation']
        goal = decompose(evaluate_fk(skeleton, pose)['target'])['rotation']
        expected_world = slerp(start, goal, .5)
        result, changes = apply_constraints(skeleton, pose, [constraint(
            'blend', 'affected', 'copy-rotation', target='target', influence=.5)])
        actual = decompose(evaluate_fk(skeleton, result)['affected'])['rotation']
        self.assertLess(qangle(actual, expected_world), 1e-10)
        self.assertEqual(changes, [dict(constraint='blend', bone='affected', type='copy-rotation')])
        self.assertEqual(pose, before)

    def test_root_aim_and_current_target_after_earlier_constraint(self):
        skeleton = small_skeleton()
        pose = neutral_pose(skeleton)
        original = deepcopy(pose)
        constraints = [
            constraint('root-aim', 'root', 'aim', point=[1, 0, 0], axis=[0, 1, 0]),
            constraint('move-target', 'target', 'copy-position', target='anchor'),
            constraint('follow-target', 'affected', 'copy-position', target='target'),
        ]
        result, changes = apply_constraints(skeleton, pose, constraints)
        world = evaluate_fk(skeleton, result)
        np.testing.assert_allclose(world['root'][:3, 1], [1, 0, 0], atol=1e-10)
        # Both copy-position operations sample the FK result after the root aim.
        np.testing.assert_allclose(world['target'][:3, 3], world['anchor'][:3, 3], atol=1e-10)
        np.testing.assert_allclose(world['affected'][:3, 3], world['target'][:3, 3], atol=1e-10)
        self.assertEqual(changes, [
            dict(constraint='root-aim', bone='root', type='aim'),
            dict(constraint='move-target', bone='target', type='copy-position'),
            dict(constraint='follow-target', bone='affected', type='copy-position'),
        ])
        self.assertEqual(pose, original)

    def test_diagnostic_scope_covers_bone_target_and_parent(self):
        skeleton = small_skeleton()
        pose = neutral_pose(skeleton)
        pose['bones'] = {'root': {'rotation': axis_angle([0, 0, 1], .4).tolist()},
                         'target': {'rotation': axis_angle([1, 0, 0], .7).tolist()}}
        observed = []

        @contextmanager
        def diagnostics(name):
            observed.append(('enter', name))
            try:
                yield
            finally:
                observed.append(('exit', name))

        apply_constraints(skeleton, pose, [constraint(
            'copy', 'affected', 'copy-rotation', target='target')], frame_diagnostics=diagnostics)
        self.assertEqual(observed, [('enter', 'affected'), ('exit', 'affected'),
                                    ('enter', 'target'), ('exit', 'target'),
                                    ('enter', 'root'), ('exit', 'root')])

    def test_aim_to_coincident_head_reports_existing_error(self):
        skeleton = small_skeleton()
        pose = neutral_pose(skeleton)
        head = evaluate_fk(skeleton, pose)['affected'][:3, 3].tolist()
        with self.assertRaises(RigError) as caught:
            apply_constraints(skeleton, pose, [constraint(
                'aim', 'affected', 'aim', point=head, axis=[0, 1, 0])])
        self.assertEqual(caught.exception.report['code'], 'RIG_AIM_TARGET')


if __name__ == '__main__':
    unittest.main()
