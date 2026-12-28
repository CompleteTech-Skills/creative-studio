import copy
import json
import math
from pathlib import Path
import unittest

import numpy as np

from test_rig_cad_kinematics_contracts import assembly
from cad_kinematics_rig import compile_revolute_constraints
from rig_constraints import apply_constraints, constraint_order
from rig_contracts import schemas
from rig_errors import RigError
from rig_math import axis_angle, qmul, transform_points
from rig_skeleton import evaluate_fk, neutral_pose, skeleton_from_heads


class CadRigTests(unittest.TestCase):
    def setUp(self):
        self.assembly = assembly()
        self.assembly['links'] = self.assembly['links'][:3]
        self.assembly['joints'] = self.assembly['joints'][:2]
        self.assembly['couplers'] = []
        self.skeleton = skeleton_from_heads([
            dict(id='root', role='root', parent=None, head=[1, 2, 3], tail=[2, 2, 3], roll=.4),
            dict(id='arm', role='arm', parent='root', head=[2, 3, 3], tail=[2, 3, 4], roll=.6),
            dict(id='other', role='arm', parent='root', head=[1, 3, 3], tail=[1, 4, 3], roll=-.3),
        ])
        self.mapping = {'base': 'root', 'gear1': 'arm', 'gear2': 'other'}
        bones = {b['id']: b for b in self.skeleton['bones']}
        for joint in self.assembly['joints']:
            joint['origin_m'] = bones[self.mapping[joint['child']]]['rest']['translation']
        self.assembly['joints'][0]['axis'] = [0, 0, 1]
        self.assembly['joints'][0]['limits']['angular_rad'] = [-.4, .7]

    def compile(self):
        return compile_revolute_constraints(self.assembly, self.skeleton, self.mapping)

    def test_rotated_rest_fk_limits_and_swing(self):
        original = copy.deepcopy((self.assembly, self.skeleton, self.mapping))
        constraints = self.compile()
        self.assertEqual((self.assembly, self.skeleton, self.mapping), original)
        constraint = next(c for c in constraints if c['bone'] == 'arm')
        self.assertEqual((constraint['minimum'], constraint['maximum']), (-.4, .7))
        rest = evaluate_fk(self.skeleton)
        parent_axis = np.array([0., 0., 1.])
        world_axis = rest['root'][:3, :3] @ parent_axis
        expected_axis = rest['arm'][:3, :3].T @ world_axis
        np.testing.assert_allclose(constraint['axis'], expected_axis, atol=1e-8)
        self.assertFalse(np.allclose(expected_axis, parent_axis))
        bone = next(b for b in self.skeleton['bones'] if b['id'] == 'arm')
        # Swing followed by twist must retain only the limited twist.
        orthogonal = np.cross(expected_axis, [1, 0, 0])
        if np.linalg.norm(orthogonal) < .1:
            orthogonal = np.cross(expected_axis, [0, 1, 0])
        orthogonal /= np.linalg.norm(orthogonal)
        for requested, stop in [(-1., -.4), (1.2, .7)]:
            pose = neutral_pose(self.skeleton)
            delta = qmul(axis_angle(orthogonal, .3), axis_angle(expected_axis, requested))
            pose['bones']['arm'] = {'rotation': qmul(bone['rest']['rotation'], delta).tolist()}
            constrained, _ = apply_constraints(self.skeleton, pose, constraints)
            world = evaluate_fk(self.skeleton, constrained)
            expected_rotation = rest['root'][:3, :3] @ rotation(parent_axis, stop) @ rest['root'][:3, :3].T @ rest['arm'][:3, :3]
            np.testing.assert_allclose(world['arm'][:3, :3], expected_rotation, atol=1e-8)
            np.testing.assert_allclose(world['arm'][:3, 3], rest['arm'][:3, 3], atol=1e-8)
            point = np.array([[.3, .5, -.2]])
            expected_point = rest['arm'][:3, 3] + expected_rotation @ point[0]
            np.testing.assert_allclose(transform_points(world['arm'], point)[0], expected_point, atol=1e-8)

    def test_reject_bad_inputs(self):
        cases = []
        a = copy.deepcopy(self.assembly); a['joints'][0]['type'] = 'prismatic'; a['joints'][0]['limits'] = {'linear_m': [0, 1]}; cases.append((a, self.skeleton, self.mapping))
        a = copy.deepcopy(self.assembly); a['couplers'] = assembly()['couplers']; cases.append((a, self.skeleton, self.mapping))
        for limits in ([-math.pi - .01, 0], [0, math.pi + .01]):
            a = copy.deepcopy(self.assembly); a['joints'][0]['limits']['angular_rad'] = limits; cases.append((a, self.skeleton, self.mapping))
        a = copy.deepcopy(self.assembly); a['joints'][0]['origin_m'] = [0, 0, 0]; cases.append((a, self.skeleton, self.mapping))
        a = copy.deepcopy(self.assembly); a['joints'][0]['parent'] = 'gear2'; cases.append((a, self.skeleton, self.mapping))
        a = copy.deepcopy(self.assembly); a['joints'][0]['axis'] = [0, 0, 2]; cases.append((a, self.skeleton, self.mapping))
        for mapping in ({'base': 'root', 'gear1': 'arm'}, {'base': 'root', 'gear1': 'arm', 'gear2': 'arm'},
                        {'base': 'root', 'gear1': 'arm', 'gear2': 'missing'}, {'base': 'root', 'gear1': 'arm', 'gear2': 'other', 'extra': 'other'},
                        {'base': 'arm', 'gear1': 'root', 'gear2': 'other'}):
            cases.append((self.assembly, self.skeleton, mapping))
        s = copy.deepcopy(self.skeleton); s['bones'][1]['rest']['scale'] = [2, 1, 1]; cases.append((self.assembly, s, self.mapping))
        for a, s, mapping in cases:
            with self.subTest(a=a, mapping=mapping):
                with self.assertRaises(RigError):
                    compile_revolute_constraints(a, s, mapping)

    def test_translation_and_scale_overrides_are_locked(self):
        constraints = json.loads(json.dumps(self.compile()))
        rest = evaluate_fk(self.skeleton)
        bone = next(b for b in self.skeleton['bones'] if b['id'] == 'arm')
        for override in ({'translation': [5, -2, 7]}, {'scale': [2, .5, 3]},
                         {'translation': [5, -2, 7], 'scale': [2, .5, 3]}):
            with self.subTest(override=override):
                pose = neutral_pose(self.skeleton)
                pose['bones']['arm'] = dict(override, rotation=bone['rest']['rotation'])
                original = copy.deepcopy(pose)
                constrained, changes = apply_constraints(self.skeleton, pose, constraints)
                self.assertEqual(pose, original)
                self.assertTrue(any(change['bone'] == 'arm' for change in changes))
                np.testing.assert_allclose(evaluate_fk(self.skeleton, constrained)['arm'], rest['arm'], atol=1e-8)

    def test_root_scale_is_locked_without_restricting_rigid_base_motion(self):
        constraints = json.loads(json.dumps(self.compile()))
        root = next(b for b in self.skeleton['bones'] if b['id'] == 'root')
        arm = next(b for b in self.skeleton['bones'] if b['id'] == 'arm')
        pose = neutral_pose(self.skeleton)
        pose['bones']['root'] = {'translation': [4, -3, 2],
                                 'rotation': qmul(root['rest']['rotation'], axis_angle([1, 0, 0], .5)).tolist(),
                                 'scale': [2, 1, .5]}
        pose['bones']['arm'] = {'rotation': qmul(arm['rest']['rotation'], axis_angle([0, 1, 0], .3)).tolist()}
        expected = copy.deepcopy(pose)
        expected['bones']['root']['scale'] = root['rest']['scale']
        expected, _ = apply_constraints(self.skeleton, expected, constraints)
        for ordered in (False, True):
            with self.subTest(ordered=ordered):
                held, changes = apply_constraints(self.skeleton, pose, constraints, ordered=ordered)
                self.assertEqual(held['bones']['root']['translation'], pose['bones']['root']['translation'])
                self.assertEqual(held['bones']['root']['rotation'], pose['bones']['root']['rotation'])
                self.assertEqual(held['bones']['root']['scale'], root['rest']['scale'])
                self.assertTrue(any(c['bone'] == 'root' for c in changes))
                for name in ('root', 'arm', 'other'):
                    np.testing.assert_allclose(evaluate_fk(self.skeleton, held)[name],
                                               evaluate_fk(self.skeleton, expected)[name], atol=1e-8)

    def test_shared_overrides_preserve_sibling_pivots(self):
        constraints = self.compile()
        rest = evaluate_fk(self.skeleton)
        pose = neutral_pose(self.skeleton)
        pose['bones'] = dict.fromkeys(['arm', 'other'], {})
        for source in (pose, json.loads(json.dumps(pose))):
            with self.subTest(shared=source is pose):
                constrained, _ = apply_constraints(self.skeleton, source, constraints)
                world = evaluate_fk(self.skeleton, constrained)
                for name in ('arm', 'other'):
                    np.testing.assert_allclose(world[name][:3, 3], rest[name][:3, 3], atol=1e-8)
                    self.assertEqual(source['bones'][name], {})

    def test_locked_hinge_restores_pivot_before_aim(self):
        constraints = self.compile()
        rest = evaluate_fk(self.skeleton)['arm']
        target = rest[:3, 3] + 2 * rest[:3, 1]
        constraints.append(dict(schema_version=1, id='scale-arm', type='scale', bone='arm'))
        constraints.append(dict(schema_version=1, id='copy-arm', type='copy-position',
                                bone='arm', target='other'))
        constraints.append(dict(schema_version=1, id='aim-arm', type='aim', bone='arm',
                                axis=[0, 1, 0], point=target.tolist()))
        pose = neutral_pose(self.skeleton)
        pose['bones']['arm'] = {'translation': [5, -2, 7], 'scale': [2, .5, 3]}
        for ordered in (False, True):
            with self.subTest(ordered=ordered):
                batch = constraint_order(self.skeleton, constraints) if ordered else constraints
                constrained, changes = apply_constraints(self.skeleton, pose, batch, ordered=ordered)
                world = evaluate_fk(self.skeleton, constrained)['arm']
                np.testing.assert_allclose(world[:3, 3], rest[:3, 3], atol=1e-8)
                np.testing.assert_allclose(world[:3, 1], rest[:3, 1], atol=1e-8)
                self.assertTrue(any(c['bone'] == 'arm' and c['type'] == 'hinge' for c in changes))

    def test_ordinary_hinge_keeps_translation_and_scale(self):
        constraints = self.compile()
        for constraint in constraints:
            constraint.pop('lock_translation_scale', None)
        pose = neutral_pose(self.skeleton)
        pose['bones']['arm'] = {'translation': [5, -2, 7], 'scale': [2, .5, 3]}
        constrained, _ = apply_constraints(self.skeleton, pose, constraints)
        self.assertEqual(constrained['bones']['arm']['translation'], [5, -2, 7])
        self.assertEqual(constrained['bones']['arm']['scale'], [2, .5, 3])

    def test_lock_flag_rejects_other_constraint_types(self):
        constraints = self.compile()
        next(c for c in constraints if c['type'] == 'hinge')['type'] = 'translation'
        with self.assertRaises(RigError):
            apply_constraints(self.skeleton, neutral_pose(self.skeleton), constraints)

    def test_published_rig_schemas_match_contract(self):
        profiles = Path(__file__).resolve().parents[1] / 'profiles'
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                self.assertEqual(json.loads((profiles / name).read_text(encoding='utf-8')), schema)


def rotation(axis, angle):
    from rig_math import transform_matrix
    return transform_matrix({'translation': [0, 0, 0], 'rotation': axis_angle(axis, angle), 'scale': [1, 1, 1]})[:3, :3]


if __name__ == '__main__':
    unittest.main()
