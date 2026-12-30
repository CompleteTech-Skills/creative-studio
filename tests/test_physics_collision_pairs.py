"""Offline collision-filter query tests; no geometry or solver is involved."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from physics_collision_pairs import query_collision_pairs
from test_physics_contracts import fixture


def add_body(world, identifier, collider_specs, mode='static'):
    body = copy.deepcopy(world['bodies'][0])
    body.update(id=identifier, mode=mode,
                authority={'dynamic': 'physics', 'static': 'static'}[mode],
                mass=copy.deepcopy(body['mass']), colliders=[])
    body['mass']['kilograms'] = 1 if mode == 'dynamic' else 0
    if mode == 'static':
        body['mass']['inertia'] = [[0, 0, 0]] * 3
    for index, (group, mask, sensor) in enumerate(collider_specs):
        collider = copy.deepcopy(world['bodies'][0]['colliders'][0])
        collider.update(id=f'{identifier}-c{index}', group=group, mask=mask, sensor=sensor)
        body['colliders'].append(collider)
    world['bodies'].append(body)
    return body


def pair_key(record):
    return (record['body_a'], record['collider_a'], record['body_b'], record['collider_b'])


def eligible(left, right):
    return bool(left['group'] & right['mask']) and bool(right['group'] & left['mask'])


class PhysicsCollisionPairTests(unittest.TestCase):
    def test_matches_independent_bidirectional_enumeration_and_keeps_compound_identity(self):
        world = fixture()
        a = world['bodies'][0]
        a['id'] = 'a'
        a['colliders'][0].update(id='a0', group=0x80000000, mask=0x80000002, sensor=False)
        a['colliders'].append(copy.deepcopy(a['colliders'][0]))
        a['colliders'][1].update(id='a1', group=2, mask=0, sensor=True)
        b = add_body(world, 'b', [(2, 0x80000000, False), (0x80000000, 0xffffffff, True)])
        c = add_body(world, 'c', [(1, 0xffffffff, False)])
        world['bodies'].reverse()

        result = query_collision_pairs(world)
        self.assertEqual(set(result), {'pairs', 'excluded'})
        all_expected = []
        for left_body, right_body in [(a, b), (a, c), (b, c)]:
            for left in left_body['colliders']:
                for right in right_body['colliders']:
                    key = (left_body['id'], left['id'], right_body['id'], right['id'])
                    all_expected.append((key, eligible(left, right), left['sensor'] or right['sensor']))
        for body in (a, b, c):
            for left_index, left in enumerate(body['colliders']):
                for right in body['colliders'][left_index + 1:]:
                    key = (body['id'], left['id'], body['id'], right['id'])
                    all_expected.append((key, False, left['sensor'] or right['sensor']))
        expected_pairs = {key for key, allowed, _ in all_expected if allowed}
        self.assertEqual({pair_key(item) for item in result['pairs']}, expected_pairs)
        self.assertEqual({pair_key(item) for item in result['excluded']},
                         {key for key, allowed, _ in all_expected if not allowed})
        self.assertEqual([pair_key(item) for item in result['pairs']], sorted(expected_pairs))
        self.assertTrue(all(item['kind'] == ('sensor' if sensor else 'contact')
                            for item in result['pairs'] for key, allowed, sensor in all_expected
                            if pair_key(item) == key and allowed))
        reasons = {pair_key(item): item['reason'] for item in result['excluded']}
        self.assertTrue(all(reasons[key] == ('self-body' if key[0] == key[2] else 'filter-mask')
                            for key, _, _ in all_expected if key in reasons))

    def test_self_pairs_and_disabled_joint_exclusions_explain_reason(self):
        world = fixture()
        a = world['bodies'][0]
        a['id'] = 'a'
        a['colliders'][0].update(id='a0', group=1, mask=1)
        a['colliders'].append(copy.deepcopy(a['colliders'][0]))
        a['colliders'][1]['id'] = 'a1'
        b = add_body(world, 'b', [(1, 1, False)], mode='dynamic')
        world['joints'] = [dict(id='j', type='fixed', body_a='a', body_b='b',
            anchor_a=dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1]),
            anchor_b=dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1]),
            axis=[1, 0, 0], limits=[0, 0], stiffness=0, damping=0,
            motor_velocity=0, motor_max_force=0, break_force=1, collide_connected=False)]
        result = query_collision_pairs(world)
        self.assertEqual(result['pairs'], [])
        reasons = {pair_key(item): item['reason'] for item in result['excluded']}
        self.assertEqual(reasons[('a', 'a0', 'a', 'a1')], 'self-body')
        self.assertEqual(reasons[('a', 'a0', 'b', 'b-c0')], 'joint-collide-disabled')
        self.assertEqual(reasons[('a', 'a1', 'b', 'b-c0')], 'joint-collide-disabled')

    def test_candidate_limit_rejects_before_query_result(self):
        world = fixture()
        a = world['bodies'][0]
        a['colliders'][0]['group'] = a['colliders'][0]['mask'] = 1
        a['colliders'] = [copy.deepcopy(a['colliders'][0]) for _ in range(8)]
        for i, collider in enumerate(a['colliders']):
            collider['id'] = f'a{i}'
        b = add_body(world, 'b', [(1, 1, False)] * 8)
        for i, collider in enumerate(b['colliders']):
            collider['id'] = f'b{i}'
        with self.assertRaises(ValueError):
            query_collision_pairs(world, max_candidates=119)
        result = query_collision_pairs(world, max_candidates=120)
        self.assertEqual(len(result['pairs']), 64)


if __name__ == '__main__':
    unittest.main()
