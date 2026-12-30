"""Bounded offline collider filter queries for validated PhysicsWorld v1 data.

The query describes filter eligibility only. It does not test geometry, change
backend admission, or calculate physical response.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any

from physics_contracts import validate_contract


def query_collision_pairs(world: dict[str, Any], *, max_candidates: int = 100_000) -> dict[str, list[dict[str, Any]]]:
    """Enumerate eligible and excluded unordered collider pairs deterministically.

    The limit bounds all unordered collider-pair work before result construction.
    Same-body combinations are reported as exclusions. Pair records retain
    body and collider IDs; eligible records have kind
    ``contact`` or ``sensor`` and excluded records include a reason.
    """
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError('max_candidates must be a positive integer.')
    validate_contract(world, 'PhysicsWorld')

    colliders = []
    for body in world['bodies']:
        for collider in body['colliders']:
            colliders.append((body['id'], collider))
    colliders.sort(key=lambda item: (item[0], item[1]['id']))
    candidate_work = len(colliders) * (len(colliders) - 1) // 2
    if candidate_work > max_candidates:
        raise ValueError(f'Collider pair candidate work {candidate_work} exceeds limit {max_candidates}.')

    disabled_connections = {
        frozenset((joint['body_a'], joint['body_b']))
        for joint in world['joints'] if not joint['collide_connected']
    }
    pairs = []
    excluded = []
    for (body_a, collider_a), (body_b, collider_b) in combinations(colliders, 2):
        record = {
            'body_a': body_a,
            'collider_a': collider_a['id'],
            'body_b': body_b,
            'collider_b': collider_b['id'],
        }
        if body_a == body_b:
            excluded.append({**record, 'reason': 'self-body'})
        elif frozenset((body_a, body_b)) in disabled_connections:
            excluded.append({**record, 'reason': 'joint-collide-disabled'})
        elif not ((collider_a['group'] & collider_b['mask']) and
                  (collider_b['group'] & collider_a['mask'])):
            excluded.append({**record, 'reason': 'filter-mask'})
        else:
            pairs.append({**record, 'kind': 'sensor' if collider_a['sensor'] or collider_b['sensor'] else 'contact'})

    key = lambda item: (item['body_a'], item['collider_a'], item['body_b'], item['collider_b'])
    pairs.sort(key=key)
    excluded.sort(key=key)
    return {'pairs': pairs, 'excluded': excluded}
