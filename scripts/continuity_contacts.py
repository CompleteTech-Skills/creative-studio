"""Measure native contact continuity across exact animation clip samples."""
from __future__ import annotations

import numpy as np

from rig_animation import contact_is_active, evaluate_animation
from rig_errors import require
from rig_math import transform_points
from rig_skeleton import evaluate_fk


def _mapping(value, name):
    if value is None:
        return np.eye(4)
    matrix = np.asarray(value, dtype=float)
    require(matrix.shape == (4, 4) and np.isfinite(matrix).all() and
            np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-10),
            'CONTINUITY_WORLD_MAPPING', f'{name} must be a finite affine 4x4 matrix.')
    return matrix


def _find_contact(clip, chain, time):
    return [contact for contact in clip['contacts'] if contact['chain'] == chain and
            contact_is_active(contact, time, clip['duration'])]


def _evaluate(rig, clip, time, chain, mapping):
    if chain not in {item['id'] for item in rig.manifest.get('controllers', {}).get('ik', [])}:
        return dict(status='missing-chain', measured=False, endpoint=None, target=None,
                    target_error=None, contact_id=None, reason=f'IK chain {chain!r} is missing.')
    evaluated = evaluate_animation(rig, clip, time, contacts=True, constraints=True)
    active = _find_contact(clip, chain, evaluated['time'])
    if len(active) != 1:
        return dict(status='inactive', measured=False, endpoint=None, target=None,
                    target_error=None, contact_id=None,
                    reason='No unique native contact is active at this sample.')
    contact = active[0]
    solve = next((item for item in evaluated['contacts']
                  if item['chain'] == chain and item['id'] == contact['id']), None)
    if solve is None:
        return dict(status='failed', measured=False, endpoint=None, target=None,
                    target_error=None, contact_id=contact['id'],
                    reason='Native evaluator returned no report for the active contact.')
    if not solve.get('reachable'):
        return dict(status='unreachable', measured=False, endpoint=None, target=None,
                    target_error=None, contact_id=contact['id'],
                    reason='Native contact target is unreachable.')
    if not solve.get('converged'):
        return dict(status='failed', measured=False, endpoint=None, target=None,
                    target_error=None, contact_id=contact['id'],
                    reason='Native contact solve did not converge.')

    # Re-evaluate FK after every chain has run; a later solve can move a shared
    # ancestor and invalidate an endpoint from an earlier solver report.
    final_fk = evaluate_fk(rig.skeleton, evaluated['pose'])
    chain_def = next(item for item in rig.manifest['controllers']['ik'] if item['id'] == chain)
    endpoint_local = final_fk[chain_def['bones'][-1]][:3, 3]
    endpoint_world = transform_points(mapping, np.asarray([endpoint_local]))[0]
    target_world = transform_points(mapping, np.asarray([solve['target']], dtype=float))[0]
    error = float(np.linalg.norm(endpoint_world-target_world))
    return dict(status='measured', measured=True, endpoint=endpoint_world,
                target=target_world, target_error=error, contact_id=contact['id'], reason=None)


def compare_contact_boundaries(rig, clip_a, sample_a, clip_b, sample_b, chain_pairs,
                               *, world_a=None, world_b=None):
    """Compare mapped end effectors and target errors across a clip boundary.

    ``chain_pairs`` maps a shared contact label to ``(chain_a, chain_b)``.
    Sample arguments are exact numeric clip times. World matrices map each
    clip's rig space into one common comparison space.
    """
    a = rig.clips[clip_a] if isinstance(clip_a, str) else clip_a
    b = rig.clips[clip_b] if isinstance(clip_b, str) else clip_b
    time_a, time_b = float(sample_a), float(sample_b)
    require(np.isfinite([time_a, time_b]).all() and time_a >= 0 and time_b >= 0,
            'CONTINUITY_SAMPLE', 'Boundary sample times must be finite and nonnegative.')
    require(time_a <= a['duration'] and time_b <= b['duration'], 'CONTINUITY_SAMPLE',
            'Boundary samples must lie within their clips; native evaluation would clamp them.')
    mapping_a, mapping_b = _mapping(world_a, 'world_a'), _mapping(world_b, 'world_b')
    require(isinstance(chain_pairs, dict) and bool(chain_pairs),
            'CONTINUITY_CHAIN_PAIRS', 'Explicit contact chain correspondences are required.')
    records = []
    for label, pair in chain_pairs.items():
        require(isinstance(pair, (tuple, list)) and len(pair) == 2,
                'CONTINUITY_CHAIN_PAIRS', 'Each contact correspondence must name two chains.')
        chain_a, chain_b = pair
        left = _evaluate(rig, a, time_a, chain_a, mapping_a)
        right = _evaluate(rig, b, time_b, chain_b, mapping_b)
        status = 'measured' if left['measured'] and right['measured'] else (
            left['status'] if not left['measured'] else right['status'])
        displacement = (float(np.linalg.norm(right['endpoint']-left['endpoint']))
                        if status == 'measured' else None)
        records.append(dict(id=str(label), status=status, measured=status == 'measured',
                            clips=[a['id'], b['id']], samples=[time_a, time_b],
                            chain_ids=[chain_a, chain_b],
                            contact_ids=[left['contact_id'], right['contact_id']],
                            displacement_m=displacement,
                            target_error_a_m=left['target_error'],
                            target_error_b_m=right['target_error'],
                            target_a_world=(left['target'].tolist() if left['target'] is not None else None),
                            target_b_world=(right['target'].tolist() if right['target'] is not None else None),
                            reason=(left['reason'] or right['reason']) if status != 'measured' else None))
    return dict(kind='contact-continuity-measurement', schema_version=1, contacts=records)
