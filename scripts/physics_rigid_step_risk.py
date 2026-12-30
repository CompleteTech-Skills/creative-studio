"""Offline warning for rigid bodies that may cross between solver samples.

This advisory assumes constant velocity between supplied endpoint states. It
does not perform collision detection or backend admission.
"""
from __future__ import annotations

import math
from fractions import Fraction

from physics_contracts import validate_contract

DEFAULT_CANDIDATE_LIMIT = 100_000


def _rotate(q, v):
    x, y, z, w = q
    tx, ty, tz = 2*(y*v[2]-z*v[1]), 2*(z*v[0]-x*v[2]), 2*(x*v[1]-y*v[0])
    return (v[0]+w*tx+y*tz-z*ty,
            v[1]+w*ty+z*tx-x*tz,
            v[2]+w*tz+x*ty-y*tx)


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw*bx+ax*bw+ay*bz-az*by,
            aw*by-ax*bz+ay*bw+az*bx,
            aw*bz+ax*by-ay*bx+az*bw,
            aw*bw-ax*bx-ay*by-az*bz)


def _add(a, b):
    return tuple(x+y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _compose(parent, local):
    return (_add(parent['translation'], _rotate(parent['rotation'], local['translation'])),
            _qmul(parent['rotation'], local['rotation']))


def _inverse_rotate(q, v):
    return _rotate((-q[0], -q[1], -q[2], q[3]), v)


def _vector(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f'{label} must be a three-component vector')
    result = tuple(float(x) for x in value)
    if not all(math.isfinite(x) for x in result):
        raise ValueError(f'{label} must be finite')
    return result


def _state(value, body_id):
    if isinstance(value, dict):
        translation = _vector(value.get('translation'), f'{body_id} translation')
        rotation = value.get('rotation', [0, 0, 0, 1])
        if not isinstance(rotation, (list, tuple)) or len(rotation) != 4:
            raise ValueError(f'{body_id} rotation must be an XYZW quaternion')
        rotation = tuple(float(x) for x in rotation)
        if not all(math.isfinite(x) for x in rotation):
            raise ValueError(f'{body_id} rotation must be finite')
        return dict(translation=translation, rotation=rotation)
    return dict(translation=_vector(value, f'{body_id} translation'), rotation=(0., 0., 0., 1.))


def _overlaps(center, half, radius):
    distance2 = sum(max(abs(x)-h, 0.0)**2 for x, h in zip(center, half))
    return distance2 <= radius*radius


def _segment_hits_box(start, end, half):
    """Closed segment versus expanded box, using a conservative slab test."""
    low, high = 0.0, 1.0
    for a, b, extent in zip(start, end, half):
        delta = b-a
        if delta == 0:
            if abs(a) > extent:
                return False
            continue
        t0, t1 = (-extent-a)/delta, (extent-a)/delta
        if t0 > t1:
            t0, t1 = t1, t0
        low, high = max(low, t0), min(high, t1)
        if low > high:
            return False
    return True


def analyze_step(world, states_before, states_after, candidate_limit=DEFAULT_CANDIDATE_LIMIT):
    """Find possible sphere/box crossings between two native-step endpoint states.

    The state maps body IDs to translation vectors or rigid transforms. Work
    stops at ``candidate_limit`` sphere/box pairs; filtering is not applied.
    """
    validate_contract(world)
    if type(candidate_limit) is not int or candidate_limit < 0:
        raise ValueError('candidate_limit must be a nonnegative integer')
    step = Fraction(world['solver']['fixed_step']['numerator'],
                    world['solver']['fixed_step']['denominator'] * world['solver']['substeps'])
    spheres, boxes = [], []
    for body in world['bodies']:
        if body['mode'] == 'dynamic':
            for collider in body['colliders']:
                if collider['shape']['type'] == 'sphere':
                    spheres.append((body, collider))
        elif body['mode'] == 'static':
            for collider in body['colliders']:
                if collider['shape']['type'] == 'box':
                    boxes.append((body, collider))

    findings, examined, truncated = [], 0, False
    for body, sphere in spheres:
        if body['id'] not in states_before or body['id'] not in states_after:
            raise ValueError(f'missing endpoint state for {body["id"]}')
        before, after = _state(states_before[body['id']], body['id']), _state(states_after[body['id']], body['id'])
        for fixed, box in boxes:
            if examined >= candidate_limit:
                truncated = True
                break
            examined += 1
            box_pose = _compose(fixed['transform'], box['transform'])
            sphere_before = _compose(before, sphere['transform'])[0]
            sphere_after = _compose(after, sphere['transform'])[0]
            start = _inverse_rotate(box_pose[1], _sub(sphere_before, box_pose[0]))
            end = _inverse_rotate(box_pose[1], _sub(sphere_after, box_pose[0]))
            size = box['shape']['size']
            half = tuple(component/2 for component in size)
            radius = sphere['shape']['radius']
            # Initial or final overlap is not a missed-between-samples crossing.
            if _overlaps(start, half, radius) or _overlaps(end, half, radius):
                continue
            if _segment_hits_box(start, end, tuple(component+radius for component in half)):
                findings.append(dict(body_id=body['id'], sphere_collider_id=sphere['id'],
                    box_body_id=fixed['id'], box_collider_id=box['id'],
                    step_duration=dict(numerator=step.numerator, denominator=step.denominator),
                    displacement=[after['translation'][i]-before['translation'][i] for i in range(3)],
                    thickness=min(size)))
        if truncated:
            break
    return dict(findings=findings, candidates_examined=examined, truncated=truncated,
                assumptions=['constant-velocity'],
                limitations=['rotation and acceleration are unsupported',
                             'moving obstacles are unsupported',
                             'collision filtering is unsupported'])
