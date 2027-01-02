"""Deterministic local joint limits and world-space aim/copy constraints."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import math
import numpy as np
from rig_contracts import validate_contract
from rig_errors import require
from rig_math import (IDENTITY_Q, axis_angle, decompose, qangle, qbetween, qinverse, qmul,
                      quaternion, signed_twist, slerp, swing_twist, transform_points, unit, vector)
from rig_skeleton import evaluate_fk, hierarchy_order


_AIM_COINCIDENCE_THRESHOLD = 1e-8
_CHANGE_RELATIVE_TOLERANCE = 1e-5
_CHANGE_ABSOLUTE_TOLERANCE = 1e-8


def constraint_order(skeleton: dict, constraints: list[dict]) -> list[dict]:
    bones = {b['id']: b for b in skeleton['bones']}
    graph = {name: ([b['parent']] if b['parent'] else []) for name, b in bones.items()}
    ids = set()
    for c in constraints:
        validate_contract(c, 'JointConstraint')
        require(c['id'] not in ids, 'RIG_CONSTRAINT_ID', 'Constraint IDs must be unique.')
        ids.add(c['id'])
        require(c['bone'] in bones, 'RIG_CONSTRAINT_REFERENCE', 'Constraint bone is missing.')
        require(not c.get('lock_translation_scale', False) or c['type'] == 'hinge',
                'RIG_CONSTRAINT_TYPE', 'Translation and scale locking requires a hinge.')
        if c['type'] in ('hinge', 'swing-twist', 'translation'):
            require('minimum' in c and 'maximum' in c and c['minimum'] <= c['maximum'],
                    'RIG_CONSTRAINT_RANGE', 'Constraint limits must be ordered.')
        if c['type'] in ('hinge', 'swing-twist'):
            require(-math.pi <= c['minimum'] <= c['maximum'] <= math.pi,
                    'RIG_CONSTRAINT_RANGE', 'Angular limits must be within [-pi, pi] radians.')
        if c['type'] in ('hinge', 'swing-twist', 'aim'):
            unit(c.get('axis', [0, 1, 0]))
        if c['type'] in ('ball', 'swing-twist'):
            require(0 < c.get('swing', math.pi) <= math.pi, 'RIG_CONSTRAINT_RANGE', 'Swing limit must be within pi radians.')
        if c['type'] in ('copy-position', 'copy-rotation') or (c['type'] == 'aim' and 'target' in c):
            require(c.get('target') in bones, 'RIG_CONSTRAINT_REFERENCE', 'Constraint target is missing.')
            graph[c['bone']].append(c['target'])
        if c['type'] == 'aim':
            require('target' in c or 'point' in c, 'RIG_CONSTRAINT_REFERENCE', 'Aim needs a real spatial target.')
    active, done, order = set(), set(), []
    def visit(name):
        require(name not in active, 'RIG_CONSTRAINT_CYCLE', 'Constraint dependency graph has a cycle.', asset=name)
        if name in done:return
        active.add(name)
        for dependency in graph[name]:visit(dependency)
        active.remove(name);done.add(name);order.append(name)
    for name in hierarchy_order(skeleton):visit(name)
    priority = {name: i for i, name in enumerate(order)}
    # Finish positions before world-space rotations, and keep angular limits last.
    def phase(c):
        if c['type'] == 'scale':return -1
        if c['type'] == 'copy-position':return 0
        if c['type'] == 'translation':return 1
        if c['type'] in ('hinge', 'ball', 'swing-twist', 'locked'):return 3
        return 2
    return sorted(constraints, key=lambda c: (priority[c['bone']], phase(c), c['id']))


def clamp_twist(angle: float, minimum: float, maximum: float) -> float:
    """Clamp an angle to an arc, measuring endpoint distance around the circle."""
    # The half turn has two representations, either of which can be in range.
    for candidate in (angle, angle + math.tau, angle - math.tau):
        if minimum <= candidate <= maximum:
            return candidate
    def distance(endpoint):
        return abs((angle - endpoint + math.pi) % math.tau - math.pi)
    lower, upper = distance(minimum), distance(maximum)
    if math.isclose(lower, upper, rel_tol=0., abs_tol=1e-14):
        # Preserve the original linear clamp's choice for symmetric limits.
        return float(np.clip(angle, minimum, maximum))
    return minimum if lower < upper else maximum


def _rotation_delta(rest, rotation) -> np.ndarray:
    # Multiplying inverse(rest) by rest can leave a spurious unlocked
    # component. Match both stored and normalized rest exactly, in either
    # sign, so a genuinely small rotation still reaches the constraint.
    rest = np.asarray(rest, dtype=float)
    normalized = quaternion(rest)
    if (np.array_equal(rotation, rest) or np.array_equal(rotation, -rest)
            or np.array_equal(rotation, normalized) or np.array_equal(rotation, -normalized)):
        return np.array(IDENTITY_Q)
    # Form the relative rotation before normalizing the key. At a half
    # turn, rounding an exact zero scalar can reverse a twist limit tie.
    inverse = normalized * [-1., -1., -1., 1.]
    delta = quaternion(qmul(inverse, vector(rotation, 4)))
    if abs(delta[3]) <= .9995:  # Same near-rotation threshold as slerp.
        return -delta if delta[3] < 0 else delta

    rotation = quaternion(rotation)
    scalar = np.dot(normalized, rotation)
    if scalar < 0:
        rotation, scalar = -rotation, -scalar
    # Inverse rest times rest has zero vector part. Subtract first so
    # nearly equal products cannot cancel a small local rotation.
    delta = qmul(inverse, rotation - normalized)
    delta[3] = scalar
    return quaternion(delta)


def _at_swing_limit(rotation: np.ndarray, maximum: float) -> np.ndarray:
    """Place an over-limit rotation on the boundary along its shortest arc."""
    # Interpolation can overshoot small limits. Normalize even tiny axes
    # before axis_angle applies its direction-vector validity check.
    axis = rotation[:3] if rotation[3] >= 0 else -rotation[:3]
    return axis_angle(axis / math.hypot(*axis), maximum)


def _apply_world_constraint(skeleton: dict, result: dict, bone: dict, constraint: dict,
                            values: dict, frame_diagnostics) -> None:
    """Apply a copy or aim operation using the currently constrained world pose."""
    world = evaluate_fk(skeleton, result)
    parent_world = world[bone['parent']] if bone['parent'] else np.eye(4)
    with frame_diagnostics(bone['id']):
        current = decompose(world[bone['id']])
    factor = constraint.get('influence', 1.)
    kind = constraint['type']
    if kind == 'copy-position':
        target = world[constraint['target']][:3, 3]
        location = np.asarray(current['translation'])*(1-factor) + target*factor
        values['translation'] = transform_points(np.linalg.inv(parent_world), np.array([location]))[0].tolist()
        return

    if kind == 'copy-rotation':
        with frame_diagnostics(constraint['target']):
            desired = decompose(world[constraint['target']])['rotation']
    else:
        target = world[constraint['target']][:3, 3] if 'target' in constraint else vector(constraint['point'])
        direction = target-world[bone['id']][:3, 3]
        require(np.linalg.norm(direction) > _AIM_COINCIDENCE_THRESHOLD,
                'RIG_AIM_TARGET', 'Aim target coincides with the bone head.')
        current_axis = world[bone['id']][:3, :3] @ unit(constraint.get('axis', [0, 1, 0]))
        desired = qmul(qbetween(current_axis, direction), current['rotation'])
    desired = slerp(current['rotation'], desired, factor)
    with frame_diagnostics(bone['parent']):
        parent_q = decompose(parent_world)['rotation']
    values['rotation'] = quaternion(qmul(qinverse(parent_q), desired)).tolist()


def apply_constraints(skeleton: dict, pose: dict, constraints: list[dict], *, ordered=False,
                      frame_diagnostics=nullcontext) -> tuple[dict, list[dict]]:
    """Apply a batch, with optional diagnostic contexts for world frame reads.

    Hinges with lock_translation_scale restore both local properties to rest.
    Ordinary hinges only constrain rotation.
    """
    result = deepcopy(pose)
    # deepcopy preserves aliases, but constraint writes must stay local to each bone.
    result['bones'] = {name: dict(channels) for name, channels in result['bones'].items()}
    bones = {b['id']: b for b in skeleton['bones']}
    changes = []
    batch = list(constraints) if ordered else constraint_order(skeleton, constraints)
    locks = {}
    for c in batch:
        if c['type'] == 'hinge' and c.get('lock_translation_scale', False):
            locks.setdefault(c['bone'], c)
    locked = set()
    lock_changes = set()
    for c in batch:
        # Scale and position constraints finish first, then the hinge lock fixes the frame
        # seen by aim/copy-rotation and all subsequent angular constraints.
        name = c['bone']
        if c['type'] not in ('scale', 'copy-position', 'translation') and name in locks and name not in locked:
            bone = bones[name]
            values = result['bones'].setdefault(name, {})
            if any(not np.allclose(values.get(key, bone['rest'][key]), bone['rest'][key], rtol=0, atol=1e-8)
                   for key in ('translation', 'scale')):
                lock_changes.add(locks[name]['id'])
            for key in ('translation', 'scale'):
                values[key] = list(bone['rest'][key])
            locked.add(name)
        bone = bones[c['bone']]
        values = result['bones'].setdefault(bone['id'], {})
        before = dict(values)
        rest_q = bone['rest']['rotation']
        q = values.get('rotation', rest_q)
        delta = _rotation_delta(rest_q, q)
        axis = c.get('axis', [0, 1, 0])
        kind = c['type']
        if kind == 'scale':
            values['scale'] = list(bone['rest']['scale'])
        elif kind in ('hinge', 'swing-twist'):
            swing, twist = swing_twist(delta, axis)
            angle = clamp_twist(signed_twist(twist, axis), c['minimum'], c['maximum'])
            if kind == 'hinge':swing = np.array(IDENTITY_Q)
            elif qangle(swing) > c.get('swing', math.pi):
                swing = _at_swing_limit(swing, c['swing'])
            values['rotation'] = quaternion(qmul(rest_q, qmul(swing, axis_angle(axis, float(angle))))).tolist()
        elif kind == 'ball':
            maximum = c.get('swing', math.pi)
            if qangle(delta) > maximum:
                values['rotation'] = quaternion(qmul(rest_q, _at_swing_limit(delta, maximum))).tolist()
        elif kind == 'locked':
            # Project in half-angle space. A fixed cutoff on the quaternion
            # vector can erase a retained rotation when playback locks it again.
            v = delta[:3].copy()
            length = math.hypot(*v)
            v[c.get('axes', [0, 1, 2])] = 0
            remaining = math.hypot(*v)
            if not remaining:
                limited = IDENTITY_Q
            elif remaining == length:
                limited = np.r_[v, delta[3]]
            else:
                half = math.atan2(length, delta[3]) * (remaining / length)
                limited = np.r_[v * (math.sin(half) / remaining), math.cos(half)]
            values['rotation'] = quaternion(qmul(rest_q, limited)).tolist()
        elif kind == 'translation':
            v = vector(values.get('translation', bone['rest']['translation']))-vector(bone['rest']['translation'])
            axes = c.get('axes', [0, 1, 2]);v[axes] = np.clip(v[axes], c['minimum'], c['maximum'])
            values['translation'] = (v+vector(bone['rest']['translation'])).tolist()
        else:
            _apply_world_constraint(skeleton, result, bone, c, values, frame_diagnostics)
        changed = any(not np.allclose(value, before.get(key, bone['rest'][key]),
                                      rtol=0 if kind == 'scale' else _CHANGE_RELATIVE_TOLERANCE,
                                      atol=_CHANGE_ABSOLUTE_TOLERANCE)
                      for key, value in values.items())
        if changed or c['id'] in lock_changes:changes.append(dict(constraint=c['id'], bone=bone['id'], type=kind))
    return result, changes
