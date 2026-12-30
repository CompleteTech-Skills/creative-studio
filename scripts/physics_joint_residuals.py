"""Measure sampled canonical anchor residuals for supported PhysicsJoints.

This is a geometric diagnostic, not a solver. Sampled body poses are world
transforms; joint anchors are rigid transforms in their respective body-local
frames. Vectors and translations are meters, rotations are XYZW quaternions,
and matrices act on column vectors in the canonical physics coordinate system.
For hinges, ``axis`` is local to each authored anchor frame; antiparallel axes
represent the same hinge line.
"""
from __future__ import annotations

import math

import numpy as np

from rig_math import matrix_quaternion, qangle, transform_matrix, transform_points, unit, vector


SUPPORTED_JOINTS = frozenset(('fixed', 'ball', 'hinge'))
DEFAULT_MAX_SAMPLES = 10000


def _transform(value, label):
    if not isinstance(value, dict) or set(value) != {'translation', 'rotation'}:
        raise ValueError(f'{label} must be a canonical rigid transform with translation and rotation.')
    try:
        translation = vector(value.get('translation', [0, 0, 0]))
        rotation = vector(value.get('rotation', [0, 0, 0, 1]), 4)
        length = math.hypot(*rotation)
        if length <= 1e-10 or not math.isfinite(length):
            raise ValueError('invalid quaternion')
        rotation = rotation / length
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{label} must contain a finite rigid transform.') from exc
    return {'translation': translation.tolist(), 'rotation': rotation.tolist()}


def _frame(value, index):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'Sample {index} frame must be a finite number.')
    return value


def _worst(rows, key):
    # max is stable on ties and therefore retains the first sampled frame.
    row = max(rows, key=lambda item: item[key])
    return {'frame': row['frame'], 'value': row[key]}


def measure_joint_residuals(world, samples, *, max_samples=DEFAULT_MAX_SAMPLES):
    """Return per-joint residuals and worst samples for a finite pose sequence.

    ``world`` supplies ``joints``. Each sample has ``frame`` and a ``bodies``
    mapping from stable body IDs to canonical world rigid transforms. At least
    one sample is required and ``max_samples`` bounds memory and work.

    Fixed joints report anchor separation and the angular difference of their
    world anchor frames. Ball joints report anchor separation. Hinges report
    anchor separation and the unsigned angle between the two world anchor-axis
    directions. Unsupported joint types or missing endpoint poses raise
    ``ValueError`` rather than yielding incomplete measurements.
    """
    if not isinstance(world, dict):
        raise ValueError('Physics world must be an object.')
    if (isinstance(max_samples, bool) or not isinstance(max_samples, int)
            or not 1 <= max_samples <= DEFAULT_MAX_SAMPLES):
        raise ValueError(f'max_samples must be an integer from 1 to {DEFAULT_MAX_SAMPLES}.')
    joints = world.get('joints')
    if not isinstance(joints, (list, tuple)):
        raise ValueError('Physics world joints must be a sequence.')
    if not isinstance(samples, (list, tuple)) or not samples:
        raise ValueError('At least one finite sample sequence is required.')
    if len(samples) > max_samples:
        raise ValueError(f'Sample count exceeds max_samples ({max_samples}).')

    prepared = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict) or not isinstance(sample.get('bodies'), dict):
            raise ValueError(f'Sample {index} must contain a bodies mapping.')
        frame = _frame(sample.get('frame'), index)
        poses = {body_id: _transform(pose, f'Sample {index} body {body_id!r}')
                 for body_id, pose in sample['bodies'].items()}
        prepared.append((frame, poses))

    output = []
    seen = set()
    for joint in joints:
        if not isinstance(joint, dict):
            raise ValueError('Each joint must be an object.')
        jid, kind = joint.get('id'), joint.get('type')
        if not isinstance(jid, str) or not jid or jid in seen:
            raise ValueError('Joint IDs must be unique nonempty strings.')
        seen.add(jid)
        if kind not in SUPPORTED_JOINTS:
            raise ValueError(f'Unsupported joint type: {kind!r}.')
        body_a, body_b = joint.get('body_a'), joint.get('body_b')
        if not isinstance(body_a, str) or not isinstance(body_b, str) or body_a == body_b:
            raise ValueError(f'Joint {jid!r} must name two distinct bodies.')
        anchor_a = _transform(joint.get('anchor_a'), f'Joint {jid} anchor_a')
        anchor_b = _transform(joint.get('anchor_b'), f'Joint {jid} anchor_b')
        try:
            axis = unit(vector(joint.get('axis')))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'Joint {jid!r} needs a finite nonzero axis.') from exc
        if not np.isfinite(axis).all():
            raise ValueError(f'Joint {jid!r} needs a finite nonzero axis.')

        rows = []
        for frame, poses in prepared:
            if body_a not in poses or body_b not in poses:
                raise ValueError(f'Joint {jid!r} endpoint pose is missing at frame {frame}.')
            wa = transform_matrix(poses[body_a]) @ transform_matrix(anchor_a)
            wb = transform_matrix(poses[body_b]) @ transform_matrix(anchor_b)
            pa = transform_points(wa, np.zeros((1, 3)))[0]
            pb = transform_points(wb, np.zeros((1, 3)))[0]
            row = {'frame': frame, 'anchor_separation_m': float(math.hypot(*(pb - pa)))}
            if kind == 'fixed':
                row['rotation_error_rad'] = float(qangle(matrix_quaternion(wa), matrix_quaternion(wb)))
            elif kind == 'hinge':
                aa = wa[:3, :3] @ axis
                ab = wb[:3, :3] @ axis
                dot = min(1.0, max(-1.0, abs(float(np.dot(aa, ab)))))
                row['hinge_axis_misalignment_rad'] = float(math.acos(dot))
            rows.append(row)
        worst = {'anchor_separation_m': _worst(rows, 'anchor_separation_m')}
        if kind == 'fixed':
            worst['rotation_error_rad'] = _worst(rows, 'rotation_error_rad')
        elif kind == 'hinge':
            worst['hinge_axis_misalignment_rad'] = _worst(rows, 'hinge_axis_misalignment_rad')
        output.append({'id': jid, 'type': kind, 'body_a': body_a, 'body_b': body_b,
                       'samples': rows, 'worst': worst})
    return {'sample_count': len(prepared), 'joints': output}
