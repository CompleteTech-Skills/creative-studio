"""Bounded ASCII BVH writer for canonical :class:`rig_bvh.BvhMotion` values."""
from __future__ import annotations

import math

import numpy as np

from rig_bvh import (MAX_BYTES, MAX_DEPTH, MAX_END_SITES, MAX_FRAMES, MAX_JOINTS,
                     MAX_SAMPLES, BvhMotion)
from rig_errors import RigError, require
from rig_math import matrix_quaternion, qinverse, qmatrix, qmul, quaternion

_UNITS = {'m': 1., 'cm': .01, 'inch': .0254}


def _matrix(order, angles):
    result = np.eye(3)
    for axis, angle in zip(order, angles):
        c, s = math.cos(angle), math.sin(angle)
        if axis == 'X':
            part = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        elif axis == 'Y':
            part = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        else:
            part = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        result = result @ part
    return result


def _euler(target, order, previous):
    """Solve the three-axis product close to the prior representative.

    Damped least squares on the matrix residual remains well conditioned at
    gimbal lock; the prior frame resolves its one-dimensional ambiguity.
    """
    x = np.asarray(previous, dtype=float).copy()
    if not order:
        require(np.max(np.abs(target - np.eye(3))) < 2e-7,
                'BVH_MOTION', 'Rotation is not representable by the declared channels.')
        return x
    for _ in range(48):
        residual = (target - _matrix(order, x)).ravel()
        if np.linalg.norm(residual) < 2e-13:
            break
        jac = np.empty((9, len(order)))
        delta = 1e-6
        for i in range(len(order)):
            moved = x.copy(); moved[i] += delta
            jac[:, i] = ((_matrix(order, moved) - _matrix(order, x)) / delta).ravel()
        step = np.linalg.solve(jac.T @ jac + np.eye(len(order)) * 1e-12, jac.T @ residual)
        if np.linalg.norm(step) > 1:
            step /= np.linalg.norm(step)
        x += step
        if np.linalg.norm(step) < 1e-13:
            break
    # Normalize each angle to the nearest equivalent turn relative to previous.
    x += 2 * math.pi * np.round((np.asarray(previous) - x) / (2 * math.pi))
    require(np.max(np.abs(target - _matrix(order, x))) < 2e-7,
            'BVH_MOTION', 'Rotation cannot be represented by the declared Euler channels.')
    return x


def write_bvh(motion: BvhMotion, *, source_unit: str, source_basis) -> bytes:
    """Serialize a bounded motion to deterministic ASCII BVH bytes.

    ``source_basis`` maps source column vectors to canonical coordinates.
    ``source_unit`` selects the units used by hierarchy and position channels.
    """
    require(isinstance(motion, BvhMotion), 'BVH_MOTION', 'Expected a BvhMotion value.')
    require(source_unit in _UNITS, 'BVH_UNIT', 'Unsupported source unit.')
    try:
        basis = np.asarray(source_basis, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RigError('BVH_BASIS', 'Expected a proper orthonormal source basis.') from exc
    require(basis.shape == (3, 3) and np.isfinite(basis).all()
            and np.allclose(basis.T @ basis, np.eye(3), atol=1e-8, rtol=0)
            and abs(np.linalg.det(basis) - 1) < 1e-8,
            'BVH_BASIS', 'Expected a proper orthonormal source basis.')
    joints = motion.joints
    require(0 < len(joints) <= MAX_JOINTS, 'BVH_LIMIT', 'Joint count exceeds its limit.')
    require(math.isfinite(motion.frame_time) and motion.frame_time > 0,
            'BVH_HEADER', 'Frame time must be finite and positive.')
    times = np.asarray(motion.times, dtype=float)
    translations = np.asarray(motion.translations, dtype=float)
    rotations = np.asarray(motion.rotations, dtype=float)
    frames = len(times) if times.ndim == 1 else 0
    require(0 < frames <= MAX_FRAMES, 'BVH_LIMIT', 'Frame count exceeds its limit or is zero.')
    require(translations.shape == (frames, len(joints), 3)
            and rotations.shape == (frames, len(joints), 4), 'BVH_MOTION', 'Motion array dimensions do not match hierarchy.')
    require(np.isfinite(times).all() and np.isfinite(translations).all() and np.isfinite(rotations).all(),
            'BVH_NUMBER', 'Motion values must be finite.')
    expected = np.arange(frames, dtype=float) * motion.frame_time
    require(np.allclose(times, expected, atol=1e-9, rtol=1e-9), 'BVH_HEADER', 'Frame times must be uniformly spaced.')
    channels_total = sum(len(j.channels) for j in joints)
    require(channels_total > 0 and frames * channels_total <= MAX_SAMPLES
            and frames * len(joints) * 7 <= MAX_SAMPLES, 'BVH_LIMIT', 'Motion exceeds its aggregate sample limit.')
    depths = []
    names = set()
    end_count = 0
    for i, joint in enumerate(joints):
        require(isinstance(joint.name, str) and joint.name and joint.name not in names
                and not any(c.isspace() or c in '{}' for c in joint.name), 'BVH_HEADER', 'Joint names must be unique tokens.')
        names.add(joint.name)
        require((joint.parent is None) == (i == 0)
                and (joint.parent is None or isinstance(joint.parent, int) and 0 <= joint.parent < i),
                'BVH_HEADER', 'Hierarchy must be a single preorder tree.')
        depth = 1 if joint.parent is None else depths[joint.parent] + 1
        require(depth <= MAX_DEPTH, 'BVH_LIMIT', 'Hierarchy exceeds its depth limit.')
        depths.append(depth)
        require(len(set(joint.channels)) == len(joint.channels)
                and all(c in {a + k for a in 'XYZ' for k in ('position', 'rotation')} for c in joint.channels),
                'BVH_HEADER', 'Channels must be known and unique per joint.')
        require(np.isfinite(joint.offset).all(), 'BVH_NUMBER', 'Joint offsets must be finite.')
        end_count += len(joint.end_sites)
        require(all(len(site) == 3 and np.isfinite(site).all() for site in joint.end_sites), 'BVH_NUMBER', 'End Site offsets must be finite.')
    require(end_count <= MAX_END_SITES, 'BVH_LIMIT', 'Hierarchy exceeds its End Site limit.')
    # A flat preorder list is emitted recursively, preserving child order.
    children = [[] for _ in joints]
    for i, joint in enumerate(joints[1:], 1):
        children[joint.parent].append(i)
    preorder = []

    def collect_preorder(index):
        preorder.append(index)
        for child in children[index]:
            collect_preorder(child)

    collect_preorder(0)
    require(preorder == list(range(len(joints))), 'BVH_HEADER',
            'Joint indices must follow hierarchy preorder.')
    scale = _UNITS[source_unit]
    lines = []
    output_size = 0

    def line(value):
        nonlocal output_size
        require(value.isascii(), 'BVH_ASCII', 'Joint names must be ASCII.')
        output_size += len(value) + 1
        require(output_size <= MAX_BYTES, 'BVH_LIMIT', 'BVH output exceeds its byte limit.')
        lines.append(value)

    line('HIERARCHY')

    def emit(index, indent):
        joint = joints[index]
        pad = ' ' * indent
        lines.append(pad + ('ROOT ' if index == 0 else 'JOINT ') + joint.name)
        lines.append(pad + '{')
        offset = basis.T @ np.asarray(joint.offset) / scale
        require(np.isfinite(offset).all(), 'BVH_NUMBER', 'Converted offset must be finite.')
        line(pad + '  OFFSET ' + ' '.join(format(float(v), '.17g') for v in offset))
        line(pad + '  CHANNELS ' + str(len(joint.channels)) + (' ' + ' '.join(joint.channels) if joint.channels else ''))
        for site in joint.end_sites:
            source = basis.T @ np.asarray(site) / scale
            require(np.isfinite(source).all(), 'BVH_NUMBER', 'Converted End Site offset must be finite.')
            line(pad + '  End Site')
            line(pad + '  {')
            line(pad + '    OFFSET ' + ' '.join(format(float(v), '.17g') for v in source))
            line(pad + '  }')
        for child in children[index]:
            emit(child, indent + 2)
        line(pad + '}')

    emit(0, 0)
    line('MOTION')
    line(f'Frames: {frames}')
    line('Frame Time: ' + format(float(motion.frame_time), '.17g'))
    basis_q = matrix_quaternion(basis)
    previous = [np.zeros(sum(c.endswith('rotation') for c in j.channels)) for j in joints]
    for frame in range(frames):
        row = []
        for index, joint in enumerate(joints):
            source_t = basis.T @ translations[frame, index] / scale
            require(np.isfinite(source_t).all(), 'BVH_NUMBER', 'Converted translation must be finite.')
            p_axes = [c[0] for c in joint.channels if c.endswith('position')]
            for axis, value in enumerate(source_t):
                if 'XYZ'[axis] not in p_axes:
                    require(abs(value) <= 1e-8, 'BVH_MOTION', 'Translation is not representable by declared channels.')
            q = rotations[frame, index]
            norm = float(np.linalg.norm(q))
            require(norm > 1e-10, 'BVH_MOTION', 'Rotation quaternion cannot be zero.')
            source_q = quaternion(qmul(qmul(qinverse(basis_q), quaternion(q)), basis_q))
            target = qmatrix(source_q)
            rot_axes = ''.join(c[0] for c in joint.channels if c.endswith('rotation'))
            angles = _euler(target, rot_axes, previous[index]) if frame else _euler(target, rot_axes, np.zeros(len(rot_axes)))
            previous[index] = angles
            for channel in joint.channels:
                if channel.endswith('position'):
                    row.append(format(float(source_t['XYZ'.index(channel[0])]), '.17g'))
                else:
                    row.append(format(math.degrees(float(angles[rot_axes.index(channel[0])])), '.17g'))
        line(' '.join(row))
    payload = ('\n'.join(lines) + '\n').encode('ascii')
    return payload
