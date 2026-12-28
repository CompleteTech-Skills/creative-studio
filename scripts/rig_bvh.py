"""Bounded BVH reader for right-handed, meter, +Y up/+Z forward rigs.

``source_basis`` maps source column vectors into canonical coordinates; it must
be a proper orthonormal 3x3 matrix. Channel rotations are multiplied in their
listed order (column-vector convention). Translations are channel deltas;
static offsets are kept separately. No resampling or rig/clip conversion occurs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np

from rig_errors import RigError, require
from rig_math import axis_angle, matrix_quaternion, qinverse, qmul, quaternion

MAX_BYTES = 32 * 1024 * 1024
MAX_DEPTH = 32
MAX_JOINTS = 256
MAX_END_SITES = 256
MAX_FRAMES = 250_000
# Bounds both incoming channel samples and decoded per-joint motion storage.
MAX_SAMPLES = 2_000_000
_CHANNELS = {axis + kind for axis in 'XYZ' for kind in ('position', 'rotation')}
_TOKEN = re.compile(r'[^\s{}]+|[{}]')
_NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z', re.ASCII)
_LINE_END = re.compile(r'\r\n|\r|\n')
_FIELD = re.compile(r'\S+')


@dataclass
class Joint:
    name: str
    parent: int | None
    offset: tuple[float, float, float]
    channels: tuple[str, ...]
    end_sites: tuple[tuple[float, float, float], ...]


@dataclass
class BvhMotion:
    joints: tuple[Joint, ...]
    frame_time: float
    times: np.ndarray
    translations: np.ndarray  # frames x joints x XYZ, excluding rest offsets
    rotations: np.ndarray     # frames x joints x XYZW


def _number(token):
    require(bool(_NUMBER.fullmatch(token)), 'BVH_NUMBER', 'Expected an ASCII number.')
    value = float(token)
    require(math.isfinite(value), 'BVH_NUMBER', 'Expected a finite number.')
    return value


def read_bvh(data: bytes, *, source_unit: str, source_basis) -> BvhMotion:
    """Read bounded ASCII bytes. Units are ``m``, ``cm``, or ``inch``.

    The caller must explicitly provide the source-to-canonical basis. Motion
    rows have exactly one row per frame and one value per declared channel.
    """
    require(isinstance(data, bytes) and len(data) <= MAX_BYTES, 'BVH_LIMIT', 'BVH input exceeds its byte limit or is not bytes.')
    require(source_unit in ('m', 'cm', 'inch'), 'BVH_UNIT', 'Unsupported source unit.')
    scale = {'m': 1., 'cm': .01, 'inch': .0254}[source_unit]
    try:
        basis = np.asarray(source_basis, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RigError('BVH_BASIS', 'Expected a proper orthonormal source basis.') from exc
    require(basis.shape == (3, 3) and np.isfinite(basis).all()
            and np.allclose(basis.T @ basis, np.eye(3), atol=1e-8, rtol=0)
            and abs(np.linalg.det(basis) - 1) < 1e-8,
            'BVH_BASIS', 'Expected a proper orthonormal source basis.')
    try:
        text = data.decode('ascii')
    except UnicodeDecodeError as exc:
        raise RigError('BVH_ASCII', 'BVH must be ASCII.') from exc
    require(all(c in '\t\r\n' or ' ' <= c <= '~' for c in text), 'BVH_ASCII', 'Invalid ASCII control character.')
    cursor = 0

    def token():
        nonlocal cursor
        match = _TOKEN.search(text, cursor)
        require(match is not None, 'BVH_HEADER', 'Unexpected end of BVH header.')
        cursor = match.end()
        return match.group()

    def expect(value):
        require(token() == value, 'BVH_HEADER', 'Expected ' + value + '.')

    def offset():
        expect('OFFSET')
        v = basis @ np.array([_number(token()) * scale for _ in range(3)])
        require(np.isfinite(v).all(), 'BVH_NUMBER', 'Converted offset must be finite.')
        return tuple(v.tolist())

    joints = []
    names = set()
    end_site_count = 0

    def joint(parent, depth):
        nonlocal end_site_count
        require(depth <= MAX_DEPTH and len(joints) < MAX_JOINTS, 'BVH_LIMIT', 'Hierarchy exceeds its depth or joint limit.')
        name = token()
        require(name not in names and name not in ('{', '}'), 'BVH_HEADER', 'Joint names must be unique.')
        names.add(name)
        index = len(joints)
        joints.append(None)
        expect('{')
        pos = offset()
        expect('CHANNELS')
        count_token = token()
        require(count_token in tuple(str(n) for n in range(7)), 'BVH_HEADER', 'Invalid channel count.')
        channels = tuple(token() for _ in range(int(count_token)))
        require(len(set(channels)) == len(channels) and all(c in _CHANNELS for c in channels),
                'BVH_HEADER', 'Channels must be known and unique per joint.')
        ends = []
        while True:
            next_token = token()
            if next_token == '}':
                break
            if next_token == 'JOINT':
                joint(index, depth + 1)
            elif next_token == 'End':
                require(depth + 1 <= MAX_DEPTH, 'BVH_LIMIT', 'Hierarchy exceeds its depth limit.')
                require(end_site_count < MAX_END_SITES, 'BVH_LIMIT', 'Hierarchy exceeds its End Site limit.')
                end_site_count += 1
                expect('Site')
                expect('{')
                ends.append(offset())
                expect('}')
            else:
                raise RigError('BVH_HEADER', 'Expected JOINT, End Site, or closing brace.')
        joints[index] = Joint(name, parent, pos, channels, tuple(ends))

    expect('HIERARCHY')
    expect('ROOT')
    joint(None, 1)
    expect('MOTION')
    expect('Frames:')
    frames_token = token()
    require(bool(re.fullmatch(r'[0-9]{1,6}', frames_token, re.ASCII)), 'BVH_HEADER', 'Invalid frame count.')
    frames = int(frames_token)
    require(0 < frames <= MAX_FRAMES, 'BVH_LIMIT', 'Frame count exceeds its limit or is zero.')
    expect('Frame')
    expect('Time:')
    frame_time = _number(token())
    require(frame_time > 0 and math.isfinite(frame_time * (frames - 1)), 'BVH_HEADER', 'Invalid frame time.')
    total_channels = sum(len(j.channels) for j in joints)
    require(total_channels > 0 and frames * total_channels <= MAX_SAMPLES
            and frames * len(joints) * 7 <= MAX_SAMPLES, 'BVH_LIMIT', 'Motion exceeds the aggregate sample limit.')
    # Header must end on its own line; motion rows are deliberately not tokenized
    # across line boundaries, so truncation and surplus values cannot cancel out.
    header_end = _LINE_END.search(text, cursor)
    require(header_end is not None and not _FIELD.search(text, cursor, header_end.start()),
            'BVH_HEADER', 'Frame Time must end the header line.')
    motion_start = header_end.end()

    def rows():
        start = motion_start
        for _ in range(frames):
            require(start < len(text), 'BVH_MOTION', 'Motion row count differs from Frames.')
            end = _LINE_END.search(text, start)
            yield start, end.start() if end else len(text)
            start = end.end() if end else len(text)
        require(not _FIELD.search(text, start), 'BVH_MOTION', 'Motion row count differs from Frames.')

    def fields(start, end):
        count = 0
        for match in _FIELD.finditer(text, start, end):
            count += 1
            require(count <= total_channels, 'BVH_MOTION', 'Motion row channel count differs from hierarchy.')
            yield match.group()
        require(count == total_channels, 'BVH_MOTION', 'Motion row channel count differs from hierarchy.')

    # Validate all rows before motion arrays are allocated.
    for start, end in rows():
        for value in fields(start, end):
            _number(value)
    translations = np.zeros((frames, len(joints), 3))
    rotations = np.zeros((frames, len(joints), 4))
    basis_q = matrix_quaternion(basis)
    inverse_basis = qinverse(basis_q)
    for frame, (start, end) in enumerate(rows()):
        values = iter(map(float, fields(start, end)))
        for index, node in enumerate(joints):
            translation = np.zeros(3)
            rotation = np.array([0., 0., 0., 1.])
            for channel in node.channels:
                value = next(values)
                axis = 'XYZ'.index(channel[0])
                if channel.endswith('position'):
                    translation[axis] = value * scale
                else:
                    direction = [0., 0., 0.]
                    direction[axis] = 1.
                    rotation = qmul(rotation, axis_angle(direction, math.radians(value)))
            translation = basis @ translation
            require(np.isfinite(translation).all(), 'BVH_NUMBER', 'Converted translation must be finite.')
            rotation = quaternion(qmul(qmul(basis_q, rotation), inverse_basis))
            if frame and np.dot(rotations[frame - 1, index], rotation) < 0:
                rotation = -rotation
            translations[frame, index] = translation
            rotations[frame, index] = rotation
    return BvhMotion(tuple(joints), frame_time, np.arange(frames, dtype=float) * frame_time, translations, rotations)
