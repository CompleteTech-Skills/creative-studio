"""Strict, bounded Biovision Hierarchy (.bvh) motion import and export.

BVH states neither its length unit nor its axes, so callers declare both. A BVH
joint has no rest rotation: every rest frame is parallel to the world axes.
Rotation channels compose in their listed order on column vectors, so
``Zrotation Xrotation Yrotation`` means ``Rz @ Rx @ Ry``.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
from pathlib import Path
import re
import numpy as np
from rig_animation import bake_clip, evaluate_track, validate_animation
from rig_contracts import DEFAULT_LIMITS
from rig_errors import (MAX_JSON_BYTES, RigError, VERSION, atomic_bytes, finite_json,
                        read_json, require, slug, timestamp)
from rig_math import qmul
from rig_models import Geometry, RigAsset, load_rig
from rig_skeleton import hierarchy_order, validate_skeleton

MAX_BYTES = 16 * 1024 * 1024
MAX_LINE = 65536
MAX_DEPTH = 32
MAX_JOINTS = DEFAULT_LIMITS['bones']
MAX_VALUES = 250_000  # Frames times channels: every number in the MOTION block.
MAX_NUMBER = 1e9
UNITS = {'cm': .01, 'm': 1., 'inch': .0254}
AXES = {sign + name: np.eye(3)[i] * (1 if sign == '+' else -1)
        for i, name in enumerate('XYZ') for sign in '+-'}
ORDERS = ('XYZ', 'XZY', 'YXZ', 'YZX', 'ZXY', 'ZYX')
KIND = 'hatch-3d-bvh-motion'
_CHANNELS = {axis + kind: (kind, i) for kind in ('position', 'rotation') for i, axis in enumerate('XYZ')}
_NAME = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}')
_NUMBER = re.compile(r'[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')
_FRAMES = re.compile(r'Frames:[ \t]*([0-9]{1,9})')
_FRAME_TIME = re.compile(r'Frame Time:[ \t]*(\S+)')


@dataclass
class Joint:
    name: str
    parent: int | None
    offset: np.ndarray
    channels: list[str]
    first_channel: int
    end: np.ndarray | None = None


@dataclass
class Bvh:
    """One parsed file, still in its own units, axes and degrees."""
    joints: list[Joint] = field(default_factory=list)
    frame_time: float = 0.
    values: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))


@contextmanager
def _local_io(name: str):
    """Report a file problem by its cause and file name, never by its local path."""
    try:
        yield
    except OSError as exc:
        raise RigError('RIG_BVH_IO', 'Cannot read or write the file: ' + (exc.strerror or type(exc).__name__),
                       asset=name) from None


class _Reader:
    """Bounded line and token access that remembers where it is."""

    def __init__(self, text: str):
        self.stream = io.StringIO(text, newline=None)
        self.line = 0
        self.pending: list[str] = []

    def fail(self, message: str, code: str = 'RIG_BVH_SYNTAX'):
        raise RigError(code, f'BVH line {self.line}: {message}')

    def next_line(self) -> str | None:
        """Return the next nonblank line, or None at the end of the file."""
        while True:
            raw = self.stream.readline(MAX_LINE + 1)
            if not raw:
                return None
            self.line += 1
            if len(raw) > MAX_LINE:
                self.fail(f'a line exceeds {MAX_LINE} characters.', 'RIG_LIMIT_BVH')
            if raw.strip():
                return raw.strip()

    def token(self) -> str:
        if not self.pending:
            raw = self.next_line()
            if raw is None:
                self.fail('the file ends inside its HIERARCHY block.')
            self.pending = raw.split()[::-1]
        return self.pending.pop()

    def expect(self, *words: str) -> None:
        for word in words:
            if self.token() != word:
                self.fail(f'expected {word}.')

    def numbers(self, tokens: list[str]) -> list[float]:
        if not all(map(_NUMBER.fullmatch, tokens)):
            self.fail('expected plain decimal numbers.')
        values = list(map(float, tokens))
        if any(abs(value) > MAX_NUMBER for value in values):
            self.fail('a number is outside [-1e9, 1e9].')
        return values

    def vector(self) -> np.ndarray:
        self.expect('OFFSET')
        return np.array(self.numbers([self.token() for _ in range(3)]))


def _read_joint(reader: _Reader, joints: list[Joint], names: set[str], stack: list[int]) -> None:
    if len(stack) >= MAX_DEPTH:
        reader.fail(f'the hierarchy is deeper than {MAX_DEPTH} joints.', 'RIG_LIMIT_BVH')
    if len(joints) >= MAX_JOINTS:
        reader.fail(f'the hierarchy has more than {MAX_JOINTS} joints.', 'RIG_LIMIT_BVH')
    name = reader.token()
    if not _NAME.fullmatch(name):
        reader.fail('a joint name needs 1 to 128 letters, digits, dots, underscores, colons or '
                    'hyphens, and starts with a letter or digit.')
    if name in names:
        reader.fail('a joint name is used twice.')
    reader.expect('{')
    offset = reader.vector()
    reader.expect('CHANNELS')
    count = reader.token()
    if count not in tuple('0123456'):
        reader.fail('CHANNELS needs a count from 0 to 6.')
    channels = [reader.token() for _ in range(int(count))]
    if not set(channels) <= set(_CHANNELS) or len(set(channels)) != len(channels):
        reader.fail('channels must be different X, Y or Z position or rotation channels.')
    first = joints[-1].first_channel + len(joints[-1].channels) if joints else 0
    joints.append(Joint(name, stack[-1] if stack else None, offset, channels, first))
    names.add(name)
    stack.append(len(joints) - 1)


def parse_bvh(data: bytes) -> Bvh:
    """Parse BVH bytes. Every ceiling is checked before the arrays it bounds exist."""
    require(len(data) <= MAX_BYTES, 'RIG_LIMIT_BVH', f'BVH input exceeds {MAX_BYTES} bytes.')
    try:
        reader = _Reader(data.decode('ascii'))
    except UnicodeDecodeError:
        raise RigError('RIG_BVH_SYNTAX', 'BVH input must be plain ASCII text.') from None
    joints: list[Joint] = []
    names: set[str] = set()
    stack: list[int] = []
    reader.expect('HIERARCHY', 'ROOT')
    _read_joint(reader, joints, names, stack)
    while stack:
        word = reader.token()
        if word == 'JOINT':
            _read_joint(reader, joints, names, stack)
        elif word == 'End':
            reader.expect('Site', '{')
            if joints[stack[-1]].end is not None:
                reader.fail('a joint has two End Sites.')
            joints[stack[-1]].end = reader.vector()
            reader.expect('}')
        elif word == '}':
            stack.pop()
        else:
            reader.fail('expected JOINT, End Site or }.')
    word = reader.token()
    if word == 'ROOT':
        reader.fail('a skeleton can have only one ROOT.')
    if word != 'MOTION' or reader.pending:
        reader.fail('expected MOTION on a line of its own.')

    match = _FRAMES.fullmatch(reader.next_line() or '')
    if not match or int(match[1]) < 1:
        reader.fail('expected "Frames:" and a positive whole number.')
    frames = int(match[1])
    match = _FRAME_TIME.fullmatch(reader.next_line() or '')
    if not match:
        reader.fail('expected "Frame Time:" and a number of seconds.')
    frame_time = reader.numbers([match[1]])[0]
    if frame_time <= 0:
        reader.fail('Frame Time must be positive.')
    channels = joints[-1].first_channel + len(joints[-1].channels)
    if not channels:
        reader.fail('no joint has an animated channel.')
    if frames * channels > MAX_VALUES:
        reader.fail(f'frames times channels exceeds {MAX_VALUES} values.', 'RIG_LIMIT_BVH')
    values = np.empty((frames, channels))
    for i in range(frames):
        row = reader.next_line()
        if row is None:
            reader.fail(f'the file ends after {i} of {frames} frames.', 'RIG_BVH_MOTION')
        numbers = reader.numbers(row.split())
        if len(numbers) != channels:
            reader.fail(f'a frame has {len(numbers)} values instead of {channels}.', 'RIG_BVH_MOTION')
        values[i] = numbers
    if reader.next_line() is not None:
        reader.fail(f'there is more data after the declared {frames} frames.', 'RIG_BVH_MOTION')
    return Bvh(joints, frame_time, values)


def _conversion(units: str, up: str, forward: str) -> tuple[np.ndarray, float]:
    """Return the file-to-canonical rotation matrix and the meters in one file unit."""
    require(units in UNITS, 'RIG_BVH_UNITS', 'Declare the BVH length unit: cm, m or inch.')
    require(up in AXES and forward in AXES and not np.dot(AXES[up], AXES[forward]), 'RIG_BVH_AXES',
            'Up and forward must be two different axes among +X, -X, +Y, -Y, +Z and -Z.')
    return np.array([np.cross(AXES[up], AXES[forward]), AXES[up], AXES[forward]]), UNITS[units]


def _continuous(q: np.ndarray) -> np.ndarray:
    """Normalize a quaternion track and keep neighbouring keys in one hemisphere."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    signs = np.where(np.einsum('ij,ij->i', q[1:], q[:-1]) < 0, -1., 1.)
    return q * np.cumprod(np.r_[1. if q[0, 3] >= 0 else -1., signs])[:, None]


def _joint_motion(joint: Joint, values: np.ndarray, *, add_offset: bool):
    """Return a joint's local positions and XYZW rotations, or None for each it does not animate."""
    position, rotation = None, None
    for column, channel in enumerate(joint.channels, joint.first_channel):
        kind, axis = _CHANNELS[channel]
        if kind == 'position':
            if position is None:
                position = np.tile(joint.offset, (len(values), 1))
            position[:, axis] = values[:, column] + (joint.offset[axis] if add_offset else 0)
        else:
            half = np.deg2rad(np.fmod(values[:, column], 360.)) / 2
            turn = np.zeros((4, len(values)))
            turn[axis], turn[3] = np.sin(half), np.cos(half)
            rotation = turn if rotation is None else qmul(rotation, turn)
    return position, None if rotation is None else rotation.T


def _skeleton(joints: list[Joint], matrix: np.ndarray, scale: float, identifier: str) -> dict:
    offsets = [matrix @ joint.offset * scale for joint in joints]
    heads: list[np.ndarray] = []
    for joint, offset in zip(joints, offsets):
        heads.append(offset if joint.parent is None else heads[joint.parent] + offset)
    bones = []
    for i, joint in enumerate(joints):
        ends = [offsets[j] for j, child in enumerate(joints) if child.parent == i]
        if joint.end is not None:
            ends.append(matrix @ joint.end * scale)
        direction = next((end for end in ends if np.linalg.norm(end) > 1e-6), None)
        evidence = dict(source='import-metadata', reference='BVH HIERARCHY offsets', confidence=1.)
        if direction is None:
            direction = np.array([0., .05, 0.])
            evidence.update(reference='BVH joint without a measurable end; 0.05 m assumed', confidence=0.)
        tail = heads[i] + direction
        bones.append(dict(schema_version=1, id=joint.name, role=joint.name,
                          parent=None if joint.parent is None else joints[joint.parent].name,
                          rest=dict(translation=offsets[i].tolist(), rotation=[0., 0., 0., 1.], scale=[1., 1., 1.]),
                          head=heads[i].tolist(), tail=tail.tolist(),
                          length=float(np.linalg.norm(tail - heads[i])), roll=0., deform=True, mirror=None,
                          evidence=evidence))
    return dict(schema_version=1, id=identifier, version='1.0.0', root=joints[0].name, bones=bones)


def motion_rig(document: dict) -> RigAsset:
    """Check a motion document and present its skeleton and clip as a rig without meshes."""
    require(isinstance(document, dict) and set(document) == {'schema_version', 'kind', 'source', 'skeleton', 'clip'}
            and type(document['schema_version']) is int and document['schema_version'] == 1
            and document['kind'] == KIND, 'RIG_BVH_DOCUMENT', 'Expected a motion document written by import-bvh.')
    validate_skeleton(document['skeleton'])
    rig = RigAsset(dict(id='imported', skeleton=document['skeleton'], controllers=dict(ik=[], constraints=[])), Geometry([]))
    validate_animation(rig, document['clip'])
    rig.clips[document['clip']['id']] = document['clip']
    return rig


def import_bvh(path: str | Path, *, units: str, up: str = '+Y', forward: str = '+Z',
               root_offset: str | None = None, identifier: str | None = None) -> dict:
    """Convert a BVH file into a canonical skeleton and AnimationClip document.

    Key times stay exact. Above 60 frames per second only the clip's nominal
    ``fps`` is capped, because the clip contract stops there. Programs disagree
    on whether a ROOT's position channels replace its OFFSET or add to it, so a
    file where that matters needs ``root_offset='replace'`` or ``'add'``. The
    position channels of other joints always replace their OFFSET.
    """
    path = Path(path)
    matrix, scale = _conversion(units, up, forward)
    require(root_offset in (None, 'replace', 'add'), 'RIG_BVH_ROOT_OFFSET', 'Root offset must be replace or add.')
    with _local_io(path.name):
        require(path.is_file() and not path.is_symlink(), 'RIG_BVH_SOURCE', 'Choose a regular BVH file.', asset=path.name)
        with path.open('rb') as stream:
            data = stream.read(MAX_BYTES + 1)
    bvh = parse_bvh(data)
    root = bvh.joints[0]
    ambiguous = root.offset.any() and any(_CHANNELS[name][0] == 'position' for name in root.channels)
    require(root_offset is not None or not ambiguous, 'RIG_BVH_ROOT_OFFSET',
            'The ROOT has an OFFSET and position channels. Declare whether the channels replace the '
            'OFFSET (Blender writes this) or add to it (the original format description).')
    frames = len(bvh.values)
    times = (np.arange(frames) * bvh.frame_time).tolist()
    duration = times[-1] or bvh.frame_time
    require(duration <= DEFAULT_LIMITS['duration'], 'RIG_LIMIT_ANIMATION',
            f"BVH motion lasts longer than {DEFAULT_LIMITS['duration']} seconds.")
    identifier = identifier or slug(path.stem)
    tracks = []
    for joint in bvh.joints:
        position, rotation = _joint_motion(joint, bvh.values, add_offset=joint is root and root_offset == 'add')
        if position is not None:
            tracks.append(dict(schema_version=1, target=joint.name, path='translation', interpolation='LINEAR',
                               times=times, values=(position @ matrix.T * scale).tolist()))
        if rotation is not None:
            turned = np.c_[rotation[:, :3] @ matrix.T, rotation[:, 3]]
            tracks.append(dict(schema_version=1, target=joint.name, path='rotation', interpolation='LINEAR',
                               times=times, values=_continuous(turned).tolist()))
    digest = hashlib.sha256(data).hexdigest()
    max_fps = DEFAULT_LIMITS['fps']
    clip = dict(schema_version=1, kind='hatch-3d-animation', id=identifier, version='1.0.0', rig_id='imported',
                skeleton_version='1.0.0', duration=duration,
                fps=max_fps if bvh.frame_time * max_fps <= 1 else max(1, round(1 / bvh.frame_time)),
                loop=False, tracks=tracks, events=[], contacts=[], root_motion='embedded', interruptible=True,
                reduced_motion_pose='neutral',
                provenance=dict(schema_version=1, tool_version=VERSION, operation='Imported BVH motion capture',
                                created_at=timestamp(), input_hashes={'source.bvh': digest}, ancestry=[]))
    document = dict(schema_version=1, kind=KIND,
                    source=dict(format='bvh', sha256=digest, units=units, up=up, forward=forward,
                                root_offset=root_offset, frames=frames, frame_time=bvh.frame_time,
                                joints=len(bvh.joints), channels=bvh.values.shape[1]),
                    skeleton=_skeleton(bvh.joints, matrix, scale, identifier), clip=clip)
    motion_rig(document)
    return document


def _write(destination: str | Path, payload: bytes, source: str | Path | None) -> str:
    destination = Path(destination)
    with _local_io(destination.name):
        require(source is None or not destination.exists() or not destination.samefile(source),
                'RIG_BVH_DESTINATION', 'The destination is the source file. Choose another name.', asset=destination.name)
        atomic_bytes(destination, payload)
    return hashlib.sha256(payload).hexdigest()


def save_motion(document: dict, destination: str | Path, *, source: str | Path | None = None) -> dict:
    """Write a motion document as compact JSON that load_motion can read back."""
    finite_json(document)
    payload = (json.dumps(document, separators=(',', ':'), allow_nan=False) + '\n').encode()
    require(len(payload) <= MAX_JSON_BYTES, 'RIG_LIMIT_JSON', 'The motion document exceeds 32 MiB.')
    digest = _write(destination, payload, source)
    return dict(path=Path(destination).name, sha256=digest, clip=document['clip']['id'],
                duration=document['clip']['duration'], source=document['source'])


def load_motion(path: str | Path) -> RigAsset:
    with _local_io(Path(path).name):
        document = read_json(path)
    return motion_rig(document)


def export_command(args) -> dict:
    """Run ``rig.py export-bvh`` on a saved motion document or on a rig's own clip."""
    require(args.destination, 'RIG_ARGUMENT', '--destination is required.')
    require(bool(args.file) != bool(args.run_dir), 'RIG_ARGUMENT', 'Choose either --file or --run-dir.')
    if args.file:
        rig = load_motion(args.file)
        clip = args.clip or next(iter(rig.clips))
    else:
        require(args.clip, 'RIG_ARGUMENT', '--clip is required with --run-dir.')
        with _local_io(Path(args.run_dir).name):
            rig, clip = load_rig(args.run_dir), args.clip
    return export_bvh(rig, clip, args.destination, units=args.units, up=args.up, forward=args.forward,
                      order=args.order, source=args.file)


def _frame_grid(clip: dict) -> tuple[np.ndarray, float]:
    """Keep evenly spaced keys that all tracks share; otherwise sample at the clip's fps."""
    duration = clip['duration']
    keys = clip['tracks'][0]['times']
    if all(track['times'] == keys for track in clip['tracks']):
        if keys == [0]:
            return np.zeros(1), duration
        step = duration / max(1, len(keys) - 1)
        if len(keys) > 1 and np.allclose(keys, np.arange(len(keys)) * step, rtol=0, atol=min(1e-6, step * 1e-3)):
            return np.array(keys), step
    count = max(2, math.ceil(duration * clip['fps'] - 1e-9) + 1)
    return np.linspace(0, duration, count), duration / (count - 1)


def _sample(track: dict, times: np.ndarray) -> np.ndarray:
    values = np.asarray(track['values'], dtype=float)
    if len(track['times']) == len(times) and np.array_equal(track['times'], times):
        return values
    track = {**track, 'values': values}
    return np.array([evaluate_track(track, float(time)) for time in times])


def _euler(q: np.ndarray, order: str) -> np.ndarray:
    """Return degrees for R = R[order[0]] @ R[order[1]] @ R[order[2]], one row per quaternion."""
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    r = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    i, j, k = ('XYZ'.index(axis) for axis in order)
    sign = 1 if (j - i) % 3 == 1 else -1
    second = np.arctan2(sign * r[i, k], np.hypot(r[i, i], r[i, j]))
    first = np.arctan2(-sign * r[j, k], r[k, k])
    # Take the third angle from what the first leaves over. It then absorbs any
    # first angle, so the pair stays exact when the second reaches 90 degrees.
    c, s = np.cos(first), sign * np.sin(first)
    third = np.arctan2(sign * (c * r[j, i] + s * r[k, i]), c * r[j, j] + s * r[k, j])
    return np.rad2deg(np.unwrap(np.stack([first, second, third], axis=1), axis=0))


def _plain(values) -> list[str]:
    values = np.round(np.asarray(values, dtype=float), 6) + 0.  # Turns -0 into 0.
    require(np.all(np.abs(values) <= MAX_NUMBER), 'RIG_BVH_NUMBER', 'A converted value is outside [-1e9, 1e9].')
    return ['%.6f' % value for value in values]


def export_bvh(rig: RigAsset, clip: dict | str, destination: str | Path, *, units: str, up: str = '+Y',
               forward: str = '+Z', order: str = 'ZXY', source: str | Path | None = None) -> dict:
    """Write one clip as BVH and return a receipt that names what BVH cannot hold.

    Contacts and live constraints are baked first. Joint rest rotations move
    into the channels, because BVH rest frames are parallel to the world axes.
    A ROOT that moves gets a zero OFFSET, so that no reader can count it twice.
    """
    matrix, scale = _conversion(units, up, forward)
    require(order in ORDERS, 'RIG_BVH_ORDER', 'Rotation order must use X, Y and Z once each.')
    if isinstance(clip, str):
        require(clip in rig.clips, 'RIG_CLIP', 'Clip is missing.')
        clip = rig.clips[clip]
    skeleton = rig.skeleton
    validate_skeleton(skeleton)
    clip = bake_clip(rig, clip)  # Validates the clip first.
    omitted = [name for name, present in (
        ('events', clip['events']), ('morph weights', any(t['path'] == 'weights' for t in clip['tracks']))) if present]
    bones = {bone['id']: bone for bone in skeleton['bones']}
    children: dict[str, list[str]] = {name: [] for name in bones}
    rest: dict = {None: np.array([0., 0., 0., 1.])}
    for name in hierarchy_order(skeleton):
        bone = bones[name]
        require(np.allclose(bone['rest']['scale'], 1, atol=1e-6), 'RIG_BVH_SCALE',
                'BVH cannot hold a scaled bone.', asset=name)
        rest[name] = qmul(rest[bone['parent']], bone['rest']['rotation'])
        if bone['parent'] is not None:
            children[bone['parent']].append(name)
    tracks = {(track['target'], track['path']): track for track in clip['tracks'] if track['path'] != 'weights'}
    for (name, path), track in tracks.items():
        require(path != 'scale' or np.allclose(track['values'], 1, atol=1e-6), 'RIG_BVH_SCALE',
                'BVH cannot hold an animated scale.', asset=name)
    times, frame_time = _frame_grid(clip)
    require(frame_time >= 1e-6, 'RIG_BVH_FRAME_TIME', 'BVH output needs at least a microsecond per frame.')

    def local(vectors, name):
        """Express parent-space vectors of a canonical bone in the file's axes and units."""
        x, y, z, w = rest[bones[name]['parent']]
        axis, vectors = np.array([x, y, z]), np.asarray(vectors, dtype=float)
        turn = 2 * np.cross(axis, vectors)
        return (vectors + w * turn + np.cross(axis, turn)) @ matrix / scale

    lines, names, moving = ['HIERARCHY'], [], set()

    def describe(name, depth):
        require(depth < MAX_DEPTH, 'RIG_LIMIT_BVH', f'The skeleton is deeper than {MAX_DEPTH} joints.')
        bone, tab = bones[name], '\t' * depth
        track = tracks.get((name, 'translation'))
        if track and (not depth or not np.allclose(track['values'], bone['rest']['translation'], rtol=0, atol=1e-9)):
            moving.add(name)
        channels = [axis + 'position' for axis in 'XYZ' if name in moving] + [axis + 'rotation' for axis in order]
        names.append(name)
        offset = local(bone['rest']['translation'], name) if depth or name not in moving else np.zeros(3)
        lines.extend([f"{tab}{'JOINT' if depth else 'ROOT'} {name}", tab + '{',
                      f"{tab}\tOFFSET {' '.join(_plain(offset))}", f"{tab}\tCHANNELS {len(channels)} {' '.join(channels)}"])
        for child in children[name]:
            describe(child, depth + 1)
        if not children[name]:
            end = (np.asarray(bone['tail']) - bone['head']) @ matrix / scale
            lines.extend([tab + '\tEnd Site', tab + '\t{', f"{tab}\t\tOFFSET {' '.join(_plain(end))}", tab + '\t}'])
        lines.append(tab + '}')

    describe(skeleton['root'], 0)
    channels = 3 * (len(names) + len(moving))
    require(len(times) * channels <= MAX_VALUES, 'RIG_LIMIT_BVH', f'Frames times channels exceeds {MAX_VALUES} values.')
    columns = []
    for name in names:
        bone = bones[name]
        if name in moving:
            columns.append(local(_sample(tracks[name, 'translation'], times), name))
        track = tracks.get((name, 'rotation'))
        turn = _sample(track, times) if track else np.tile(bone['rest']['rotation'], (len(times), 1))
        # Rest frames cancel: parent rest * local pose * inverse(own rest).
        q = qmul(qmul(rest[bone['parent']], turn.T), rest[name] * [-1, -1, -1, 1]).T
        columns.append(_euler(np.c_[q[:, :3] @ matrix, q[:, 3]], order))
    lines.extend(['MOTION', f'Frames: {len(times)}', f'Frame Time: {frame_time:.10f}'])
    lines.extend(' '.join(_plain(row)) for row in np.concatenate(columns, axis=1))
    payload = ('\n'.join(lines) + '\n').encode('ascii')
    require(len(payload) <= MAX_BYTES, 'RIG_LIMIT_BVH', f'BVH output exceeds {MAX_BYTES} bytes.')
    digest = _write(destination, payload, source)
    return dict(schema_version=1, format='bvh', path=Path(destination).name, sha256=digest, clip=clip['id'],
                units=units, up=up, forward=forward, order=order, joints=len(names), channels=channels,
                frames=len(times), frame_time=frame_time, omitted=omitted)
