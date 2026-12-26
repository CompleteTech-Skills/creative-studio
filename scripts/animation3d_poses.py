"""Edit, blend, mirror, compare and store poses of a loaded rig.

The poses are the rig's own ``hatch-3d-pose`` documents. Forward kinematics,
skinning, mirroring, blending and clips stay with the rig modules; this module
adds locks, checks every result on the real geometry and keeps named poses.
A function returns a new pose and never changes the one it was given.
"""
from __future__ import annotations

from copy import deepcopy
from functools import partial
import hashlib
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np

from rig_animation import blend_poses, clip_from_poses, save_pose as write_pose
from rig_constraints import apply_constraints, constraint_order
from rig_contracts import validate_contract
from rig_errors import MAX_JSON_BYTES, RigError, decode_json, open_payload, require as rig_require, safe_path
from rig_math import EPS, qangle, qinverse, qmul, quaternion, unit
from rig_models import RigAsset
from rig_skeleton import evaluate_fk, mirror_pose as mirror_native_pose, neutral_pose
from rig_skinning import evaluate_deformation

require = partial(rig_require, stage='animation3d')
# Limits hold for a finished pose. Aim and copy constraints drive a bone toward
# a target at playback, so a stored pose does not have to satisfy them.
LIMIT_TYPES = ('hinge', 'ball', 'swing-twist', 'locked', 'translation')
LIMIT_TOLERANCE = 1e-6  # radians and meters; imported clips hold 32-bit numbers
QUATERNION_ROUNDOFF = 8*np.finfo(float).eps
MAX_SAMPLES = 256
MAX_LIBRARY_POSES = 4096
MAX_LIBRARY_BYTES = 64 * 1024 * 1024


def _plain(pose):
    """Check the contract and return a copy with plain numbers.

    The contract also accepts NumPy and other number types, which a file cannot hold.
    """
    try:
        return json.loads(json.dumps(validate_contract(pose, 'Pose'), default=float))
    except (ArithmeticError, TypeError) as exc:
        raise RigError('RIG_SCHEMA', 'Pose values must be finite real numbers.', stage='Pose') from exc


def _evaluate(rig, pose):
    """Return a checked copy of the pose with its world matrices and geometry."""
    pose = _plain(pose)
    require(pose['rig_version'] == rig.skeleton['version'], 'RIG_POSE_VERSION',
            'Pose targets a different skeleton version.')
    world = evaluate_fk(rig.skeleton, pose)
    _check_limits(rig, pose)
    return pose, world, evaluate_deformation(rig, pose)


def _check_limits(rig, pose):
    constraints = rig.manifest.get('controllers', {}).get('constraints', [])
    limits = [limit for limit in constraints if limit['type'] in LIMIT_TYPES and limit['bone'] in pose['bones']]
    if not limits:
        return
    held, _ = apply_constraints(rig.skeleton, pose, limits)
    rests = {bone['id']: bone['rest'] for bone in rig.skeleton['bones']}
    for name in dict.fromkeys(limit['bone'] for limit in limits):
        rest = rests[name]
        posed, kept = ({**rest, **values['bones'][name]} for values in (pose, held))
        # The rest pose is always allowed, also where a limit leaves it out.
        require(_same_place(posed, kept) or _same_place(posed, rest), 'ANIMATION_POSE_LIMIT',
                'Pose exceeds a joint limit of the rig.', asset=name,
                observed=[limit['id'] for limit in limits if limit['bone'] == name])


def _same_place(first, second):
    shift = np.max(np.abs(np.subtract(first['translation'], second['translation'])))
    return shift <= LIMIT_TOLERANCE and qangle(first['rotation'], second['rotation']) <= LIMIT_TOLERANCE


def validate_pose(rig: RigAsset, pose: dict) -> dict:
    """Return a checked copy: contract, skeleton version, joints, limits, morphs and skin."""
    return _evaluate(rig, pose)[0]


def _locked(rig, names):
    require(isinstance(names, (list, tuple, set, frozenset)) and all(isinstance(name, str) for name in names),
            'ANIMATION_POSE_LOCK', 'Locked bones must be a list of bone IDs.')
    missing = set(names) - {bone['id'] for bone in rig.skeleton['bones']}
    require(not missing, 'ANIMATION_POSE_LOCK', 'A locked bone is not in this rig.', observed=sorted(missing))
    return set(names)


def _put_back(source, result, locked):
    """Put the local channels of the locked bones back as the source had them."""
    for name in locked:
        if name in source['bones']:
            result['bones'][name] = source['bones'][name]
        else:
            result['bones'].pop(name, None)
    return result


def _keep_locked(rig, source, result, locked):
    return validate_pose(rig, _put_back(source, result, locked))


def duplicate_pose(rig: RigAsset, pose: dict, identifier: str) -> dict:
    return validate_pose(rig, {**validate_pose(rig, pose), 'id': identifier})


def reset_pose(rig: RigAsset, pose: dict, *, identifier='neutral', locked_bones=()) -> dict:
    """Return the rest pose, except for the locked bones of ``pose``."""
    source, locked = validate_pose(rig, pose), _locked(rig, locked_bones)
    return _keep_locked(rig, source, neutral_pose(rig.skeleton, identifier), locked)


def edit_pose(rig: RigAsset, pose: dict, *, bones=None, morphs=None, locked_bones=(),
              symmetric=False, approved=False) -> dict:
    """Set the given local bone channels and morph weights; everything else stays.

    ``symmetric`` also sets the same channels of each bone's mirror partner, as
    the rig declares it. Like any mirroring it needs ``approved=True``.
    """
    result, locked = validate_pose(rig, pose), _locked(rig, locked_bones)
    bones, morphs = ({} if value is None else value for value in (bones, morphs))
    _plain({**result, 'bones': bones, 'morphs': morphs})
    require(type(symmetric) is bool, 'ANIMATION_POSE_EDIT', 'Choose symmetric editing with true or false.')
    require(not set(bones) & locked, 'ANIMATION_POSE_LOCK', 'The edit changes a locked bone.',
            observed=sorted(set(bones) & locked))
    for group, changes in (('bones', bones), ('morphs', morphs)):
        for name, values in changes.items():
            result[group].setdefault(name, {}).update(values)
    if symmetric:
        result = _edit_partners(rig, result, bones, locked, approved)
    return validate_pose(rig, result)


def _edit_partners(rig, pose, bones, locked, approved):
    mirrors = {bone['id']: bone['mirror'] for bone in rig.skeleton['bones']}
    require(set(bones) <= set(mirrors), 'RIG_POSE_REFERENCE', 'Pose targets a missing bone.')
    partners = {name: mirrors[name] for name in bones}
    unpaired = sorted(name for name, partner in partners.items() if partner is None)
    require(not unpaired, 'ANIMATION_POSE_MAPPING', 'Symmetric editing needs a mirror partner for every edited bone.',
            observed=unpaired)
    require(not set(partners.values()) & set(bones), 'ANIMATION_POSE_MAPPING', 'Edit one side of a pair, not both.')
    require(not set(partners.values()) & locked, 'ANIMATION_POSE_LOCK', 'The mirror partner of an edited bone is locked.')
    reflected = _reflect(rig.skeleton, pose, approved)
    for name, partner in partners.items():
        channels = {path: reflected['bones'][partner][path] for path in bones[name]}
        if channels:
            pose['bones'].setdefault(partner, {}).update(channels)
    return pose


def _reflect(skeleton, pose, approved):
    require(approved is True, 'RIG_MIRROR_APPROVAL', 'Mirroring requires explicit symmetry approval.')
    return mirror_native_pose(skeleton, pose, approved=True)


def mirror_pose(rig: RigAsset, pose: dict, *, approved=False, mapping=None, morph_mapping=None,
                locked_bones=()) -> dict:
    """Swap left and right across the X=0 plane.

    ``mapping`` replaces the declared partners of the bones that it names, and
    ``morph_mapping`` ({mesh: {left: right, right: left}}) names the morphs to
    swap. Both must list each pair in both directions. Other morphs stay.
    """
    source, locked = validate_pose(rig, pose), _locked(rig, locked_bones)
    skeleton = rig.skeleton
    if mapping is not None:
        skeleton = deepcopy(skeleton)
        bones = {bone['id']: bone for bone in skeleton['bones']}
        _check_pairs(mapping, bones, alone=True)
        for name, partner in mapping.items():
            bones[name]['mirror'] = partner
        # A partner that the mapping took away is left without one.
        for bone in bones.values():
            if bone['mirror'] is not None and bones[bone['mirror']]['mirror'] != bone['id']:
                bone['mirror'] = None
    result = _reflect(skeleton, source, approved)
    if morph_mapping is not None:
        meshes = rig.geometry.by_id()
        require(isinstance(morph_mapping, dict) and set(morph_mapping) <= set(meshes), 'ANIMATION_POSE_MAPPING',
                'Map morphs by the ID of an existing mesh.')
        for mesh, pairs in morph_mapping.items():
            _check_pairs(pairs, meshes[mesh].morphs)
            for name, partner in pairs.items():
                result['morphs'].setdefault(mesh, {})[partner] = _morph_weight(meshes[mesh], source, name)
    return _keep_locked(rig, source, result, locked)


def _check_pairs(pairs, known, *, alone=False):
    require(isinstance(pairs, dict) and set(pairs) <= set(known), 'ANIMATION_POSE_MAPPING',
            'A mirror mapping must name existing items.')
    for name, partner in pairs.items():
        require(alone and partner is None or isinstance(partner, str) and pairs.get(partner) == name,
                'ANIMATION_POSE_MAPPING', 'A mirror mapping must list each pair in both directions.', asset=name)


def _morph_weight(mesh, pose, name):
    return pose['morphs'].get(mesh.id, {}).get(name, mesh.morph_defaults.get(name, 0.))


def _complete(rig, pose):
    """Spell out every channel, so that blending toward a channel at rest moves it there."""
    result = deepcopy(pose)
    for bone in rig.skeleton['bones']:
        result['bones'][bone['id']] = {**deepcopy(bone['rest']), **result['bones'].get(bone['id'], {})}
    for mesh in rig.geometry.meshes:
        if mesh.morphs:
            result['morphs'][mesh.id] = {name: _morph_weight(mesh, pose, name) for name in mesh.morphs}
    return result


def _number(value, low, high):
    return isinstance(value, Real) and not isinstance(value, bool) and low <= value <= high


def blend_pose(rig: RigAsset, source: dict, target: dict, weight: float, *, locked_bones=()) -> dict:
    """Return the pose between ``source`` (weight 0) and ``target`` (weight 1)."""
    require(_number(weight, 0, 1), 'RIG_BLEND_WEIGHT', 'Blend weight must be within [0,1].')
    source, target, locked = validate_pose(rig, source), validate_pose(rig, target), _locked(rig, locked_bones)
    return _keep_locked(rig, source, blend_poses(rig, source, _complete(rig, target), float(weight)), locked)


def _arc_point(start, tangent, phase):
    return start*math.cos(phase) + tangent*math.sin(phase)


def _projection_peak(start, tangent):
    # The squared length of a projected quaternion is a sinusoid in twice
    # the phase. Its minimum is a quarter turn of phase from this maximum.
    return .5*math.atan2(2*np.dot(start, tangent), np.dot(start, start) - np.dot(tangent, tangent))


def _max_projection(start, tangent, length):
    peak = _projection_peak(start, tangent) % math.pi
    phases = (0., peak, length) if 0 < peak < length else (0., length)
    return max(math.hypot(*_arc_point(start, tangent, phase)) for phase in phases)


def _twist_error(first, last, limit):
    # On a continuous branch of the signed twist, clamping yields a monotone
    # angular correction. A difference of an odd multiple of pi is the peak.
    low, high = sorted((first, last))
    low -= min(limit['maximum'], max(limit['minimum'], low))
    high -= min(limit['maximum'], max(limit['minimum'], high))
    if math.ceil((low-math.pi)/math.tau) <= math.floor((high-math.pi)/math.tau):
        return math.pi
    return max(abs(math.remainder(low, math.tau)), abs(math.remainder(high, math.tau)))


def _max_twist_error(start, tangent, end, length, limit):
    """Bound the native signed twist on each continuous part of its arc."""
    phases = {0., length}
    if start[1] or tangent[1]:
        cut = math.atan2(-start[1], tangent[1]) % math.pi
        if 0 < cut < length:
            phases.add(cut)

    # The native swing-twist decomposition uses identity twist when its
    # projection has length <= EPS. Split the arc at that circle as well.
    error = 0.
    peak = _projection_peak(start, tangent)
    trough = (peak + math.pi/2) % math.pi
    smallest = math.hypot(*_arc_point(start, tangent, trough))
    largest = math.hypot(*_arc_point(start, tangent, peak))
    if smallest <= EPS < largest:
        distance = math.asin(math.sqrt((EPS**2-smallest**2)/(largest**2-smallest**2)))
        for phase in ((trough-distance) % math.pi, (trough+distance) % math.pi):
            if 0 < phase < length:
                phases.add(phase)
                error = _twist_error(0., 0., limit)

    points = sorted(phases)
    projections = [start, *(_arc_point(start, tangent, phase) for phase in points[1:-1]), end]
    for projection in (start, end):
        axial, scalar = projection
        angle = (2*math.atan2(axial, scalar)+math.pi) % math.tau - math.pi if math.hypot(*projection) > EPS else 0.
        error = max(error, _twist_error(angle, angle, limit))
    for left, right, first, last in zip(points, points[1:], projections, projections[1:]):
        axial, scalar = _arc_point(start, tangent, (left+right)/2)
        if math.hypot(axial, scalar) <= EPS:
            error = max(error, _twist_error(0., 0., limit))
        elif scalar == 0.:
            error = max(error, _twist_error(-math.pi, -math.pi, limit))
        else:
            # The projected direction is monotone on this part of the arc.
            # Use the sign inside it to read the one-sided twist at the cut.
            side = math.copysign(1., scalar)
            angles = [2*math.atan2(side*p, abs(w)) for p, w in (first, last)]
            error = max(error, _twist_error(*angles, limit))
    return error


def _rotation_limit_error(start, tangent, end, length, limit):
    kind = limit['type']
    if kind == 'ball':
        swing = 2*math.asin(min(1., _max_projection(start[:3], tangent[:3], length)))
        return max(0., swing-limit.get('swing', math.pi))
    if kind == 'locked':
        axes = sorted(set(limit.get('axes', [0, 1, 2])))
        forbidden = min(1., _max_projection(start[axes], tangent[axes], length))
        # Removing components in rotation-vector space differs from dropping
        # them in quaternion space by at most pi times their squared length.
        return 2*math.asin(forbidden) + math.pi*forbidden**2
    axis = unit(limit.get('axis', [0, 1, 0]))
    projected = [np.array([q[:3] @ axis, q[3]]) for q in (start, tangent, end)]
    cross_start, cross_tangent = (q[:3] - axis*p[0] for q, p in zip((start, tangent), projected))
    swing = 2*math.asin(min(1., _max_projection(cross_start, cross_tangent, length)))
    swing_error = max(0., swing - (0. if kind == 'hinge' else limit.get('swing', math.pi)))
    twist_error = _max_twist_error(*projected, length, limit)
    # The swing and twist corrections act around perpendicular axes.
    return math.hypot(swing_error, twist_error)


def _check_transition_limits(rig, source, target, locked):
    constraints = rig.manifest.get('controllers', {}).get('constraints', [])
    limits = [limit for limit in constraints if limit['type'] in LIMIT_TYPES and limit['bone'] not in locked]
    if not limits:
        return
    rests = {bone['id']: bone['rest'] for bone in rig.skeleton['bones']}
    for limit in constraint_order(rig.skeleton, limits):
        name, kind = limit['bone'], limit['type']
        rest = rests[name]
        first = {**rest, **source['bones'].get(name, {})}
        last = target['bones'][name]
        start, end = (quaternion(values['rotation']) for values in (first, last))
        if np.dot(start, end) < 0.:
            end = -end
        difference = end - start
        tangent = difference - start*np.dot(start, difference)
        sine = math.hypot(*tangent)
        if sine <= QUATERNION_ROUNDOFF and np.array_equal(first['translation'], last['translation']):
            # A joint held still keeps the same rest exemption as a stored pose.
            continue

        if kind == 'translation':
            # Each translation component is linear, so the endpoints bound it.
            axes = limit.get('axes', [0, 1, 2])
            offsets = (np.array([first['translation'], last['translation']]) - rest['translation'])[:, axes]
            error = np.max(np.abs(offsets - np.clip(offsets, limit['minimum'], limit['maximum'])))
        else:
            # SLERP and the small-angle normalized lerp traverse the same
            # unit-quaternion arc. Its phase need not equal the blend weight.
            length = math.atan2(sine, np.dot(start, end))
            inverse = qinverse(rest['rotation'])
            tangent = tangent/sine if sine else tangent
            error = _rotation_limit_error(qmul(inverse, start), qmul(inverse, tangent),
                                          qmul(inverse, end), length, limit)
        require(error <= LIMIT_TOLERANCE, 'ANIMATION_POSE_LIMIT',
                'Pose exceeds a joint limit of the rig.', asset=name, observed=[limit['id']])


def transition_samples(rig: RigAsset, source: dict, target: dict, *, samples=2, locked_bones=()) -> list[dict]:
    """Return evenly spaced poses from ``source`` to ``target``, both included.

    The way between them is checked too, however few samples are asked for,
    because a clip moves through it.
    """
    require(type(samples) is int and 2 <= samples <= MAX_SAMPLES, 'ANIMATION_POSE_TIME',
            f'Use 2 to {MAX_SAMPLES} transition samples.')
    channels = 3*len(rig.skeleton['bones']) + sum(len(mesh.morphs) for mesh in rig.geometry.meshes)
    require(samples*channels <= rig.manifest['limits']['keyframes'], 'ANIMATION_LIMIT',
            'The transition exceeds the key budget of the rig.')
    source, target, locked = validate_pose(rig, source), validate_pose(rig, target), _locked(rig, locked_bones)
    target = _complete(rig, target)
    _check_transition_limits(rig, source, target, locked)
    return [_keep_locked(rig, source, blend_poses(rig, source, target, index/(samples-1)), locked)
            for index in range(samples)]


def pose_transition(rig: RigAsset, source: dict, target: dict, *, identifier='pose-transition',
                    duration_seconds=1., samples=2, fps=24, locked_bones=()) -> dict:
    """Return a rig animation clip, in seconds, that moves from ``source`` to ``target``."""
    limits = rig.manifest['limits']
    require(_number(duration_seconds, 0, limits['duration']) and duration_seconds > 0, 'ANIMATION_POSE_TIME',
            'Transition duration must be above zero and within the limit of the rig.')
    require(type(fps) is int and 1 <= fps <= limits['fps'], 'ANIMATION_POSE_TIME',
            'Transition frame rate must be a whole number within the limit of the rig.')
    poses = transition_samples(rig, source, target, samples=samples, locked_bones=locked_bones)
    times = [float(duration_seconds)*index/(samples-1) for index in range(samples)]
    clip = clip_from_poses(rig, identifier, times, poses, fps=fps)
    if samples == 2:
        # At a half turn between the keys, normalizing or making their signs
        # continuous can select the other semicircle. Check the authored keys.
        tied = [track for track in clip['tracks'] if track['path'] == 'rotation'
                and abs(np.dot(*track['values'])) <= QUATERNION_ROUNDOFF]
        if tied:
            first, last = poses
            for track in tied:
                name = track['target']
                first['bones'][name]['rotation'], last['bones'][name]['rotation'] = track['values']
            _check_transition_limits(rig, first, last, set(locked_bones))
    return clip


def compare_poses(rig: RigAsset, source: dict, target: dict) -> dict:
    """Measure how far the bones and the skinned vertices of two poses are apart."""
    _, world_a, geometry_a = _evaluate(rig, source)
    _, world_b, geometry_b = _evaluate(rig, target)
    return dict(world_matrix_max_difference={name: float(np.max(np.abs(world_a[name]-world_b[name]))) for name in world_a},
                vertex_max_displacement_m={mesh: float(np.linalg.norm(
                    geometry_a[mesh]['positions']-geometry_b[mesh]['positions'], axis=1).max(initial=0.)) for mesh in geometry_a})


def _pose_file(path):
    """Follow links in the folder but refuse one at the file itself."""
    try:
        path = Path(path).absolute()
        return safe_path(path.parent, path.name)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        if isinstance(exc, RigError):
            raise
        raise RigError('ANIMATION_POSE_PATH', 'This is not a usable pose file path.', stage='animation3d') from exc


def _read(path):
    try:
        with open_payload(path.parent, path.name) as (stream, _):
            payload = stream.read(MAX_JSON_BYTES+1)
    except RigError as exc:
        if exc.report['code'] != 'RIG_PAYLOAD_IO':
            raise
        # The original message can hold the full local path.
        raise RigError('RIG_PAYLOAD_IO', 'Cannot read the pose file.', stage='animation3d', asset=path.name) from exc
    return decode_json(payload)


def load_pose(rig: RigAsset, path) -> dict:
    return validate_pose(rig, _read(_pose_file(path)))


def save_pose(rig: RigAsset, path, pose: dict, *, replace=False) -> None:
    """Write a checked pose. ``replace`` may overwrite another pose, and nothing else."""
    pose, path = validate_pose(rig, pose), _pose_file(path)
    try:
        if path.exists():
            require(replace is True, 'ANIMATION_POSE_EXISTS', 'The file exists already; choose another name or replace it.',
                    asset=path.name)
            _require_pose_file(path)
        write_pose(path, pose)
    except OSError as exc:
        raise RigError('ANIMATION_POSE_PATH', 'Cannot write the pose file.', stage='animation3d', asset=path.name) from exc


def _require_pose_file(path):
    try:
        found = _read(path)
    except RigError:
        found = None
    require(isinstance(found, dict) and found.get('kind') == 'hatch-3d-pose', 'ANIMATION_POSE_EXISTS',
            'The file is not a pose, so it is not replaced.', asset=path.name)


class PoseLibrary:
    """Named poses of one rig that never change once they are added.

    ``add`` returns the SHA-256 of the pose. Asking for a pose with that value
    guarantees its exact content. The size limits count the stored JSON.
    """

    def __init__(self, rig: RigAsset, *, max_poses=MAX_LIBRARY_POSES, max_bytes=MAX_LIBRARY_BYTES):
        for value, highest in ((max_poses, MAX_LIBRARY_POSES), (max_bytes, MAX_LIBRARY_BYTES)):
            require(type(value) is int and 1 <= value <= highest, 'ANIMATION_LIMIT',
                    f'A pose library limit must be a whole number from 1 to {highest}.')
        # Later changes to the caller's skeleton or limits must not reach the
        # stored poses. The arrays are shared, because copying them can double memory.
        self._rig = RigAsset(deepcopy(rig.manifest), rig.geometry, dict(rig.weights))
        self._max_poses, self._max_bytes = max_poses, max_bytes
        self._poses, self._bytes = {}, 0

    def add(self, pose: dict) -> str:
        """Store a pose under its ID and return its hash."""
        pose = validate_pose(self._rig, pose)
        payload = json.dumps(pose, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
        digest, known = hashlib.sha256(payload).hexdigest(), self._poses.get(pose['id'])
        if known is not None:
            require(known[0] == digest, 'ANIMATION_IDENTITY', 'Another pose already has this name.', asset=pose['id'])
            return digest
        require(len(self._poses) < self._max_poses and self._bytes+len(payload) <= self._max_bytes,
                'ANIMATION_LIMIT', 'The pose library is full.')
        self._poses[pose['id']] = digest, payload
        self._bytes += len(payload)
        return digest

    def entries(self) -> dict[str, str]:
        """Return the stored pose IDs with their hashes, in the order they were added."""
        return {name: digest for name, (digest, _) in self._poses.items()}

    def get(self, identifier: str, digest: str) -> dict:
        found = self._poses.get(identifier) if isinstance(identifier, str) else None
        require(found is not None, 'ANIMATION_REFERENCE', 'The library has no pose with this name.')
        require(isinstance(digest, str) and found[0] == digest, 'ANIMATION_HASH', 'The stored pose has a different hash.', asset=identifier)
        return json.loads(found[1])

    def duplicate(self, identifier: str, digest: str, new_identifier: str) -> str:
        return self.add({**self.get(identifier, digest), 'id': new_identifier})

    def load(self, path) -> str:
        return self.add(load_pose(self._rig, path))

    def save(self, identifier: str, digest: str, path, *, replace=False) -> None:
        save_pose(self._rig, path, self.get(identifier, digest), replace=replace)

    def compare(self, first: str, first_digest: str, second: str, second_digest: str) -> dict:
        return compare_poses(self._rig, self.get(first, first_digest), self.get(second, second_digest))
