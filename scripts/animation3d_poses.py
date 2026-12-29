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

from rig_animation import blend_poses, clip_from_poses, evaluate_animation, save_pose as write_pose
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
LIMIT_TYPES = ('hinge', 'ball', 'swing-twist', 'locked', 'translation', 'scale')
LIMIT_TOLERANCE = 1e-6  # radians, meters and scale; imported clips hold 32-bit numbers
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
    except RigError:
        raise
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise RigError('RIG_SCHEMA', 'Pose values must be finite real numbers.', stage='Pose') from exc


def _evaluate(rig, pose):
    """Return a checked copy of the pose with its world matrices and geometry."""
    pose = _plain(pose)
    require(pose['rig_version'] == rig.skeleton['version'], 'RIG_POSE_VERSION',
            'Pose targets a different skeleton version.')
    world = evaluate_fk(rig.skeleton, pose)
    _check_limits(rig, pose)
    return pose, world, evaluate_deformation(rig, pose)


def _check_limits(rig, pose, *, allow_rest=True):
    constraints = rig.manifest.get('controllers', {}).get('constraints', [])
    limits = [limit for limit in constraints if limit['type'] in LIMIT_TYPES]
    if not limits:
        return
    bones = {bone['id']: bone for bone in rig.skeleton['bones']}
    by_bone = {}
    for limit in constraint_order(rig.skeleton, limits):
        by_bone.setdefault(limit['bone'], []).append(limit)
    for name, local_limits in by_bone.items():
        rest = bones[name]['rest']
        posed = {**rest, **pose['bones'].get(name, {})}
        # Playback restores locked scale even when the joint has no motion.
        for limit in local_limits:
            if limit['type'] == 'scale' or limit.get('lock_translation_scale', False):
                scale_error = np.max(np.abs(np.subtract(posed['scale'], rest['scale'])))
                require(scale_error <= LIMIT_TOLERANCE, 'ANIMATION_POSE_LIMIT',
                        'Locked scale must match rest scale.', asset=name, observed=[limit['id']])
        if allow_rest and _same_place(posed, rest):
            continue
        local_skeleton = {'bones': [bones[name]]}
        local_pose = {'bones': {name: posed}}
        # Each hard limit acts on a local transform. Start it from the
        # original channels so another limit cannot mask its correction.
        for limit in local_limits:
            held, _ = apply_constraints(local_skeleton, local_pose, [limit], ordered=True)
            require(_same_place(posed, held['bones'][name]), 'ANIMATION_POSE_LIMIT',
                    'Pose exceeds a joint limit of the rig.', asset=name, observed=[limit['id']])
        if not allow_rest and len(local_limits) > 1:
            # In a clip, individually tolerable corrections can accumulate.
            held, _ = apply_constraints(local_skeleton, local_pose, local_limits, ordered=True)
            require(_same_place(posed, held['bones'][name]), 'ANIMATION_POSE_LIMIT',
                    'Playback exceeds the pose tolerance under the combined joint limits.', asset=name,
                    observed=[limit['id'] for limit in local_limits])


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
    # Circular clamping moves an angle to the nearest limit endpoint on S^1.
    # Its error is max(0, |remainder(angle - center, tau)| - half), peaking
    # where angle - center is an odd multiple of pi.
    low, high = sorted((first, last))
    center = (limit['minimum'] + limit['maximum']) / 2
    half = (limit['maximum'] - limit['minimum']) / 2
    if high - low >= math.tau or math.ceil((low-center-math.pi)/math.tau) <= math.floor((high-center-math.pi)/math.tau):
        return max(0., math.pi - half)
    peak = max(abs(math.remainder(low-center, math.tau)),
               abs(math.remainder(high-center, math.tau)))
    return max(0., peak - half)


def _twist_phases(start, tangent, length):
    """Split the arc into continuous branches of the native signed twist."""
    phases = {0., length}
    if start[1] or tangent[1]:
        cut = math.atan2(-start[1], tangent[1]) % math.pi
        if 0 < cut < length:
            phases.add(cut)

    # The native swing-twist decomposition uses identity twist when its
    # projection has length <= EPS. Split the arc at that circle as well.
    peak = _projection_peak(start, tangent)
    # Compute the minimum directly. Adding pi/2 loses precision on tiny arcs.
    trough = _projection_peak(tangent, -start) % math.pi
    smallest = math.hypot(*_arc_point(start, tangent, trough))
    largest = math.hypot(*_arc_point(start, tangent, peak))
    fallback_edges = set()
    if smallest <= EPS < largest:
        distance = math.asin(math.sqrt((EPS**2-smallest**2)/(largest**2-smallest**2)))
        for phase in ((trough-distance) % math.pi, (trough+distance) % math.pi):
            if 0 < phase < length:
                fallback_edges.add(phase)
    return sorted(phases | fallback_edges), fallback_edges


def _swing_error(angle, cap):
    if angle <= cap:
        return 0.
    half = angle/2
    cosine = math.cos(half)
    if cosine > .9995:
        # Native SLERP uses normalized lerp near identity. Measure the angle
        # from the original swing to that interpolated rotation.
        weight = cap/angle
        return 2*math.atan2((1-weight)*math.sin(half), weight + (1-weight)*cosine)
    return angle-cap


def _correction_sine(swing, twist):
    # The two corrections act around perpendicular axes. Use the sine of
    # half their combined angle to retain precision near zero.
    return math.hypot(math.sin(swing/2), math.cos(swing/2)*math.sin(twist/2))


def _swing_twist_within_limit(start, tangent, end, length, limit):
    axis = unit(limit.get('axis', [0, 1, 0]))
    projected_start, projected_tangent, projected_end = (np.array([q[:3] @ axis, q[3]])
                                                         for q in (start, tangent, end))
    cross_start, cross_tangent = (q[:3] - axis*p[0] for q, p in
                                  ((start, projected_start), (tangent, projected_tangent)))
    swing_peak = _projection_peak(cross_start, cross_tangent) % math.pi
    fallback_peak = _projection_peak(start[:3], tangent[:3]) % math.pi
    cap = 0. if limit['type'] == 'hinge' else limit.get('swing', math.pi)
    tolerance = math.sin(LIMIT_TOLERANCE/2) + QUATERNION_ROUNDOFF

    def rotation(phase):
        return end if phase == length else _arc_point(start, tangent, phase)

    def projection(phase):
        return projected_end if phase == length else _arc_point(projected_start, projected_tangent, phase)

    def swing_error(q, axial, scalar, fallback):
        if fallback:
            angle = 2*math.atan2(math.hypot(*q[:3]), abs(scalar))
        else:
            angle = 2*math.atan2(math.hypot(*(q[:3] - axis*axial)), math.hypot(axial, scalar))
        return _swing_error(angle, cap)

    phases, fallback_edges = _twist_phases(projected_start, projected_tangent, length)
    for phase in phases:
        q = rotation(phase)
        axial, scalar = projection(phase)
        fallback = phase in fallback_edges or math.hypot(axial, scalar) <= EPS
        angle = 0. if fallback else (2*math.atan2(axial, scalar)+math.pi) % math.tau - math.pi
        actual = _correction_sine(swing_error(q, axial, scalar, fallback), _twist_error(angle, angle, limit))
        if actual > tolerance:
            return False

    for left, right in zip(phases, phases[1:]):
        axial, scalar = projection((left+right)/2)
        fallback = math.hypot(axial, scalar) <= EPS
        side = math.copysign(1., scalar) if scalar else 0.
        peak = fallback_peak if fallback else swing_peak

        def errors_at(phase):
            q = rotation(phase)
            axial, scalar = projection(phase)
            if fallback:
                angle = 0.
            elif side == 0.:
                angle = -math.pi
            else:
                # A continuous branch uses the scalar sign inside it to
                # read the one-sided twist at either cut.
                angle = 2*math.atan2(side*axial, abs(scalar))
            return swing_error(q, axial, scalar, fallback), angle

        pending = [(left, right, errors_at(left), errors_at(right))]
        while pending:
            low, high, first, last = pending.pop()
            swing = max(first[0], last[0], errors_at(peak)[0] if low < peak < high else 0.)
            twist = _twist_error(first[1], last[1], limit)
            bound = _correction_sine(swing, twist)
            if bound <= tolerance:
                continue
            if math.sin(max(swing, twist)/2) > tolerance:
                return False

            # The two maxima may occur at different phases. Test actual
            # corrections and tighten the bound only where it is inconclusive.
            middle = peak if low < peak < high else (low+high)/2
            between = errors_at(middle)
            actual = max(_correction_sine(error, _twist_error(angle, angle, limit))
                         for error, angle in (first, between, last))
            if actual > tolerance:
                return False
            if bound - actual > QUATERNION_ROUNDOFF and low < middle < high:
                pending.extend(((low, middle, first, between), (middle, high, between, last)))
    return True


def _ball_peak(start, end):
    # Along a shortest arc the absolute scalar component is smallest
    # at an endpoint or a zero crossing. Using the scalar sign preserves
    # a half turn even when the vector norm rounds just below one.
    if start[3]*end[3] <= 0:
        return math.pi
    return max(qangle(start), qangle(end))


def _lock_error(forbidden):
    # Removing components in rotation-vector space differs from dropping
    # them in quaternion space by at most pi times their squared length.
    return 2*math.asin(min(1., forbidden)) + math.pi*forbidden**2


def _rotation_within_limit(start, tangent, end, length, limit):
    kind = limit['type']
    if kind == 'ball':
        return _swing_error(_ball_peak(start, end), limit.get('swing', math.pi)) <= LIMIT_TOLERANCE
    if kind == 'locked':
        axes = sorted(set(limit.get('axes', [0, 1, 2])))
        return _lock_error(_max_projection(start[axes], tangent[axes], length)) <= LIMIT_TOLERANCE
    return _swing_twist_within_limit(start, tangent, end, length, limit)


def _rotation_arc(first, last, rest):
    start, end = quaternion(first), quaternion(last)
    if np.dot(start, end) < 0.:
        end = -end
    difference = end - start
    tangent = difference - start*np.dot(start, difference)
    sine = math.hypot(*tangent)
    # Even a tiny nonzero arc can cross the identity twist threshold.
    length = math.atan2(sine, np.dot(start, end))
    inverse = qinverse(rest)
    tangent = tangent/sine if sine else tangent
    return qmul(inverse, start), qmul(inverse, tangent), qmul(inverse, end), length


def _rotation_groups(limits):
    # Successive locks zero coordinates of the same rotation vector.
    # Translation clamps commute with them and cannot affect rotation.
    groups = []
    for limit in limits:
        if limit['type'] == 'locked':
            axes = set(limit.get('axes', [0, 1, 2]))
            if groups and groups[-1]['type'] == 'locked':
                groups[-1]['axes'].update(axes)
                continue
            limit = dict(limit, axes=axes)
        groups.append(limit)
    return groups


def _correction_bound(start, tangent, end, length, limit, prior):
    """Bound the next correction for any input within prior radians of this arc."""
    kind = limit['type']
    if kind == 'locked':
        axes = sorted(limit['axes'])
        # A rotation error of r moves a unit quaternion by at most r/2.
        forbidden = _max_projection(start[axes], tangent[axes], length) + prior/2
        # A subsequent native lock can also discard a residual rotation
        # vector whose quaternion projection is at most 1e-9.
        return math.hypot(_lock_error(forbidden), 2e-9)

    cap = 0. if kind == 'hinge' else limit.get('swing', math.pi)
    if kind == 'ball':
        return _swing_error(min(math.pi, _ball_peak(start, end)+prior), cap)

    axis = unit(limit.get('axis', [0, 1, 0]))
    # Swing is distance to the subgroup of rotations about the twist axis.
    # Measure both projections to retain precision at zero and half a turn.
    cross = [q[:3] - axis*(q[:3] @ axis) for q in (start, tangent)]
    projected = [np.array([q[:3] @ axis, q[3]]) for q in (start, tangent)]
    trough = _projection_peak(projected[1], -projected[0]) % math.pi
    phases = (0., trough, length) if 0 < trough < length else (0., length)
    radius = min(math.hypot(*_arc_point(*projected, phase)) for phase in phases)
    swing = min(math.pi, 2*math.atan2(_max_projection(*cross, length), radius) + prior)
    if radius <= EPS + prior/2:
        swing = math.pi  # playback may use the identity twist fallback
    if limit['minimum'] <= -math.pi and limit['maximum'] >= math.pi:
        return _swing_error(swing, cap)

    # On a single signed branch the twist is monotone. Bound the change
    # of its projected argument by the tangent to a disk of radius prior/2.
    if start[3]*end[3] <= 0 or min(abs(start[3]), abs(end[3])) <= EPS + prior/2:
        low, high = -math.pi, math.pi
    else:
        low, high = sorted(2*math.atan((q[:3] @ axis)/q[3]) for q in (start, end))
        margin = 2*math.asin(min(1., prior/(2*radius)))
        low, high = low-margin, high+margin
    return _swing_error(swing, cap) + _twist_error(low, high, limit)


def _check_combined_rotations(rig, clip, limits):
    by_bone = {}
    for limit in constraint_order(rig.skeleton, limits):
        by_bone.setdefault(limit['bone'], []).append(limit)
    rests = {bone['id']: bone['rest']['rotation'] for bone in rig.skeleton['bones']}
    for track in clip['tracks']:
        name = track['target']
        local = by_bone.get(name, [])
        if track['path'] != 'rotation' or len(local) < 2:
            continue
        groups = _rotation_groups(local)
        for first, last in zip(track['values'], track['values'][1:]):
            arc = _rotation_arc(first, last, rests[name])
            if arc[-1] == 0.:
                continue
            # Carry each correction forward in playback order. Independent
            # maxima alone do not bound a clamp applied to a changed input.
            error = 0.
            for group in groups:
                error += _correction_bound(*arc, group, error)
                require(error <= LIMIT_TOLERANCE, 'ANIMATION_POSE_LIMIT',
                        'Combined joint limits may exceed the playback tolerance.', asset=name,
                        observed=[limit['id'] for limit in local])


def _check_transition_limits(rig, source, target, locked):
    constraints = rig.manifest.get('controllers', {}).get('constraints', [])
    limits = [limit for limit in constraints if limit['type'] in LIMIT_TYPES and limit['bone'] not in locked]
    if not limits:
        return
    rests = {bone['id']: bone['rest'] for bone in rig.skeleton['bones']}
    for limit in constraint_order(rig.skeleton, limits):
        name, kind = limit['bone'], limit['type']
        if kind == 'scale':
            continue  # Endpoint checks bound linear scale interpolation.
        rest = rests[name]
        first = {**rest, **source['bones'].get(name, {})}
        last = target['bones'][name]
        arc = _rotation_arc(first['rotation'], last['rotation'], rest['rotation'])
        if arc[-1] == 0. and np.array_equal(first['translation'], last['translation']):
            # A joint held still keeps the same rest exemption as a stored pose.
            continue

        if kind == 'translation':
            # Each translation component is linear, so the endpoints bound it.
            axes = limit.get('axes', [0, 1, 2])
            offsets = (np.array([first['translation'], last['translation']]) - rest['translation'])[:, axes]
            within_limit = np.max(np.abs(offsets - np.clip(offsets, limit['minimum'], limit['maximum']))) <= LIMIT_TOLERANCE
        else:
            # SLERP and the small-angle normalized lerp traverse the same
            # unit-quaternion arc. Its phase need not equal the blend weight.
            within_limit = _rotation_within_limit(*arc, limit)
        require(within_limit, 'ANIMATION_POSE_LIMIT',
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
    # Playback enforces hard limits even on joints with no authored tracks.
    # The actual clip endpoints must fit without the stored-pose exemption.
    constraints = rig.manifest.get('controllers', {}).get('constraints', [])
    if any(limit['type'] in LIMIT_TYPES for limit in constraints):
        for time in (times[0], times[-1]):
            posed = evaluate_animation(rig, clip, time, constraints=False, _validated=True)['pose']
            _check_limits(rig, posed, allow_rest=False)
    # Each ordered translation clamp is monotone and 1-Lipschitz per
    # component, so endpoint checks already bound the net translation error.
    rotations = [c for c in constraints if c['type'] in LIMIT_TYPES and c['type'] not in ('translation', 'scale')]
    if len(rotations) > 1:
        _check_combined_rotations(rig, clip, rotations)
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
        validate_contract(_read(path), 'Pose')
    except RigError as exc:
        raise RigError('ANIMATION_POSE_EXISTS', 'The file is not a pose, so it is not replaced.',
                       stage='animation3d', asset=path.name) from exc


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
