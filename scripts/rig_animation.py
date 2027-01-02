"""Continuous-time clips, SLERP/Hermite interpolation, contacts, layers and baking."""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
import math
from numbers import Integral, Rational
from pathlib import Path
import numpy as np
from rig_contracts import DEFAULT_LIMITS, validate_contract
from rig_constraints import apply_constraints, constraint_order
from rig_errors import atomic_json, read_json, require
from rig_ik import solve_ik, validate_chain
from rig_math import EPS, IDENTITY_Q, qangle, qinverse, qmul, quaternion, signed_twist, slerp, swing_twist, unit
from rig_models import RigAsset
from rig_skeleton import evaluate_fk, neutral_pose


def validate_animation(rig: RigAsset, clip: dict) -> dict:
    validate_contract(clip, 'AnimationClip')
    skeleton = rig.skeleton;limits = rig.manifest.get('limits', DEFAULT_LIMITS)
    require(clip['rig_id'] in (rig.manifest.get('id'), 'imported'), 'RIG_CLIP_COMPATIBILITY', 'Clip targets a different rig.')
    require(clip['skeleton_version'] == skeleton['version'], 'RIG_CLIP_VERSION', 'Clip skeleton version is stale.')
    require(clip['duration'] <= limits['duration'] and clip['fps'] <= limits['fps'], 'RIG_LIMIT_ANIMATION', 'Clip duration/frame rate exceeds its budget.')
    bones = {b['id'] for b in skeleton['bones']};meshes = rig.geometry.by_id();seen = set();keys = 0
    for track in clip['tracks']:
        key = (track['target'], track['path'])
        require(key not in seen, 'RIG_ANIMATION_DUPLICATE', 'A clip cannot repeat a target/path channel.');seen.add(key)
        times = np.array(track['times'], dtype=float);values = np.array(track['values'], dtype=float)
        require(times.ndim == 1 and len(times) == len(values) and np.all(np.diff(times) > 0)
                and times[0] >= 0 and times[-1] <= float(clip['duration'])+1e-7,
                'RIG_ANIMATION_TIME', 'Clip keys must have ordered times within its duration.')
        keys += len(times)
        if track['path'] == 'weights':
            require(track['target'] in meshes and bool(meshes[track['target']].morphs), 'RIG_MORPH_REFERENCE', 'Weight animation targets missing morphs.')
            width = len(meshes[track['target']].morphs)
            require(np.all(np.abs(values) <= 2), 'RIG_MORPH_RANGE', 'Morph keys must stay in [-2,2].')
        else:
            require(track['target'] in bones, 'RIG_ANIMATION_REFERENCE', 'Bone animation target is missing.')
            width = 4 if track['path'] == 'rotation' else 3
            if track['path'] == 'rotation':
                require(np.all(np.abs(np.linalg.norm(values, axis=1)-1) < 1e-5), 'RIG_QUATERNION', 'Rotation keyframes must be unit quaternions.')
            if track['path'] == 'scale':require(np.all(values > 1e-8), 'RIG_SINGULAR_TRANSFORM', 'Animated scale must remain positive.')
        require(values.shape == (len(times), width), 'RIG_ANIMATION_VALUES', 'Animation channel dimensions are invalid.')
        if track['interpolation'] == 'CUBICSPLINE':
            require(len(times) >= 2 and np.asarray(track.get('in_tangents')).shape == values.shape
                    and np.asarray(track.get('out_tangents')).shape == values.shape,
                    'RIG_CUBIC_TANGENTS', 'Cubic channels require finite in/out tangents for every key.')
        else:
            require('in_tangents' not in track and 'out_tangents' not in track, 'RIG_CUBIC_TANGENTS', 'Non-cubic tracks cannot declare unused tangents.')
    require(keys <= limits['keyframes'], 'RIG_LIMIT_KEYFRAMES', 'Clip key budget exceeded.')
    # Rig validation samples can miss entire segments between held keys.
    for track in clip['tracks']:
        if (track['path'] == 'rotation' and track['interpolation'] == 'CUBICSPLINE'
                and track.get('rotation_signs', 'aligned') == 'aligned'):
            for left in range(len(track['times']) - 1):
                _cubic_rotation_flip(track, left)
    chains = {c['id']: c for c in rig.manifest.get('controllers', {}).get('ik', [])}
    intervals = {}
    for contact in clip['contacts']:
        require(contact['chain'] in chains, 'RIG_CONTACT_CHAIN', 'Contact references a missing IK chain.')
        validate_chain(skeleton, chains[contact['chain']])
        # Rounding can collapse a short interval. Mixed NumPy comparisons can
        # also hide an overlap that becomes visible at playback precision.
        start, end = contact['start'], contact['end']
        require(0 <= start < end <= clip['duration']
                and 0 <= float(start) < float(end) <= float(clip['duration']),
                'RIG_CONTACT_INTERVAL', 'Contact interval is invalid.')
        previous = intervals.setdefault(contact['chain'], [])
        for other_start, other_end in previous:
            require((end <= other_start or other_end <= start)
                    and (float(end) <= float(other_start) or float(other_end) <= float(start)),
                    'RIG_CONTACT_CONFLICT', 'One limb cannot have overlapping contact targets.')
        previous.append((start, end))
    require(all(e['time'] <= clip['duration'] and float(e['time']) <= float(clip['duration'])
                for e in clip['events']), 'RIG_EVENT_TIME', 'Animation event exceeds its clip duration.')
    return dict(tracks=len(seen), keyframes=keys, contacts=len(clip['contacts']))


def _cubic_rotation_flip(track: dict, left: int) -> bool:
    """Choose one sign for the entire segment, rejecting degenerate alignment."""
    if track.get('rotation_signs') == 'authored':
        return False
    a, b = np.asarray(track['values'][left:left+2], dtype=float)
    dot = np.dot(a, b)
    # For unit keys the sum of absolute products is at most one (plus
    # validation tolerance). Allow for four products and three additions.
    if abs(dot) <= 8 * math.ulp(1.):
        dot = sum(Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a, b))
    dt = float(track['times'][left+1]) - float(track['times'][left])
    m0 = dt*np.asarray(track['out_tangents'][left], dtype=float)
    m1 = dt*np.asarray(track['in_tangents'][left+1], dtype=float)
    if dot < 0 and _rotation_safe(_rotation_controls(a, -b, m0, -m1)):
        return True
    # Even identical keys can cancel against their tangents between samples.
    require(_rotation_safe(_rotation_controls(a, b, m0, m1)), 'RIG_QUATERNION',
            'Cubic rotation segment is unsafe with the permitted key signs.')
    return False


def _rotation_controls(a, b, m0, m1):
    """Bezier controls with a fifth coordinate bounding local arithmetic scale."""
    points = np.array([a, a + m0/3, b - m1/3, b])
    scale = np.linalg.norm([abs(a), abs(a)+abs(m0)/3, abs(b)+abs(m1)/3, abs(b)], axis=1)
    return np.column_stack((points, scale))


def _split_rotation(points, u=.5, v=.5):
    """Subdivide by de Casteljau, retaining small endpoint distances separately."""
    p, q, r = v*points[:-1] + u*points[1:]
    s, t = v*p + u*q, v*q + u*r
    mid = v*s + u*t
    return np.array([points[0], p, s, mid]), np.array([mid, t, r, points[3]])


def _rotation_safe(points, rounded=None, viewer_error=0.):
    """Certify nonzero norm and, for export, at most 1e-4 radians of drift."""
    pending = [(points, rounded, 0)]
    for _ in range(2048):
        if not pending:
            return True
        curve, other, depth = pending.pop()
        # Each component stays inside its control range. Distance from that
        # box to zero bounds the norm below, even near a repeated minimum.
        xyz = curve[:, :4]
        nearest = np.maximum(0., np.maximum(xyz.min(axis=0), -xyz.max(axis=0)))
        # Subdivide the absolute contributions too, so large handles only
        # affect the error margin where their basis weights are appreciable.
        margin = (16 + 4*depth)*np.finfo(float).eps
        lower = np.linalg.norm(nearest) - margin*curve[:, 4].max()
        if other is None:
            if lower > EPS:
                continue
        else:
            # The difference is itself a Bezier curve. A ball of radius e
            # around q subtends at most asin(e/|q|) in quaternion space.
            error = np.linalg.norm(xyz - other[:, :4], axis=1).max()
            error += margin*(curve[:, 4] + other[:, 4]).max()
            # GLTFLoader writes the result through a float32 buffer before
            # normalization. Reserve room for this and the final unit vector.
            error += viewer_error
            if lower - error > EPS and error <= math.sin(5e-5 - 2*float(np.finfo(np.float32).eps))*lower:
                continue
        if depth >= 64 or np.any(np.linalg.norm(xyz[::3], axis=1) <= EPS):
            return False
        left, right = _split_rotation(curve)
        first, second = (None, None) if other is None else _split_rotation(other)
        pending.extend(((left, first, depth+1), (right, second, depth+1)))
    return False


def _rotation_intervals(times, keys, incoming, outgoing, boundaries):
    """Restrict each segment to common playback times, holding outside the keys."""
    i = 0
    for start, end in zip(boundaries, boundaries[1:]):
        if end <= times[0] or start >= times[-1]:
            key = keys[0 if end <= times[0] else -1]
            yield np.tile(np.append(key, np.linalg.norm(key)), (4, 1)), 0.
            continue
        while start >= times[i+1]:
            i += 1
        lo, hi = times[i:i+2]
        dt = hi - lo
        points = _rotation_controls(keys[i], keys[i+1], dt*outgoing[i], dt*incoming[i+1])
        if start > lo:
            _, points = _split_rotation(points, (start-lo)/dt, (hi-start)/dt)
        if end < hi:
            points, _ = _split_rotation(points, (end-start)/(hi-start), (hi-end)/(hi-start))
        # GLTFLoader forms p³-p² and (p³-p²)-p²+p. The absolute error
        # survives even when the exact basis vanishes. For p in [0,1],
        # computing p costs <= 2 eps, each tangent basis has slope <= 1,
        # and rounded powers and sums cost < 6 further eps. Bound the
        # key bases separately and retain the ORIGINAL segment scale
        # through subdivision, including across shifted key times.
        viewer_error = np.finfo(float).eps * (
            32*(np.linalg.norm(keys[i]) + np.linalg.norm(keys[i+1]))
            + 8*dt*(np.linalg.norm(outgoing[i]) + np.linalg.norm(incoming[i+1])))
        yield points, viewer_error


def cubic_rotation_export_safe(track, times32, keys32, ins32, outs32):
    times, keys, incoming, outgoing = (np.asarray(track[field], dtype=float)
        for field in ('times', 'values', 'in_tangents', 'out_tangents'))
    boundaries = np.union1d(times, times32)
    native = _rotation_intervals(times, keys, incoming, outgoing, boundaries)
    rounded = _rotation_intervals(times32, keys32, ins32, outs32, boundaries)
    return all(_rotation_safe(a, b, error) for (a, _), (b, error) in zip(native, rounded))


def signed_cubic_rotation(track: dict) -> dict:
    """Return an export copy with the same segment choices as evaluation."""
    result = deepcopy(track)
    if track.get('rotation_signs') == 'authored':
        return result
    sign = 1
    for i in range(len(track['values'])):
        if i and _cubic_rotation_flip(track, i-1):
            sign = -sign
        for field in ('values', 'in_tangents', 'out_tangents'):
            result[field][i] = (sign*np.asarray(track[field][i])).tolist()
    return result


def evaluate_track(track: dict, time: float) -> np.ndarray:
    path, interpolation = track['path'], track['interpolation']
    aligned_rotation = (path == 'rotation' and interpolation == 'CUBICSPLINE'
                        and track.get('rotation_signs') != 'authored')
    # Match JSON precision before comparing endpoints or choosing a key interval.
    time = float(time)
    times = np.asarray(track['times'], dtype=float);values = np.asarray(track['values'], dtype=float)
    require(math.isfinite(time), 'RIG_NONFINITE', 'Animation time must be finite.')
    if time <= times[0]:return values[0].copy()
    if time >= times[-1]:return values[-1].copy()
    right = int(np.searchsorted(times, time, side='right'));left = right-1
    # Even at zero weight, interpolation can renormalize a rest rotation.
    if time == times[left] or interpolation == 'STEP':
        return values[left].copy()
    dt = times[right]-times[left];u = (time-times[left])/dt
    a, b = values[left], values[right]
    # Renormalizing a held rotation can change which side of a half-turn
    # a joint limit sees. Preserve the same components as at the keys.
    if interpolation == 'CUBICSPLINE':
        out_tangent = np.asarray(track['out_tangents'][left], dtype=float)
        in_tangent = np.asarray(track['in_tangents'][right], dtype=float)
        if path == 'rotation':
            if aligned_rotation and _cubic_rotation_flip(track, left):
                b = -b;in_tangent = -in_tangent
            # Opposite keys can become a hold only after sign alignment.
            if np.array_equal(a, b) and not np.any(out_tangent) and not np.any(in_tangent):
                return a.copy()
            if aligned_rotation:
                v = (times[right]-time)/dt
                return quaternion(v*v*(1+2*u)*a + u*u*(1+2*v)*b
                                  + dt*u*v*(v*out_tangent - u*in_tangent))
        # Authored rotations retain the original operation order. Normalization
        # can amplify small rounding differences when tangents nearly cancel.
        result = (2*u**3-3*u**2+1)*a+(u**3-2*u**2+u)*dt*out_tangent+(-2*u**3+3*u**2)*b+(u**3-u**2)*dt*in_tangent
        return quaternion(result) if path == 'rotation' else result
    if path == 'rotation':
        # SLERP takes the shortest arc, so opposite signs also hold still.
        if np.array_equal(a, b) or np.array_equal(a, -b):
            return a.copy()
        return slerp(a, b, u)
    return a*(1-u)+b*u


def contact_is_active(contact: dict, time: float, duration: float) -> bool:
    start, end = float(contact['start']), float(contact['end'])
    time = float(time)
    return start <= time < end or (time == end == float(duration) and contact['end'] == duration)


def loop_seconds(value) -> Fraction:
    """Keep exact times and recover common fractions after a JSON round trip."""
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, (Rational, Decimal)):
        return Fraction(value)
    seconds = float(value)
    exact = Fraction(seconds)
    # Recover e.g. 1/3 only if it maps to this very float. A tolerance here
    # would wrap a sample one representable instant before the boundary.
    simple = exact.limit_denominator()
    return simple if float(simple) == seconds else exact


def _loop_divmod(time, duration):
    period = loop_seconds(duration)
    if isinstance(time, (float, np.floating)):
        sample = Fraction(float(time))
        # When JSON changes an exact period, keep the sample's exact value too.
        if isinstance(duration, (Rational, Decimal)) and period != loop_seconds(float(duration)):
            return divmod(sample, period)
        # A boundary can round either way. Compare the rounded multiple
        # before simplifying the sample, without snapping adjacent floats.
        cycles = round(sample / period)
        if float(cycles * period) == float(time):
            return cycles, Fraction(0)
    return divmod(loop_seconds(time), period)


def evaluate_animation(rig: RigAsset, clip: dict | str, time: float, *, loop=False,
                       contacts=True, constraints=True, _validated=False) -> dict:
    clip = rig.clips[clip] if isinstance(clip, str) else clip
    if not _validated:validate_animation(rig, clip)
    require(math.isfinite(time) and time >= 0, 'RIG_ANIMATION_TIME', 'Evaluation time must be finite and nonnegative.')
    duration = clip['duration']
    if loop and clip['loop']:
        cycles, remainder = _loop_divmod(time, duration)
        local_time = float(remainder)
    else:
        cycles, local_time = 0, min(float(duration), float(time))
    pose = neutral_pose(rig.skeleton, clip['id']+'-pose')
    meshes = rig.geometry.by_id();root_id = rig.skeleton['root']
    root_rest = next(b['rest']['translation'] for b in rig.skeleton['bones'] if b['id'] == root_id)
    root_cycle = np.zeros(3)
    for track in clip['tracks']:
        values = evaluate_track(track, local_time)
        if track['path'] == 'weights':pose['morphs'][track['target']] = dict(zip(meshes[track['target']].morphs, map(float, values)))
        else:pose['bones'].setdefault(track['target'], {})[track['path']] = values.tolist()
        if track['target'] == root_id and track['path'] == 'translation':
            root_cycle = evaluate_track(track, duration)-evaluate_track(track, 0)
    if cycles and clip['root_motion'] == 'embedded':
        root = pose['bones'].setdefault(root_id, {})
        root['translation'] = (np.array(root.get('translation', root_rest))+cycles*root_cycle).tolist()
    controller_data = rig.manifest.get('controllers', dict(ik=[], constraints=[]))
    ordered = constraint_order(rig.skeleton, controller_data['constraints']) if constraints else []
    changes = []
    if ordered:pose, changes = apply_constraints(rig.skeleton, pose, ordered, ordered=True)
    reports = []
    if contacts:
        chains = {c['id']: c for c in controller_data['ik']}
        pole_pose = deepcopy(pose)  # Contact solves may rotate the root.
        for contact in clip['contacts']:
            if not contact_is_active(contact, local_time, duration):continue
            target = np.array(contact['target'])+cycles*root_cycle
            chain = chains[contact['chain']]
            result = solve_ik(rig.skeleton, pose, chain, target, contact_pose=pole_pose,
                              constraints=ordered, orientation=contact.get('orientation'))
            pose = result.pose
            reports.append(dict(id=contact['id'], chain=contact['chain'], target=target.tolist(),
                                residual_m=result.residual_m, orientation_residual_rad=result.orientation_residual_rad,
                                reachable=result.reachable, converged=result.converged))
    root_delta = np.array(pose['bones'].get(root_id, {}).get('translation', root_rest))-root_rest
    return dict(pose=pose, time=local_time, cycle=cycles, root_motion=root_delta.tolist(), contacts=reports,
                constraints_applied=changes, events=[deepcopy(e) for e in clip['events'] if abs(float(e['time'])-local_time) < 1e-7])


def blend_poses(rig: RigAsset, base: dict, overlay: dict, weight: float, *, mask=None,
                additive=False, include_morphs=True) -> dict:
    require(math.isfinite(weight) and 0 <= weight <= 1, 'RIG_BLEND_WEIGHT', 'Blend weight must be within [0,1].')
    result = deepcopy(base);bone_index = {b['id']: b for b in rig.skeleton['bones']}
    require(set(overlay['bones']) <= set(bone_index), 'RIG_POSE_REFERENCE', 'Overlay bone is missing.')
    def selected(name):
        return mask is None or any(name == entry or bone_index[name]['role'] == entry or
                                  bone_index[name]['role'].startswith(entry+'.') for entry in mask)
    for name, values in overlay['bones'].items():
        if not selected(name):continue
        rest = bone_index[name]['rest'];output = result['bones'].setdefault(name, {})
        for path, incoming in values.items():
            current = output.get(path, rest[path])
            if path == 'rotation':
                if additive:
                    delta = qmul(qinverse(rest[path]), incoming)
                    output[path] = quaternion(qmul(current, slerp(IDENTITY_Q, delta, weight))).tolist()
                else:output[path] = slerp(current, incoming, weight).tolist()
            elif additive and path == 'scale':
                output[path] = (np.asarray(current)*(1+weight*(np.asarray(incoming)/rest[path]-1))).tolist()
            elif additive:output[path] = (np.asarray(current)+weight*(np.asarray(incoming)-rest[path])).tolist()
            else:output[path] = (np.asarray(current)*(1-weight)+np.asarray(incoming)*weight).tolist()
    if include_morphs:
        for mesh, weights in overlay.get('morphs', {}).items():
            target = result['morphs'].setdefault(mesh, {})
            for name, amount in weights.items():
                old = target.get(name, rig.geometry.by_id()[mesh].morph_defaults.get(name, 0.))
                target[name] = old+amount*weight if additive else old*(1-weight)+amount*weight
                require(-2 <= target[name] <= 2, 'RIG_MORPH_RANGE', 'Layered morph weights exceed the supported range.')
    return result


def crossfade(rig: RigAsset, source: dict | str, target: dict | str, source_time: float,
              target_time: float, weight: float, *, mask=None, align_root=True) -> dict:
    a = evaluate_animation(rig, source, source_time)['pose'];b = evaluate_animation(rig, target, target_time)['pose']
    for mesh_id, weights in a.get('morphs', {}).items():
        defaults = rig.geometry.by_id()[mesh_id].morph_defaults
        destination = b['morphs'].setdefault(mesh_id, {})
        for name in weights:
            destination.setdefault(name, defaults.get(name, 0.))
    if align_root:
        root = rig.skeleton['root'];rest = next(x['rest']['translation'] for x in rig.skeleton['bones'] if x['id'] == root)
        start = evaluate_animation(rig, target, 0)['pose']
        anchor = evaluate_animation(rig, source, max(0., source_time-target_time))['pose']
        offset = np.asarray(anchor['bones'].get(root, {}).get('translation', rest))-start['bones'].get(root, {}).get('translation', rest)
        values = b['bones'].setdefault(root, {});values['translation'] = (np.asarray(values.get('translation', rest))+offset).tolist()
    return blend_poses(rig, a, b, weight, mask=mask)


def clip_from_poses(rig: RigAsset, identifier: str, times: list[float], poses: list[dict], *, fps=24,
                    loop=False, contacts=None, events=None, root_motion='embedded', provenance=None) -> dict:
    require(len(times) == len(poses) and len(times) >= 2 and times[0] == 0 and np.all(np.diff(times) > 0),
            'RIG_POSE_KEYS', 'Pose authoring requires at least two ordered samples beginning at zero.')
    tracks = []
    for bone in rig.skeleton['bones']:
        for path in ('translation', 'rotation', 'scale'):
            values = np.array([pose['bones'].get(bone['id'], {}).get(path, bone['rest'][path]) for pose in poses], dtype=float)
            if path == 'rotation':
                for i in range(1, len(values)):
                    if np.dot(values[i], values[i-1]) < 0:values[i] *= -1
            if np.max(np.abs(values-np.asarray(bone['rest'][path]))) < 1e-9:continue
            tracks.append(dict(schema_version=1, target=bone['id'], path=path, interpolation='LINEAR', times=list(times), values=values.tolist()))
    for mesh in rig.geometry.meshes:
        if not mesh.morphs:continue
        values = [[pose.get('morphs', {}).get(mesh.id, {}).get(name, mesh.morph_defaults.get(name, 0.)) for name in mesh.morphs] for pose in poses]
        track_times = list(times)
        if not np.any(values):
            if not any(mesh.morph_defaults.values()):continue
            track_times = [times[0], times[-1]]
            values = [values[0], values[-1]]
        tracks.append(dict(schema_version=1, target=mesh.id, path='weights', interpolation='LINEAR', times=track_times, values=values))
    if not tracks:
        bone = rig.skeleton['bones'][0]
        tracks = [dict(schema_version=1, target=bone['id'], path='rotation', interpolation='LINEAR',
                       times=[times[0], times[-1]], values=[list(bone['rest']['rotation']) for _ in range(2)])]
    if provenance is None:
        from rig_errors import timestamp
        provenance=dict(schema_version=1, tool_version='1.0.0', operation='Authored pose keyframes', created_at=timestamp(), input_hashes={}, ancestry=[])
    result = dict(schema_version=1, kind='hatch-3d-animation', id=identifier, version='1.0.0',
                  rig_id=rig.manifest['id'], skeleton_version=rig.skeleton['version'], duration=float(times[-1]), fps=fps,
                  loop=loop, tracks=tracks, events=deepcopy(events or []), contacts=deepcopy(contacts or []),
                  root_motion=root_motion, interruptible=True, reduced_motion_pose='neutral', provenance=provenance)
    validate_animation(rig, result)
    return result


def _check_baked_twist_interpolation(rig: RigAsset, poses: list[dict], *, bone_id=None,
                                     tolerance: float = 1e-12) -> None:
    # A SLERP projects onto the twist plane as a positive combination of its
    # endpoint projections. Track its unwrapped angle along that path; it must
    # fit in one copy of the allowed arc for the whole interval.
    bones = {b['id']: b for b in rig.skeleton['bones']}
    for c in rig.manifest.get('controllers', {}).get('constraints', []):
        if (bone_id is not None and c['bone'] != bone_id) or c['type'] not in ('hinge', 'swing-twist') or c['maximum'] - c['minimum'] >= math.tau - 1e-14:
            continue
        bone = bones[c['bone']]; rest = bone['rest']['rotation']; axis = unit(c.get('axis', [0, 1, 0]))
        keys = [np.asarray(p['bones'].get(c['bone'], {}).get('rotation', rest), dtype=float) for p in poses]
        for qa, qb in zip(keys, keys[1:]):
            # Match Three.js's component order before normalizing the keys.
            dot = sum(float(qa[i]) * float(qb[i]) for i in range(4))
            if dot < 0:qb = -qb
            a = quaternion(qmul(qinverse(rest), qa))
            if np.array_equal(qa, qb):
                # A held pose has no arc. Match native evaluation, including
                # its identity twist when the projection vanishes.
                _, twist = swing_twist(a, axis)
                start = end = signed_twist(twist, axis)
            else:
                b = quaternion(qmul(qinverse(rest), qb))
                av = np.array([a[3], np.dot(a[:3], axis)])
                bv = np.array([b[3], np.dot(b[:3], axis)])
                require(np.linalg.norm(av) > 1e-9 and np.linalg.norm(bv) > 1e-9,
                        'RIG_BAKE_TWIST', 'Cannot safely bake an ambiguous twist interpolation.')
                start = signed_twist(a, axis)
                delta = 2 * math.atan2(av[0]*bv[1]-av[1]*bv[0], float(np.dot(av, bv)))
                end = start + delta
            safe = any(c['minimum'] - tolerance <= min(start, end) + shift and
                       max(start, end) + shift <= c['maximum'] + tolerance
                       for shift in (-math.tau, 0., math.tau))
            require(safe, 'RIG_BAKE_TWIST',
                    'Baked rotation would interpolate outside a twist limit; adjust the clip or bake rate.')


def bake_clip(rig: RigAsset, clip: dict, *, fps=None) -> dict:
    validate_animation(rig, clip);fps = fps or clip['fps']
    if not clip['contacts'] and not rig.manifest.get('controllers', {}).get('constraints'):
        return deepcopy(clip)  # Preserve imported STEP and cubic tangents exactly.
    require(all(t['interpolation'] != 'STEP' for t in clip['tracks']), 'RIG_BAKE_STEP',
            'A constrained STEP clip requires explicit stepped pose keys; export without baking only after removing live controls.')
    require(type(fps) is int and 1 <= fps <= rig.manifest.get('limits', DEFAULT_LIMITS)['fps'], 'RIG_FRAME_RATE', 'Bake frame rate exceeds the allowed range.')
    samples = max(2, int(math.ceil(clip['duration']*fps))+1)
    require(samples*len(rig.skeleton['bones'])*3 <= rig.manifest.get('limits', DEFAULT_LIMITS)['keyframes'],
            'RIG_LIMIT_KEYFRAMES', 'Estimated bake exceeds its keyframe budget.')
    times = np.linspace(0, clip['duration'], samples).tolist()
    # Contact boundaries and original step transitions are explicit sample points.
    times = sorted(set(times+[x[k] for x in clip['contacts'] for k in ('start', 'end')]))
    poses = [evaluate_animation(rig, clip, t, _validated=True)['pose'] for t in times]
    _check_baked_twist_interpolation(rig, poses)
    result = clip_from_poses(rig, clip['id'], times, poses, fps=fps, loop=clip['loop'],
                             events=clip['events'], root_motion=clip['root_motion'], provenance=clip['provenance'])
    result['version'] = clip['version'];result['interruptible'] = clip['interruptible']
    # Contacts are baked to channels. Keeping active contacts here would solve twice.
    return result


def reduce_keys(clip: dict, *, tolerance=1e-4) -> dict:
    require(math.isfinite(tolerance) and tolerance > 0, 'RIG_KEY_TOLERANCE', 'Reduction tolerance must be positive.')
    result = deepcopy(clip)
    for track in result['tracks']:
        if track['interpolation'] != 'LINEAR' or len(track['times']) <= 2:continue
        times = track['times'];values = np.array(track['values']);keep = {0, len(times)-1}
        pending = [(0, len(times)-1)]
        while pending:
            a, b = pending.pop()
            if b-a <= 1:continue
            errors = []
            for i in range(a+1, b):
                t = (times[i]-times[a])/(times[b]-times[a])
                predicted = slerp(values[a], values[b], t) if track['path'] == 'rotation' else values[a]*(1-t)+values[b]*t
                errors.append(qangle(values[i], predicted) if track['path'] == 'rotation' else float(np.max(np.abs(values[i]-predicted))))
            if max(errors) > tolerance:
                i = a+1+int(np.argmax(errors));keep.add(i);pending.extend([(a, i), (i, b)])
        keep = sorted(keep);track['times'] = [times[i] for i in keep];track['values'] = values[keep].tolist()
    return result


def save_pose(path: str | Path, pose: dict) -> None:
    validate_contract(pose, 'Pose');atomic_json(path, pose)


def load_pose(path: str | Path) -> dict:
    return validate_contract(read_json(path), 'Pose')
