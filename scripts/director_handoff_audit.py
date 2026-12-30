"""Read-only physical continuity audit for a two-actor Director handoff.

Frames are inclusive Director frame numbers. ``fps`` converts those frame
numbers to the rig evaluator's seconds; transforms and reported distances use
the rig system's canonical meters and column-vector convention.
"""
from __future__ import annotations

import math

import numpy as np

from rig_animation import evaluate_animation
from rig_attachments import socket_world
from rig_math import transform_matrix


def _identity(rig):
    manifest = rig.manifest
    return dict(id=manifest.get('id'), version=manifest.get('version'),
                skeleton_version=rig.skeleton.get('version'))


def _distance(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def _issue(kind, frame, message, *, actor=None, distance_m=None):
    result = dict(kind=kind, frame=frame, message=message, units='meters')
    if actor is not None:
        result['actor'] = actor
    if distance_m is not None:
        result['distance_m'] = float(distance_m)
    return result


def audit_handoff(spec: dict, rigs: dict, *, max_samples: int = 100_000) -> dict:
    """Audit exact rig identities, hand contacts, sample coverage and ownership.

    ``spec`` follows the shape exercised in ``tests/test_director_handoff_audit.py``.
    The function never mutates a rig, clip, or input document. A report can
    contain contact failures independently from ownership failures: touching
    the prop does not grant authority to move it.
    """
    if type(max_samples) is not int or max_samples < 1:
        raise ValueError('max_samples must be a positive integer')
    frame_range = spec['frame_range']
    start, end = frame_range['start'], frame_range['end']
    fps = spec['fps']
    if (type(start) is not int or type(end) is not int or start < 0 or end < start
            or type(fps.get('numerator')) is not int or type(fps.get('denominator')) is not int
            or fps['numerator'] <= 0 or fps['denominator'] <= 0):
        raise ValueError('frame range and rational fps are invalid')
    frames = list(range(start, end + 1))
    actors = spec['actors']
    if not isinstance(actors, dict) or len(actors) != 2 or set(actors) - set(rigs):
        raise ValueError('handoff requires exactly two actors with supplied rig assets')
    if len(frames) * len(actors) > max_samples:
        raise ValueError('handoff actor-frame sample budget exceeded')
    transfer = spec['transfer_frame']
    tolerance = spec['tolerance_m']
    if type(transfer) is not int or transfer not in frames or not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('transfer frame or position tolerance is invalid')

    issues = []
    expected_ids = spec['expected_rig_identities']
    for actor_id, actor in actors.items():
        rig = rigs[actor_id]
        expected = expected_ids.get(actor_id)
        declared = dict(id=actor.get('rig_id'), version=actor.get('rig_version'),
                        skeleton_version=actor.get('skeleton_version'))
        if expected is None or _identity(rig) != expected or declared != expected:
            issues.append(_issue('identity', start, 'Rig identity does not match the exact expected identity.', actor=actor_id))

    def complete_rows(field, key):
        rows = spec[field]
        found = [row.get(key) for row in rows]
        if found != frames:
            for frame in frames:
                if frame not in found:
                    issues.append(_issue('coverage', frame, f'{field} is missing an ordered frame sample.'))
                    break
            else:
                issues.append(_issue('coverage', start, f'{field} samples are not in exact frame order.'))
            return None
        return {row[key]: row for row in rows}

    prop_rows = complete_rows('prop_samples', 'frame')
    owner_rows = complete_rows('ownership', 'frame')
    if prop_rows is None or owner_rows is None:
        return dict(ok=False, samples_checked=0, contacts=[], first_issue=issues[0], issues=issues)

    contacts = []
    fps_value = fps['numerator'] / fps['denominator']
    placements = {actor_id: transform_matrix(actor['placement']) for actor_id, actor in actors.items()}
    grip_offsets = {actor_id: transform_matrix(actor['grip_offset']) for actor_id, actor in actors.items()}
    poses = {}
    for actor_id, actor in actors.items():
        rig = rigs[actor_id]
        clip_id = actor['clip_id']
        if clip_id not in rig.clips:
            issues.append(_issue('identity', start, 'Declared clip is unavailable on the exact rig.', actor=actor_id))
            continue
        for frame in frames:
            sample_identity = actor.get('identity_samples', {}).get(frame)
            if sample_identity is not None and sample_identity != expected_ids[actor_id]:
                issues.append(_issue('identity', frame, 'Rig identity changed during the shot.', actor=actor_id))
                break
            time_seconds = frame / fps_value
            evaluated = evaluate_animation(rig, clip_id, time_seconds)
            poses[(actor_id, frame)] = evaluated['pose']

    required = {}
    for actor_id, actor in actors.items():
        required_frames = set()
        for interval in actor['required_frames']:
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                raise ValueError('required frame intervals must be [start, end] pairs')
            low, high = interval
            if type(low) is not int or type(high) is not int or low < start or high > end or high < low:
                raise ValueError('required frame interval is outside the audited range')
            required_frames.update(range(low, high + 1))
        required[actor_id] = required_frames | {transfer}

    for frame in frames:
        prop_world = transform_matrix(prop_rows[frame]['transform'])
        prop_point = prop_world[:3, 3]
        for actor_id, actor in actors.items():
            if frame not in required[actor_id] or (actor_id, frame) not in poses:
                continue
            rig = rigs[actor_id]
            hand = placements[actor_id] @ socket_world(rig, poses[(actor_id, frame)], actor['socket_id']) @ grip_offsets[actor_id]
            dist = _distance(hand[:3, 3], prop_point)
            contacts.append(dict(actor=actor_id, frame=frame, contact=dist <= tolerance,
                                 distance_m=dist, tolerance_m=float(tolerance)))
            if dist > tolerance:
                issues.append(_issue('gap', frame, 'Required hand grip is separated from the prop.', actor=actor_id, distance_m=dist))

    known = set(actors)
    owner_by_frame = {}
    for frame in frames:
        owners = owner_rows[frame].get('owners')
        if not isinstance(owners, list) or any(owner not in known for owner in owners):
            issues.append(_issue('ownership', frame, 'Ownership sample names an unknown actor or is malformed.'))
            continue
        if len(owners) > 1:
            issue = _issue('double_owner', frame, 'More than one actor has prop authority.')
            issue['actors'] = list(owners)
            issues.append(issue)
        elif len(owners) == 0:
            issues.append(_issue('ownership', frame, 'The prop has no authoritative owner.'))
        else:
            owner_by_frame[frame] = owners[0]
    if transfer - 1 in owner_by_frame and transfer in owner_by_frame:
        before, after = owner_by_frame[transfer - 1], owner_by_frame[transfer]
        if before == after:
            issues.append(_issue('ownership', transfer, 'Ownership did not change at the declared transfer frame.', actor=after))
        else:
            for frame, actual, expected in ((frame, owner_by_frame[frame], before)
                                             for frame in frames if frame < transfer and frame in owner_by_frame):
                if actual != expected:
                    issues.append(_issue('ownership', frame, 'Prop authority changed before the declared transfer.', actor=actual))
                    break
            for frame, actual, expected in ((frame, owner_by_frame[frame], after)
                                             for frame in frames if frame >= transfer and frame in owner_by_frame):
                if actual != expected:
                    issues.append(_issue('ownership', frame, 'Prop authority changed after the declared transfer.', actor=actual))
                    break
    elif transfer == start:
        issues.append(_issue('ownership', transfer, 'A transfer requires an in-range prior owner sample.'))

    # A bounded default catches obvious sampled teleports while permitting normal
    # motion; callers with a tighter production envelope can set the explicit cap.
    continuity_limit = spec.get('max_discontinuity_m', max(1.0, float(tolerance) * 100.0))
    if not isinstance(continuity_limit, (int, float)) or not math.isfinite(continuity_limit) or continuity_limit <= 0:
        raise ValueError('max_discontinuity_m must be finite and positive')
    previous = None
    for frame in frames:
        point = transform_matrix(prop_rows[frame]['transform'])[:3, 3]
        if previous is not None:
            step = _distance(point, previous)
            if step > continuity_limit:
                issues.append(_issue('discontinuity', frame, 'Sampled prop world position jumps beyond the continuity limit.',
                                     actor=owner_by_frame.get(frame), distance_m=step))
        previous = point

    issues.sort(key=lambda item: (item['frame'], {'identity': 0, 'coverage': 1, 'double_owner': 2,
                                                  'ownership': 3, 'gap': 4, 'discontinuity': 5}.get(item['kind'], 9)))
    return dict(ok=not issues, samples_checked=len(frames), contacts=contacts,
                first_issue=issues[0] if issues else None, issues=issues)
