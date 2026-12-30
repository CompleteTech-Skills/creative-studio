"""Exact-frame preserve-world prop handoffs between native animated rigs."""
from __future__ import annotations

import math

import numpy as np

from animation3d_contracts import KINDS, validate_contract
from rig_animation import evaluate_animation
from rig_attachments import prop_world, socket_world, transfer_prop
from rig_errors import RigError, require
from rig_math import decompose


def _motion_pose(rig, motion, frame: float, fps: float) -> dict:
    clip = rig.clips[motion] if isinstance(motion, str) else motion
    return evaluate_animation(rig, clip, frame / fps)['pose']


def _orientation_error(a: np.ndarray, b: np.ndarray) -> float:
    relative = a[:3, :3].T @ b[:3, :3]
    cosine = min(1.0, max(-1.0, (float(np.trace(relative)) - 1.0) * 0.5))
    return math.acos(cosine)


def evaluate_handoff(interaction: dict, rigs: dict, initial_prop: dict,
                     motions: dict, frame: float, *, fps: float = 24) -> dict:
    """Evaluate one prop at ``frame`` from native rig motions and initial state.

    ``rigs`` and ``motions`` are keyed by participant actor ID. Native animation
    clips use seconds internally, so the requested frame is converted by ``fps``.
    Handoffs are instantaneous and preserve the prop's world transform.
    """
    require(interaction.get('kind') == KINDS['interaction'], 'ANIMATION_KIND',
            'Handoff evaluation requires an Animation3D interaction.', stage='animation3d')
    validate_contract(interaction)
    require(type(frame) in (int, float) and math.isfinite(frame) and frame >= 0,
            'ANIMATION_HANDOFF_FRAME', 'Requested frame must be finite and nonnegative.', stage='animation3d')
    require(type(fps) in (int, float) and math.isfinite(fps) and fps > 0,
            'ANIMATION_HANDOFF_FPS', 'Frame rate must be finite and positive.', stage='animation3d')
    require(interaction['start_frame'] <= frame <= interaction['end_frame'],
            'ANIMATION_HANDOFF_FRAME', 'Requested frame is outside the interaction.', stage='animation3d')
    require(set(rigs) >= {p['actor_id'] for p in interaction['participants']},
            'ANIMATION_HANDOFF_RIG', 'Every participant must bind to a native rig.', stage='animation3d')
    require(set(motions) >= {p['actor_id'] for p in interaction['participants']},
            'ANIMATION_HANDOFF_MOTION', 'Every participant needs a native motion source.', stage='animation3d')
    participants = {p['actor_id']: p for p in interaction['participants']}
    for actor_id, participant in participants.items():
        rig = rigs[actor_id]
        bones = {b['id'] for b in rig.skeleton['bones']}
        require(participant.get('hand_bone') in bones,
                'ANIMATION_HANDOFF_BONE', 'Participant hand bone is absent from its native rig.', stage='animation3d')
        sockets = {s['id']: s for s in rig.manifest.get('attachments', [])}
        anchor = participant.get('grip_anchor')
        require(anchor in sockets and sockets[anchor]['bone'] == participant['hand_bone'],
                'ANIMATION_HANDOFF_SOCKET', 'Grip anchor must be a real socket on the declared hand bone.', stage='animation3d')

    prop = dict(initial_prop)
    require(prop.get('id') == interaction.get('prop_id'),
            'ANIMATION_HANDOFF_PROP', 'Initial prop ID must match the interaction prop ID.', stage='animation3d')
    owner = prop.get('owner')
    require(owner in participants and prop.get('socket') == participants[owner].get('grip_anchor'),
            'ANIMATION_HANDOFF_OWNER', 'Initial prop owner and grip anchor must match a participant.', stage='animation3d')
    changes = sorted(interaction.get('ownership_changes', []), key=lambda item: item['frame'])
    result = dict(frame=frame, prop=prop, owner=owner, transfers=[], status='ok',
                  review_required=False, errors=[])
    for change in changes:
        if change['frame'] > frame:
            break
        require(change['world_pose_policy'] == 'preserve' and change.get('transfer_duration_frames', 0) == 0,
                'ANIMATION_HANDOFF_UNSUPPORTED', 'Only instantaneous preserve-world transfers are supported.', stage='animation3d')
        previous, next_owner = change.get('previous_owner'), change.get('next_owner')
        previous_anchor = change.get('previous_anchor') or participants.get(previous, {}).get('grip_anchor')
        next_anchor = change.get('next_anchor') or participants.get(next_owner, {}).get('grip_anchor')
        require(owner == previous and previous in participants and next_owner in participants,
                'ANIMATION_HANDOFF_CHAIN', 'Ownership change does not continue the current participant chain.', stage='animation3d')
        require(prop.get('socket') == previous_anchor and
                participants[previous].get('grip_anchor') == previous_anchor and
                participants[next_owner].get('grip_anchor') == next_anchor,
                'ANIMATION_HANDOFF_SOCKET', 'Ownership change references a mismatched participant grip anchor.', stage='animation3d')
        source, target = rigs[previous], rigs[next_owner]
        source_pose = _motion_pose(source, motions[previous], change['frame'], fps)
        target_pose = _motion_pose(target, motions[next_owner], change['frame'], fps)
        source_hand = socket_world(source, source_pose, previous_anchor)
        target_hand = socket_world(target, target_pose, next_anchor)
        position_error = float(np.linalg.norm(source_hand[:3, 3] - target_hand[:3, 3]))
        orientation_error = _orientation_error(source_hand, target_hand)
        good = (position_error <= interaction['position_tolerance_m'] and
                orientation_error <= interaction['orientation_tolerance_rad'])
        if not good:
            diagnostic = dict(code='ANIMATION_HANDOFF_GRIP', frame=change['frame'],
                              position_error_m=position_error, orientation_error_rad=orientation_error)
            if interaction['failure_policy'] == 'error':
                raise RigError(diagnostic['code'], 'Handoff grip exceeds positional or angular tolerance.',
                               stage='animation3d', expected=dict(position_m=interaction['position_tolerance_m'],
                                                                  orientation_rad=interaction['orientation_tolerance_rad']),
                               observed=dict(position_m=position_error, orientation_rad=orientation_error))
            result.update(status='flagged', review_required=True)
            result['errors'].append(diagnostic)
            break
        prop = transfer_prop(source, source_pose, target, target_pose, prop, next_anchor,
                             tolerance=interaction['position_tolerance_m'])
        owner = next_owner
        world = decompose(prop_world(target, target_pose, prop))
        result['transfers'].append(dict(frame=change['frame'], previous_owner=previous,
                                        next_owner=owner, world_transform=world))
    final_pose = _motion_pose(rigs[owner], motions[owner], frame, fps)
    final_world = decompose(prop_world(rigs[owner], final_pose, prop))
    result.update(prop=prop, owner=owner, world_transform=final_world)
    result['world_transform'] = {key: value.tolist() if hasattr(value, 'tolist') else value
                                 for key, value in result['world_transform'].items()}
    for transfer in result['transfers']:
        transfer['world_transform'] = {key: value.tolist() if hasattr(value, 'tolist') else value
                                       for key, value in transfer['world_transform'].items()}
    return result
