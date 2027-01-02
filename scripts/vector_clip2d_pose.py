"""Sample transform tracks from a validated vector puppet clip."""
from __future__ import annotations

import math

from animation3d_time import TICKS_PER_FRAME, frame_position
from rig_errors import require
from vector_clip2d_contracts import PROPERTIES, frame_ticks, validate_against_rig


def _fail(code, message, asset):
    require(False, 'VECTOR_CLIP2D_POSE_' + code, message, asset=asset, stage='vector-clip2d-pose')


def _bezier(out_handle, in_handle, amount):
    """Invert the Bezier time coordinate, then evaluate its value coordinate."""
    lo, hi = 0.0, 1.0
    for _ in range(64):
        u = (lo + hi) * .5
        one = 1.0 - u
        x = 3 * one * one * u * out_handle['time'] + 3 * one * u * u * in_handle['time'] + u ** 3
        if x < amount:
            lo = u
        else:
            hi = u
    u = (lo + hi) * .5
    one = 1.0 - u
    return 3 * one * one * u * out_handle['value'] + 3 * one * u * u * in_handle['value'] + u ** 3


def _mix(start, end, amount):
    if isinstance(start, list):
        return [_mix(x, y, amount) for x, y in zip(start, end)]
    return start + (end - start) * amount


def evaluate_pose(rig, clip, frame):
    """Return every bone's translation, rotation and scale at a frame.

    Fractional frame values are quantized with the same tick clock used by the
    clip validator. Properties without tracks retain their contract defaults.
    """
    validate_against_rig(clip, rig)
    try:
        if isinstance(frame, dict):
            position = frame_position(frame)
            tick = position * TICKS_PER_FRAME
        else:
            require(type(frame) in (int, float) and math.isfinite(frame),
                    'VECTOR_CLIP2D_POSE_FRAME', 'Frame must be finite and within the clip duration.',
                    stage='vector-clip2d-pose', asset='/frame')
            tick = frame_ticks(frame)
        require(0 <= tick <= clip['duration_frames'] * TICKS_PER_FRAME,
                'VECTOR_CLIP2D_POSE_FRAME', 'Frame must be finite and within the clip duration.',
                stage='vector-clip2d-pose', asset='/frame')
    except (OverflowError, TypeError, ValueError):
        _fail('FRAME', 'Frame must be finite and within the clip duration.', '/frame')
    poses = {bone['id']: {name: list(rule['rest']) if isinstance(rule['rest'], list) else rule['rest']
                          for name, rule in PROPERTIES.items() if name in ('translation', 'rotation', 'scale')}
             for bone in rig['bones']}
    for ti, track in enumerate(clip['tracks']):
        prop = track['property']
        where = f'/tracks/{ti}'
        if prop not in ('translation', 'rotation', 'scale'):
            _fail('UNSUPPORTED_PROPERTY', f'The transform-only sampler does not support {prop} tracks.', where + '/property')
        keys = track['keyframes']
        key_ticks = [frame_ticks(key['frame']) for key in keys]
        if tick < key_ticks[0]:
            value = keys[0]['value']
        elif tick >= key_ticks[-1]:
            value = keys[-1]['value']
        else:
            index = next(i for i in range(len(keys) - 1) if key_ticks[i] <= tick < key_ticks[i + 1])
            first, second = keys[index], keys[index + 1]
            if tick == key_ticks[index]:
                value = first['value']
            else:
                amount = float(tick - key_ticks[index]) / (key_ticks[index + 1] - key_ticks[index])
                if first['easing'] == 'hold':
                    amount = 0.0
                elif first['easing'] == 'cubic-bezier':
                    amount = _bezier(first['handle_out'], first['handle_in'], amount)
                value = _mix(first['value'], second['value'], amount)
        poses[track['target']][prop] = list(value) if isinstance(value, list) else value
    return poses


sample_pose = evaluate_pose
