"""Pure camera rig helpers for sampled 3D animation."""
from __future__ import annotations

import math

import animation3d_time
import camera3d_math
import rig_math


MAX_SAMPLES = 4096


def _vector(value, name):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) for x in value)):
        raise ValueError(f'camera3d {name} must be a finite 3-vector')
    return [float(x) for x in value]


def steadicam_follow(samples, fps, damping, camera_offset=(0.0, 0.0, 0.0),
                     initial_position=None):
    """Follow sampled world-space subject positions with a critically damped rig.

    ``damping`` is the positive natural angular frequency in radians per
    second. The first position is initialized at the subject plus the world
    space camera offset (or at ``initial_position`` when supplied). Samples
    carry exact animation clock times and return the standard camera3d sample
    shape. Each interval holds the preceding sample's subject position, so a
    new position first affects following intervals. Camera local -Z points at
    the subject and +Y is the up direction.
    """
    if (isinstance(damping, bool) or not isinstance(damping, (int, float))
            or not math.isfinite(damping) or damping <= 0):
        raise ValueError('camera3d damping must be finite and positive')
    omega = float(damping)
    offset = _vector(camera_offset, 'camera offset')
    if not isinstance(samples, (list, tuple)) or not 1 <= len(samples) <= MAX_SAMPLES:
        raise ValueError(f'camera3d follow requires 1..{MAX_SAMPLES} samples')

    times, targets = [], []
    for sample in samples:
        if not isinstance(sample, dict) or not {'time', 'translation'} <= set(sample):
            raise ValueError('camera3d follow samples require time and translation')
        times.append(animation3d_time.seconds(sample['time'], fps))
        targets.append(_vector(sample['translation'], 'subject position'))
    if any(right <= left for left, right in zip(times, times[1:])):
        raise ValueError('camera3d follow sample times must increase strictly')

    position = (_vector(initial_position, 'initial position') if initial_position is not None
                else [targets[0][i] + offset[i] for i in range(3)])
    velocity = [0.0, 0.0, 0.0]
    previous_rotation = [0.0, 0.0, 0.0, 1.0]
    result = []
    for index, (sample, target) in enumerate(zip(samples, targets)):
        if index:
            dt = float(times[index] - times[index - 1])
            previous_target = targets[index - 1]
            destination = [previous_target[i] + offset[i] for i in range(3)]
            decay = math.exp(-omega * dt)
            for axis in range(3):
                error = position[axis] - destination[axis]
                combined = velocity[axis] + omega * error
                position[axis] = destination[axis] + (error + combined * dt) * decay
                velocity[axis] = (velocity[axis] - omega * combined * dt) * decay

        delta = [target[i] - position[i] for i in range(3)]
        if math.sqrt(sum(component * component for component in delta)) > rig_math.EPS:
            rotation = camera3d_math.look_at(position, target)
            if sum(a * b for a, b in zip(rotation, previous_rotation)) < 0:
                rotation = [-component for component in rotation]
            previous_rotation = [float(component) for component in rotation]
        result.append({'time': dict(sample['time']),
                       'translation': [float(component) for component in position],
                       'rotation': list(previous_rotation)})
    return result


def _scalar_track(track, name, fps, expected_times):
    if not isinstance(track, (list, tuple)) or len(track) != len(expected_times):
        raise ValueError(f'camera3d jib {name} track must match pedestal track')
    values = []
    for sample, expected in zip(track, expected_times):
        if not isinstance(sample, dict) or 'time' not in sample:
            raise ValueError(f'camera3d jib {name} samples require time')
        time = animation3d_time.seconds(sample['time'], fps)
        if time != expected:
            raise ValueError(f'camera3d jib {name} track times must match pedestal track')
        value = sample.get('value')
        if value is None:
            translation = _vector(sample.get('translation'), f'{name} track value')
            value = translation[0]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ValueError(f'camera3d jib {name} values must be finite numbers')
        values.append(float(value))
    return values


def jib_crane(pedestal_track, fps, arm_length, yaw_track=None,
              boom_pitch_track=None, head_pan_track=None, head_tilt_track=None,
              aim_track=None):
    """Evaluate a fixed-length jib from synchronized physical parameter tracks.

    Pedestal samples use the Steadicam sample shape (``time``, ``translation``,
    ``rotation``); the translation is the pivot in canonical meters. Scalar
    tracks use samples with matching ``time`` and either a finite ``value`` or
    a value in ``translation[0]``. Angles are radians. The boom extends along
    local +Z, with yaw about world Y and pitch about the yawed local -X axis.
    Optional ``aim_track`` translations are world-space targets. A coincident
    target holds the preceding orientation; a vertical target uses world Z as
    the fallback up axis, which gives a deterministic roll-free frame.
    """
    if (isinstance(arm_length, bool) or not isinstance(arm_length, (int, float))
            or not math.isfinite(arm_length) or arm_length <= 0):
        raise ValueError('camera3d jib arm length must be finite and positive')
    if not isinstance(pedestal_track, (list, tuple)) or not 1 <= len(pedestal_track) <= MAX_SAMPLES:
        raise ValueError(f'camera3d jib requires 1..{MAX_SAMPLES} pedestal samples')
    times, pivots = [], []
    for sample in pedestal_track:
        if not isinstance(sample, dict) or not {'time', 'translation'} <= set(sample):
            raise ValueError('camera3d jib pedestal samples require time and translation')
        times.append(animation3d_time.seconds(sample['time'], fps))
        pivots.append(_vector(sample['translation'], 'pedestal position'))
    if any(right <= left for left, right in zip(times, times[1:])):
        raise ValueError('camera3d jib pedestal times must increase strictly')

    count = len(times)
    defaults = lambda: [{'time': s['time'], 'value': 0.0} for s in pedestal_track]
    yaw = _scalar_track(yaw_track if yaw_track is not None else defaults(), 'yaw', fps, times)
    pitch = _scalar_track(boom_pitch_track if boom_pitch_track is not None else defaults(), 'boom pitch', fps, times)
    pan = _scalar_track(head_pan_track if head_pan_track is not None else defaults(), 'head pan', fps, times)
    tilt = _scalar_track(head_tilt_track if head_tilt_track is not None else defaults(), 'head tilt', fps, times)
    if aim_track is not None:
        if not isinstance(aim_track, (list, tuple)) or len(aim_track) != count:
            raise ValueError('camera3d jib aim track must match pedestal track')
        aims = []
        for sample, expected in zip(aim_track, times):
            if not isinstance(sample, dict) or 'time' not in sample or 'translation' not in sample:
                raise ValueError('camera3d jib aim samples require time and translation')
            if animation3d_time.seconds(sample['time'], fps) != expected:
                raise ValueError('camera3d jib aim track times must match pedestal track')
            aims.append(_vector(sample['translation'], 'aim target'))

    result, previous_rotation = [], [0.0, 0.0, 0.0, 1.0]
    for index, sample in enumerate(pedestal_track):
        yaw_q = rig_math.axis_angle([0, 1, 0], yaw[index])
        pitch_q = rig_math.axis_angle([-1, 0, 0], pitch[index])
        boom_q = rig_math.qmul(yaw_q, pitch_q)
        arm = rig_math.qmatrix(boom_q) @ [0.0, 0.0, float(arm_length)]
        position = [pivots[index][axis] + float(arm[axis]) for axis in range(3)]
        if aim_track is None:
            pan_q = rig_math.axis_angle([0, 1, 0], pan[index])
            tilt_q = rig_math.axis_angle([1, 0, 0], tilt[index])
            rotation = rig_math.quaternion(rig_math.qmul(boom_q, rig_math.qmul(pan_q, tilt_q)))
        else:
            delta = [aims[index][axis] - position[axis] for axis in range(3)]
            if math.sqrt(sum(component * component for component in delta)) <= rig_math.EPS:
                rotation = previous_rotation
            else:
                up = [0.0, 1.0, 0.0]
                direction = rig_math.unit(delta)
                if abs(float(direction[1])) >= 1.0 - 1e-8:
                    up = [0.0, 0.0, 1.0]
                rotation = camera3d_math.look_at(position, aims[index], up=up)
        if sum(a * b for a, b in zip(rotation, previous_rotation)) < 0:
            rotation = [-component for component in rotation]
        previous_rotation = [float(component) for component in rotation]
        result.append({'time': dict(sample['time']), 'translation': position,
                       'rotation': previous_rotation[:]})
    return result
