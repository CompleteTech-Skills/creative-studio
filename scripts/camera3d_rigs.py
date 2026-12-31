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
