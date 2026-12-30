"""Recover rigid-body release velocities from carried world transforms.

Inputs are canonical world meters, seconds and XYZW quaternions. This module
only computes the initial state; it does not transfer ownership or simulate.
"""
from fractions import Fraction
import math


def _vector(value, length, name):
    try:
        result = tuple(float(component) for component in value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must contain {length} finite values') from None
    if len(result) != length or not all(math.isfinite(x) for x in result):
        raise ValueError(f'{name} must contain {length} finite values')
    return result


def _quaternion(value, name):
    q = _vector(value, 4, name)
    norm = math.sqrt(sum(x*x for x in q))
    if norm <= 1e-15:
        raise ValueError(f'{name} must be a nonzero quaternion')
    return tuple(x / norm for x in q)


def _multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx,
            aw*bz + ax*by - ay*bx + az*bw,
            aw*bw - ax*bx - ay*by - az*bz)


def _rotate(q, vector):
    rotated = _multiply(_multiply(q, (*vector, 0.0)),
                        (-q[0], -q[1], -q[2], q[3]))
    return rotated[:3]


def estimate_release(samples, *, center_of_mass_offset=(0.0, 0.0, 0.0),
                     mass=None, center_impulse=(0.0, 0.0, 0.0), scale=1.0):
    """Return release pose and finite-difference COM velocities.

    Samples are mappings with exact ``time``, world grip ``position`` and XYZW
    ``rotation``, and local ``attachment_offset`` from prop origin to grip.
    The attachment and COM offsets are multiplied by validated uniform scale.
    At least two strictly increasing samples are required. A center impulse,
    when nonzero, adds impulse / mass to the recovered center velocity.
    """
    history = tuple(samples)
    if len(history) < 2:
        raise ValueError('at least two carried samples are required')
    try:
        scale = float(scale)
    except (TypeError, ValueError):
        raise ValueError('scale must be positive and finite') from None
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('scale must be positive and finite')
    com_offset = _vector(center_of_mass_offset, 3, 'center_of_mass_offset')
    impulse = _vector(center_impulse, 3, 'center_impulse')

    times, poses = [], []
    for index, sample in enumerate(history):
        try:
            timestamp = Fraction(sample['time'])
            grip_position = _vector(sample['position'], 3, 'position')
            grip_rotation = _quaternion(sample['rotation'], 'rotation')
            attachment = _vector(sample.get('attachment_offset', (0, 0, 0)), 3,
                                 'attachment_offset')
        except (KeyError, TypeError, ZeroDivisionError, ValueError) as error:
            raise ValueError(f'invalid sample {index}: {error}') from None
        times.append(timestamp)
        offset = _rotate(grip_rotation, tuple(scale*x for x in attachment))
        body_position = tuple(grip_position[i] - offset[i] for i in range(3))
        poses.append((body_position, grip_rotation))
    if any(right <= left for left, right in zip(times, times[1:])):
        raise ValueError('sample times must be strictly increasing')

    dt = float(times[-1] - times[-2])
    before_position, before_rotation = poses[-2]
    release_position, release_rotation = poses[-1]
    before_offset = _rotate(before_rotation, tuple(scale*x for x in com_offset))
    release_offset = _rotate(release_rotation, tuple(scale*x for x in com_offset))
    before_com = tuple(before_position[i] + before_offset[i] for i in range(3))
    release_com = tuple(release_position[i] + release_offset[i] for i in range(3))
    linear_velocity = [(release_com[i] - before_com[i]) / dt for i in range(3)]

    # Sign continuity makes the relative rotation shortest-arc. A half turn
    # has no unique shortest axis, so fail instead of selecting one arbitrarily.
    dot = sum(before_rotation[i] * release_rotation[i] for i in range(4))
    if dot < 0:
        release_for_delta = tuple(-x for x in release_rotation)
        dot = -dot
    else:
        release_for_delta = release_rotation
    if dot <= 1e-10:
        raise ValueError('ambiguous half-turn between release samples')
    conjugate = (-before_rotation[0], -before_rotation[1],
                 -before_rotation[2], before_rotation[3])
    delta = _quaternion(_multiply(release_for_delta, conjugate), 'relative rotation')
    vector_norm = math.sqrt(sum(x*x for x in delta[:3]))
    if vector_norm <= 1e-14:
        angular_velocity = (0.0, 0.0, 0.0)
    else:
        angle = 2 * math.atan2(vector_norm, max(-1.0, min(1.0, delta[3])))
        angular_velocity = tuple(delta[i] / vector_norm * angle / dt for i in range(3))

    nonzero_impulse = any(impulse)
    if mass is None:
        if nonzero_impulse:
            raise ValueError('nonzero center impulse requires positive finite mass')
        validated_mass = None
    else:
        try:
            validated_mass = float(mass)
        except (TypeError, ValueError):
            raise ValueError('mass must be positive and finite') from None
        if not math.isfinite(validated_mass) or validated_mass <= 0:
            raise ValueError('mass must be positive and finite')
    if nonzero_impulse:
        linear_velocity = [linear_velocity[i] + impulse[i] / validated_mass
                           for i in range(3)]

    # Return a stable representative of the unchanged final rotation.
    if release_rotation[3] < 0:
        release_rotation = tuple(-x for x in release_rotation)
    return {
        'release_position': tuple(release_position),
        'release_rotation': tuple(release_rotation),
        'linear_velocity': tuple(linear_velocity),
        'angular_velocity': tuple(angular_velocity),
        'sample_times': list(times),
        'sample_count': len(history),
        'center_impulse': tuple(impulse),
        'mass': validated_mass,
    }
