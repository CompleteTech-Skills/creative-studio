"""Bounded fixed-step anchored chain simulation using NumPy.

The rest segments are world-space vectors, held fixed as the root translates.
Each bend limit is a cone about its corresponding world-space rest vector, not
an authored rig constraint. No root rotation, collision or clip output is implied.
"""
import math
from collections.abc import Sequence

import numpy as np

MAX_SEGMENTS = 64
MAX_FRAMES = 10000
MAX_WORK = 2_000_000  # segment updates, including substeps
LENGTH_RTOL = 1e-10
ANGLE_ATOL_RAD = 1e-10


def _number(value, name, low, high):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'invalid {name}') from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'invalid {name}')
    return value


def _vectors(value, name, limit=None):
    # Inspect dimensions before conversion or elementwise operations: even a
    # tiny broadcast view can describe an enormous array.
    def vector_shape(item):
        if isinstance(item, np.ndarray):
            return item.shape == (3,)
        return (isinstance(item, Sequence) and not isinstance(item, (str, bytes))
                and len(item) == 3 and all(np.isscalar(x) for x in item))

    if isinstance(value, np.ndarray):
        valid = (value.shape == (3,) if limit is None else
                 value.ndim == 2 and value.shape[1:] == (3,)
                 and 1 <= value.shape[0] <= limit)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        valid = (vector_shape(value) if limit is None else
                 1 <= len(value) <= limit and all(vector_shape(row) for row in value))
    else:
        valid = False
    if not valid:
        raise ValueError(f'invalid {name} shape')
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'invalid {name}') from exc
    if not np.isfinite(result).all() or np.any(np.abs(result) > 1e6):
        raise ValueError(f'invalid {name}')
    return result


def _endpoint(parent, offset, length):
    child = parent + offset
    represented = child - parent
    actual = math.hypot(*represented)
    if abs(actual - length) > LENGTH_RTOL * length:
        raise ValueError('insufficient world position precision for segment length')
    # Unit chord distance is 2*sin(error/2), accurate even for tiny angles.
    if math.dist(represented / actual, offset / math.hypot(*offset)) > 2 * math.sin(ANGLE_ATOL_RAD / 2):
        raise ValueError('insufficient world position precision for segment direction')
    return child


def solve_chain(root_positions, rest_segments, *, fps, substeps, stiffness,
                drag, damping, max_angle_rad, gravity):
    """Return (frames, segments+1, 3) world positions, including the root.

    Roots are linearly interpolated between equally spaced samples. Initially
    the chain is at rest with zero velocity. Stiffness is acceleration per unit
    displacement (s^-2); drag and damping are velocity decay rates (s^-1).
    Gravity is world acceleration. Projection enforces lengths and each cone at
    every substep. A ValueError is raised if float64 world positions change
    the initial or projected length by more than 1e-10 relative or the intended
    direction by more than 1e-10 radians. Inputs bound work and arithmetic.
    """
    roots = _vectors(root_positions, 'root positions', MAX_FRAMES)
    rest = _vectors(rest_segments, 'rest segments', MAX_SEGMENTS)
    lengths = np.linalg.norm(rest, axis=1)
    if np.any(lengths < 1e-6) or np.any(lengths > 1e6):
        raise ValueError('invalid rest segment length')
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or not 1 <= substeps <= 128:
        raise ValueError('invalid substeps')
    substeps = int(substeps)
    if (len(roots) - 1) * len(rest) * substeps > MAX_WORK:
        raise ValueError('integration work limit exceeded')
    fps = _number(fps, 'fps', 1, 1000)
    stiffness = _number(stiffness, 'stiffness', 0, 100000)
    drag = _number(drag, 'drag', 0, 1000)
    damping = _number(damping, 'damping', 0, 1000)
    angle = _number(max_angle_rad, 'max_angle_rad', 0, math.pi)
    gravity = _vectors(gravity, 'gravity')
    dt = 1.0 / (fps * substeps)
    if stiffness * dt * dt > 1:
        raise ValueError('stiffness exceeds the fixed-step stability bound')
    directions = rest / lengths[:, None]
    positions = np.empty((len(rest) + 1, 3), dtype=np.float64)
    positions[0] = roots[0]
    for i, segment in enumerate(rest):
        positions[i + 1] = _endpoint(positions[i], segment, lengths[i])
    previous = positions.copy()
    output = np.empty((len(roots), len(rest) + 1, 3), dtype=np.float64)
    output[0] = positions
    decay = math.exp(-(drag + damping) * dt)
    cosine, sine = math.cos(angle), math.sin(angle)
    # Reprojecting the initial pose can turn roundoff into Verlet velocity.
    at_rest = not gravity.any()
    for frame in range(1, len(roots)):
        if at_rest and np.array_equal(roots[frame], roots[0]):
            output[frame] = positions
            continue
        at_rest = False
        for step in range(1, substeps + 1):
            root = (roots[frame] if step == substeps else
                    roots[frame - 1] + (roots[frame] - roots[frame - 1]) * (step / substeps))
            old = positions.copy()
            predicted = positions.copy()
            predicted[0] = root
            predicted[1:] += (positions[1:] - previous[1:]) * decay + (
                gravity + stiffness * (positions[:-1] + rest - positions[1:])) * dt * dt
            for i, direction in enumerate(directions):
                if angle == 0.:
                    predicted[i + 1] = _endpoint(predicted[i], rest[i], lengths[i])
                    continue
                delta = predicted[i + 1] - predicted[i]
                scale = np.max(np.abs(delta))
                if scale:
                    unit = delta / scale
                    unit /= math.hypot(*unit)
                else:
                    unit = direction
                # The dot alone rounds to +/-1 for small deviations.
                normal = np.cross(direction, unit)
                bend = math.atan2(math.hypot(*normal), np.dot(direction, unit))
                if bend > angle:
                    # Keep the bend plane even for very narrow cones.
                    tangent = np.cross(normal, direction)
                    if not tangent.any():
                        axis = np.eye(3)[np.argmin(np.abs(direction))]
                        tangent = axis - np.dot(axis, direction) * direction
                    # A subnormal norm can lose most of its precision.
                    tangent /= np.max(np.abs(tangent))
                    unit = cosine * direction + sine * (tangent / math.hypot(*tangent))
                predicted[i + 1] = _endpoint(predicted[i], lengths[i] * unit, lengths[i])
            positions = predicted
            previous = old
        output[frame] = positions
    return output
