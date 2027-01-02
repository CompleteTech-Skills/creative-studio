"""Bounded image-source paths for a rectangular acoustic room.

This module contains only geometry and timing calculations. It does not read a
room schema, synthesize a late tail, filter air or walls, or write audio.
"""

import itertools
import math
import operator

import numpy as np


_WALLS = tuple((axis, side, f'{"xyz"[axis]}_{side}')
               for axis in range(3) for side in ('min', 'max'))
_GEOMETRY_TOLERANCE = 1e-10


def _vector(value, name, *, positive=False):
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be three finite numbers') from exc
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f'{name} must be three finite numbers')
    if positive and np.any(result <= 0):
        raise ValueError('dimensions must be strictly positive')
    return result


def _order(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('max_order must be an integer from 1 through 5')
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError('max_order must be an integer from 1 through 5') from exc
    if not 1 <= result <= 5:
        raise ValueError('max_order must be an integer from 1 through 5')
    return result


def _wall_plane(cell, axis, side, extent):
    """Return this physical wall's plane in the current unfolded cell."""
    if (cell % 2 == 0) == (side == 'min'):
        return cell * extent
    return (cell + 1) * extent


def _step_cell(cell, side):
    positive = (side == 'max') == (cell % 2 == 0)
    return cell + (1 if positive else -1)


def _fold_coordinate(value, cell, extent):
    if cell % 2 == 0:
        return value - cell * extent
    return (cell + 1) * extent - value


def _path_for_sequence(dimensions, source, listener, sequence, sound_speed):
    """Unfold a sequence and return it only when every hit is visible."""
    image = source.copy()
    cells = [0, 0, 0]
    transitions = []
    for axis, side, label in sequence:
        plane = _wall_plane(cells[axis], axis, side, dimensions[axis])
        image[axis] = 2.0 * plane - image[axis]
        transitions.append((axis, side, label, plane))
        cells[axis] = _step_cell(cells[axis], side)

    delta = image - listener
    length = float(np.linalg.norm(delta))
    if not math.isfinite(length) or length <= 0:
        return None

    # The candidate sequence is listener-to-source in the unfolded tiling.
    # Folding the ray back to the room reverses it into physical path order.
    hits = []
    previous_t = 0.0
    current_cells = [0, 0, 0]
    for axis, side, label, _ in transitions:
        plane = _wall_plane(current_cells[axis], axis, side, dimensions[axis])
        denominator = delta[axis]
        if abs(denominator) <= np.finfo(np.float64).tiny:
            return None
        t = float((plane - listener[axis]) / denominator)
        if not (previous_t + _GEOMETRY_TOLERANCE < t < 1.0 - _GEOMETRY_TOLERANCE):
            return None
        point = listener + t * delta
        # A simultaneous crossing of another room plane is an ambiguous corner
        # hit. Excluding it keeps the wall sequence deterministic.
        for other in range(3):
            if other == axis:
                continue
            scaled = point[other] / dimensions[other]
            if abs(scaled - round(scaled)) <= _GEOMETRY_TOLERANCE:
                return None
        folded = np.array([_fold_coordinate(point[a], current_cells[a], dimensions[a])
                           for a in range(3)], dtype=np.float64)
        folded[axis] = 0.0 if side == 'min' else dimensions[axis]
        if np.any(folded < -_GEOMETRY_TOLERANCE) or np.any(
                folded > dimensions + _GEOMETRY_TOLERANCE):
            return None
        hits.append(tuple(float(v) for v in folded))
        current_cells[axis] = _step_cell(current_cells[axis], side)
        previous_t = t

    # Hits accumulated listener-to-source; expose source-to-listener order.
    hits.reverse()
    direction = (listener - image) / length
    return {
        'order': len(sequence),
        'walls': tuple(item[2] for item in reversed(sequence)),
        'hits': tuple(hits),
        'arrival_direction': tuple(float(v) for v in direction),
        'length': length,
        'time': length / sound_speed,
    }


def trace_paths(dimensions, source, listener, sound_speed=343.0, max_order=5):
    """Return direct and visible specular paths through ``max_order`` bounces.

    ``dimensions``, ``source`` and ``listener`` are three values in meters.
    Results are dictionaries ordered by bounce count and then by the fixed
    wall order ``x_min, x_max, y_min, y_max, z_min, z_max``. A path's ``walls``
    and ``hits`` are in source-to-listener order. Corner hits are omitted
    because a corner does not identify one unambiguous reflecting face.

    Enumeration is capped at order five (9,330 candidate wall sequences).
    Invalid geometry or a nonpositive/nonfinite sound speed raises ``ValueError``.
    """
    dimensions = _vector(dimensions, 'dimensions', positive=True)
    source = _vector(source, 'source')
    listener = _vector(listener, 'listener')
    if np.any(source <= 0) or np.any(source >= dimensions):
        raise ValueError('source must be strictly inside the room')
    if np.any(listener <= 0) or np.any(listener >= dimensions):
        raise ValueError('listener must be strictly inside the room')
    try:
        sound_speed = float(sound_speed)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('sound_speed must be positive and finite') from exc
    if not math.isfinite(sound_speed) or sound_speed <= 0:
        raise ValueError('sound_speed must be positive and finite')
    max_order = _order(max_order)

    direct_delta = listener - source
    direct_length = float(np.linalg.norm(direct_delta))
    paths = [{
        'order': 0,
        'walls': (),
        'hits': (),
        'arrival_direction': tuple(float(v) for v in (
            direct_delta / direct_length if direct_length else np.zeros(3))),
        'length': direct_length,
        'time': direct_length / sound_speed,
    }]
    for order in range(1, max_order + 1):
        for sequence in itertools.product(_WALLS, repeat=order):
            path = _path_for_sequence(dimensions, source, listener, sequence, sound_speed)
            if path is not None:
                paths.append(path)
    return paths

