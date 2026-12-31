"""Bounded image-source paths for a rectangular acoustic room.

This module contains only geometry and timing calculations. It does not read a
room schema, synthesize a late tail, filter air or walls, or write audio.
"""

import itertools
import math
import numbers
import operator

import numpy as np


_WALLS = tuple((axis, side, f'{"xyz"[axis]}_{side}')
               for axis in range(3) for side in ('min', 'max'))


def _is_real(value):
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.timedelta64))


def _vector(value, name, *, positive=False):
    message = f'{name} must be three finite real numbers'
    try:
        # Preserve individual scalar types in mixed sequences until validated.
        values = np.asarray(value, dtype=None if isinstance(value, np.ndarray) else object)
        if values.shape != (3,) or not all(_is_real(v) for v in values):
            raise ValueError(message)
        result = values.astype(np.float64, copy=False)
    except (TypeError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(result).all():
        raise ValueError(message)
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


def _integer_geometry(*vectors):
    """Express all binary64 inputs exactly in the same units."""
    ratios = [[value.as_integer_ratio() for value in vector] for vector in vectors]
    # Every denominator is a power of two, so the largest covers them all.
    scale = max(d for vector in ratios for _, d in vector)
    return scale, [tuple(n * (scale // d) for n, d in vector) for vector in ratios]


def _wall_plane(cell, side, extent):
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


def _unit_direction(delta):
    # A subnormal length can lose most of its precision before division.
    scaled = delta / np.max(np.abs(delta))
    return scaled / math.hypot(*scaled)


def _path_for_sequence(dimensions, start, end, sequence, sound_speed, *, scale, from_source):
    """Unfold a sequence and return it only when every hit is visible."""
    image = list(end)
    cells = [0, 0, 0]
    transitions = []
    for axis, side, _ in sequence:
        cell = cells[axis]
        plane = _wall_plane(cell, side, dimensions[axis])
        transitions.append((axis, side, plane - start[axis]))
        cells[axis] = _step_cell(cell, side)
        remaining = end[axis] if side == 'min' else dimensions[axis] - end[axis]
        image[axis] = plane + remaining if cells[axis] > cell else plane - remaining

    hits = []
    previous_num, previous_den = 0, 1
    current_cells = [0, 0, 0]
    for axis, side, offset in transitions:
        # Compare exact crossing ratios. Only a true tie is an edge hit.
        total = image[axis] - start[axis]
        if total < 0:
            offset, total = -offset, -total
        if not 0 < offset < total or offset * previous_den <= previous_num * total:
            return None
        previous_num, previous_den = offset, total

        # Weight both endpoints before dividing so even a tiny last segment
        # contributes to the hit. Fold and check bounds before rounding.
        remaining = total - offset
        hit = []
        for a, extent in enumerate(dimensions):
            point = remaining * start[a] + offset * image[a]
            folded = _fold_coordinate(point, current_cells[a], total * extent)
            if not 0 <= folded <= total * extent:
                return None
            hit.append(folded / (total * scale))
        hits.append(tuple(hit))
        current_cells[axis] = _step_cell(current_cells[axis], side)

    try:
        delta = np.array([(image[a] - start[a]) / scale for a in range(3)])
    except OverflowError:
        return None
    length = math.hypot(*delta)
    if not math.isfinite(length) or length <= 0:
        return None
    direction = _unit_direction(delta)
    if from_source:
        # Look back from the listener's image. Folding an odd number of
        # reflections on an axis cancels the reversal of that component.
        for axis, cell in enumerate(cells):
            if cell % 2 == 0:
                direction[axis] *= -1
    else:
        hits.reverse()
        sequence = sequence[::-1]
    return {
        'order': len(sequence),
        'walls': tuple(item[2] for item in sequence),
        'hits': tuple(hits),
        'arrival_direction': tuple(float(v) for v in direction),
        'length': length,
        'time': length / sound_speed,
    }


def trace_paths(dimensions, source, listener, sound_speed=343.0, max_order=5):
    """Return direct and visible specular paths through ``max_order`` bounces.

    ``dimensions``, ``source`` and ``listener`` each contain three real numbers
    in meters. ``sound_speed`` is a positive real scalar in meters per second.
    Results are dictionaries ordered by bounce count and then by the fixed
    wall order ``x_min, x_max, y_min, y_max, z_min, z_max``. A path's ``walls``
    and ``hits`` are in source-to-listener order. The arrival direction points
    from the listener toward the last hit or the direct source. Corner hits
    are omitted because a corner does not identify one reflecting face.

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
    if not _is_real(sound_speed):
        raise ValueError('sound_speed must be a real scalar')
    try:
        sound_speed = float(sound_speed)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('sound_speed must be positive and finite') from exc
    if not math.isfinite(sound_speed) or sound_speed <= 0:
        raise ValueError('sound_speed must be positive and finite')
    max_order = _order(max_order)

    direct_delta = source - listener
    direct_length = math.hypot(*direct_delta)
    if direct_length == 0:
        raise ValueError('source and listener must be distinct')
    paths = [{
        'order': 0,
        'walls': (),
        'hits': (),
        'arrival_direction': tuple(float(v) for v in _unit_direction(direct_delta)),
        'length': direct_length,
        'time': direct_length / sound_speed,
    }]
    # Use the same unfolded segment in both directions.
    from_source = tuple(source) < tuple(listener)
    start, end = (source, listener) if from_source else (listener, source)
    scale, (dimensions, start, end) = _integer_geometry(dimensions, start, end)
    for order in range(1, max_order + 1):
        for sequence in itertools.product(_WALLS, repeat=order):
            # Keep the existing listener-to-source enumeration order.
            if from_source:
                sequence = sequence[::-1]
            path = _path_for_sequence(dimensions, start, end, sequence, sound_speed,
                                      scale=scale, from_source=from_source)
            if path is not None:
                paths.append(path)
    return paths
