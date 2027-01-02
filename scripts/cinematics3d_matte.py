"""Bounded image-space cleanup for fractional cinematic coverage mattes.

Mattes are nonempty rectangular rows of finite coverage values in [0, 1].
Spatial neighborhoods replicate the nearest image edge. Operations run in
their supplied order, and return a detached matte suitable for alpha-over.
"""
from collections import deque
from math import isfinite

from rig_errors import require

MAX_PIXELS = 1_000_000
MAX_RADIUS = 4096


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _snapshot(matte, max_pixels, name='Matte'):
    require(isinstance(matte, (list, tuple)) and matte and
            isinstance(matte[0], (list, tuple)) and matte[0],
            'CINEMATICS_MATTE_DIMENSIONS', 'Expected a nonempty matte.')
    height, width = len(matte), len(matte[0])
    require(height * width <= max_pixels, 'CINEMATICS_LIMIT',
            'Matte exceeds pixel budget.')
    result = []
    for row in matte:
        require(isinstance(row, (list, tuple)) and len(row) == width,
                'CINEMATICS_MATTE_DIMENSIONS', 'Matte rows must be rectangular.')
        copied = []
        for value in row:
            require(_number(value) and 0 <= value <= 1,
                    'CINEMATICS_MATTE_DATA', name + ' coverage must be finite and in [0, 1].')
            copied.append(float(value))
        result.append(copied)
    return result


def _preflight(operations, height, width, max_pixels):
    require(isinstance(operations, (list, tuple)), 'CINEMATICS_MATTE_OPERATION',
            'Operations must be an ordered list.')
    checked = []
    for operation in operations:
        require(isinstance(operation, dict) and
                operation.get('type') in ('erode', 'dilate', 'feather', 'invert', 'holdout'),
                'CINEMATICS_MATTE_OPERATION', 'Unknown matte operation.')
        kind = operation['type']
        if kind in ('erode', 'dilate', 'feather'):
            require(set(operation) == {'type', 'radius'} and
                    type(operation.get('radius')) is int and
                    0 <= operation['radius'] <= MAX_RADIUS,
                    'CINEMATICS_MATTE_RADIUS', 'Spatial operations require a bounded integer radius.')
            checked.append((kind, operation['radius'], None))
        elif kind == 'holdout':
            require(set(operation) == {'type', 'mask'}, 'CINEMATICS_MATTE_OPERATION',
                    'Holdout requires a matching mask.')
            holdout = _snapshot(operation['mask'], max_pixels, 'Holdout')
            require(len(holdout) == height and len(holdout[0]) == width,
                    'CINEMATICS_MATTE_DIMENSIONS', 'Holdout dimensions must match matte.')
            checked.append((kind, 0, holdout))
        else:
            require(set(operation) == {'type'}, 'CINEMATICS_MATTE_OPERATION',
                    'Invert takes no parameters.')
            checked.append((kind, 0, None))
    # The pixel budget also bounds each operation's linear-time work.
    require(height * width * max(1, len(checked)) <= max_pixels * 16,
            'CINEMATICS_LIMIT', 'Matte operation work exceeds budget.')
    return checked


def _window_pass(values, radius, mode):
    """Sliding extrema/mean with replicated edges and O(n) work."""
    count = len(values)
    if radius == 0:
        return list(values)
    if mode == 'mean':
        prefix = [0.0]
        for value in values:
            prefix.append(prefix[-1] + value)
        result = []
        for i in range(count):
            low, high = max(0, i - radius), min(count - 1, i + radius)
            total = prefix[high + 1] - prefix[low]
            total += max(0, radius - i) * values[0]
            total += max(0, i + radius - count + 1) * values[-1]
            result.append(min(1.0, max(0.0, total / (2 * radius + 1))))
        return result
    # No radius can expose more than the whole line for extrema.
    radius = min(radius, count - 1)
    if radius == 0:
        return list(values)
    # Extend by endpoint replication, then use a monotone deque over windows.
    extended = [values[0]] * radius + list(values) + [values[-1]] * radius
    queue, output = deque(), []
    for i, value in enumerate(extended):
        while queue and queue[0] <= i - (2 * radius + 1):
            queue.popleft()
        while queue and ((extended[queue[-1]] >= value) if mode == 'min'
                         else (extended[queue[-1]] <= value)):
            queue.pop()
        queue.append(i)
        if i >= 2 * radius:
            output.append(extended[queue[0]])
    return output


def _filter(image, radius, mode):
    horizontal = [_window_pass(row, radius, mode) for row in image]
    height, width = len(image), len(image[0])
    result = [[0.0] * width for _ in range(height)]
    for x in range(width):
        column = _window_pass([horizontal[y][x] for y in range(height)], radius, mode)
        for y, value in enumerate(column):
            result[y][x] = value
    return result


def clean_matte(matte, operations, *, max_pixels=MAX_PIXELS):
    """Apply ordered coverage cleanup and return new nested rows.

    Erode/dilate use square-neighborhood min/max filters. Feather uses a
    uniform square box blur (separable mean). Radius zero is spatial identity.
    Invert maps c to 1-c. Holdout multiplies c by 1-h for the provided mask.
    """
    require(type(max_pixels) is int and max_pixels > 0,
            'CINEMATICS_LIMIT', 'Pixel budget must be a positive integer.')
    result = _snapshot(matte, max_pixels)
    checked = _preflight(operations, len(result), len(result[0]), max_pixels)
    for kind, radius, holdout in checked:
        if kind == 'erode':
            result = _filter(result, radius, 'min')
        elif kind == 'dilate':
            result = _filter(result, radius, 'max')
        elif kind == 'feather':
            result = _filter(result, radius, 'mean')
        elif kind == 'invert':
            result = [[1.0 - value for value in row] for row in result]
        else:
            result = [[value * (1.0 - holdout[y][x]) for x, value in enumerate(row)]
                      for y, row in enumerate(result)]
    return result
