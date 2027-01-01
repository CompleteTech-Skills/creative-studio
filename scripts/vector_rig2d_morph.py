"""Interpolate topology-matched vector-rig shape keys in SVG coordinates."""
from __future__ import annotations

from copy import deepcopy
import math

from rig_errors import RigError
from vector_rig2d_contracts import LIMITS, RIG, validate_contract


def _fail(message):
    raise RigError('VECTOR_MORPH', message, stage='vector-rig2d-morph')


def _mix(a, b, t):
    return [x + (y - x) * t for x, y in zip(a, b)]


def _align_smooth(vertex):
    """Keep a smooth vertex's handles collinear and on opposite sides."""
    px, py = vertex['point']
    ix, iy = vertex['handle_in']
    ox, oy = vertex['handle_out']
    out = (ox - px, oy - py)
    in_length = math.hypot(ix - px, iy - py)
    out_length = math.hypot(*out)
    if in_length == 0 or out_length == 0:
        _fail('Interpolated smooth vertices need two nonzero tangent handles.')
    scale = in_length / out_length
    vertex['handle_in'] = [px - out[0] * scale, py - out[1] * scale]


def _ease(weight, easing):
    if easing == 'linear':
        return weight
    if easing == 'cubic':
        # Symmetric cubic ease-in-out with zero velocity at either endpoint.
        return weight * weight * (3 - 2 * weight)
    _fail("Easing must be 'linear' or 'cubic'.")


def _lerp_point(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _split(curve, t):
    a, b, c, d = curve
    ab, bc, cd = _lerp_point(a, b, t), _lerp_point(b, c, t), _lerp_point(c, d, t)
    abc, bcd = _lerp_point(ab, bc, t), _lerp_point(bc, cd, t)
    middle = _lerp_point(abc, bcd, t)
    return (a, ab, abc, middle), (middle, bcd, cd, d)


def _curve_length(curve, tolerance=1e-7, depth=18):
    """Estimate cubic length with a bounded chord/control-polygon error."""
    a, b, c, d = curve
    chord = math.dist(a, d)
    polygon = math.dist(a, b) + math.dist(b, c) + math.dist(c, d)
    if depth == 0 or polygon - chord <= tolerance:
        return (polygon + chord) * .5
    left, right = _split(curve, .5)
    return _curve_length(left, tolerance * .5, depth - 1) + _curve_length(right, tolerance * .5, depth - 1)


def _curves(subpath):
    vertices = subpath['vertices']
    count = len(vertices) if subpath['closed'] else len(vertices) - 1
    return [(vertices[i]['point'], vertices[i]['handle_out'],
             vertices[(i + 1) % len(vertices)]['handle_in'], vertices[(i + 1) % len(vertices)]['point'])
            for i in range(count)]


def _lengths_and_breaks(curves):
    lengths = [_curve_length(curve) for curve in curves]
    total = sum(lengths)
    if total <= 1e-12:
        # A wholly degenerate path still gets deterministic, corresponding slots.
        return lengths, [i / len(curves) for i in range(len(curves) + 1)]
    values, distance = [0.0], 0.0
    for length in lengths[:-1]:
        distance += length
        values.append(distance / total)
    values.append(1.0)
    return lengths, values


def _locate(curves, lengths, fraction, side='right'):
    total = sum(lengths)
    if fraction <= 0:
        if total > 1e-12 and side == 'right':
            return next(i for i, length in enumerate(lengths) if length > 0), 0.0
        return 0, 0.0
    if fraction >= 1:
        if total > 1e-12 and side == 'left':
            return next(i for i in range(len(lengths) - 1, -1, -1) if lengths[i] > 0), 1.0
        return len(curves) - 1, 1.0
    if total <= 1e-12:
        for index in range(len(curves)):
            boundary = (index + 1) / len(curves)
            if fraction < boundary or (fraction == boundary and side == 'left'):
                return index, min(1.0, max(0.0, fraction * len(curves) - index))
    distance, target = 0.0, fraction * total
    for index, length in enumerate(lengths):
        boundary = distance + length
        boundary_fraction = boundary / total
        is_boundary = fraction == boundary_fraction
        if (fraction < boundary_fraction) or (is_boundary and side == 'left') or index == len(lengths) - 1:
            if length == 0:
                return index, 0.0
            if is_boundary:
                return index, 1.0
            wanted = min(length, max(0.0, target - distance))
            if wanted <= 0:
                return index, 0.0
            if wanted >= length:
                return index, 1.0
            low, high = 0.0, 1.0
            for _ in range(28):
                middle = (low + high) * .5
                measured = _curve_length(_split(curves[index], middle)[0], tolerance=2e-6)
                if measured < wanted:
                    low = middle
                else:
                    high = middle
            return index, (low + high) * .5
        distance += length
    return len(curves) - 1, 1.0


def _subcurve(curve, start, end):
    if start <= 0 and end >= 1:
        return curve
    left, _ = _split(curve, end)
    if start <= 0:
        return left
    _, piece = _split(left, start / end if end else 0)
    return piece


def _resample(subpath, breaks):
    curves = _curves(subpath)
    if not curves:
        return deepcopy(subpath)
    lengths, original_breaks = _lengths_and_breaks(curves)
    pieces = []
    for start, end in zip(breaks, breaks[1:]):
        i0, t0 = _locate(curves, lengths, start, 'right')
        i1, t1 = _locate(curves, lengths, end, 'left')
        if i0 == i1 and t1 >= t0:
            pieces.append(_subcurve(curves[i0], t0, t1))
        else:
            _fail('Resampling interval crosses an original curve boundary.')
    vertices = []
    for index, piece in enumerate(pieces):
        if index == 0:
            vertices.append({'mode': 'smooth', 'point': list(piece[0]), 'handle_in': list(piece[0]),
                             'handle_out': list(piece[1])})
        else:
            vertices[-1]['handle_out'] = list(piece[1])
        vertices.append({'mode': 'smooth', 'point': list(piece[3]), 'handle_in': list(piece[2]),
                         'handle_out': list(piece[3])})
    for index, fraction in enumerate(breaks):
        boundary = next((i for i, value in enumerate(original_breaks)
                         if value == fraction), None)
        if boundary is not None:
            vertex_index = (boundary % len(subpath['vertices']) if subpath['closed']
                            else min(boundary, len(subpath['vertices']) - 1))
            output_index = 0 if subpath['closed'] and index == len(breaks) - 1 else index
            vertices[output_index]['mode'] = subpath['vertices'][vertex_index]['mode']
    if subpath['closed']:
        vertices[0]['handle_in'] = list(pieces[-1][2])
        vertices.pop()
    for vertex in vertices:
        if vertex['handle_in'] == vertex['point'] or vertex['handle_out'] == vertex['point']:
            vertex['mode'] = 'corner'
    return {'closed': subpath['closed'], 'vertices': vertices}


def _align_subpaths(source, target):
    source_curves, target_curves = _curves(source), _curves(target)
    _, source_breaks = _lengths_and_breaks(source_curves)
    _, target_breaks = _lengths_and_breaks(target_curves)
    ordered = sorted(source_breaks + target_breaks)
    breaks = []
    for value in ordered:
        if not breaks or value != breaks[-1]:
            breaks.append(value)
    breaks[0], breaks[-1] = 0.0, 1.0
    if len(breaks) - 1 > LIMITS['vertices']:
        _fail('Resampled shape-key topology exceeds the vertex budget.')
    return _resample(source, breaks), _resample(target, breaks)


def interpolate_shape_key(rig, shape_key_id, weight, easing='linear'):
    """Return an independent rig copy with a single shape key applied.

    Weight is in [0, 1]. ``cubic`` means symmetric smoothstep, not the
    clip's handle-defined ``cubic-bezier`` easing.
    Unequal vertex counts are aligned by arc-length subdivision. The output
    keeps original path IDs, paint, and bone data for ``evaluate_outlines``.
    """
    validate_contract(rig)
    if rig['kind'] != RIG:
        _fail('Expected a vector puppet rig.')
    if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 <= weight <= 1:
        _fail('Shape-key weight must be a finite number from 0 to 1.')
    t = _ease(weight, easing)
    key = next((item for item in rig['shape_keys'] if item['id'] == shape_key_id), None)
    if key is None:
        _fail('Shape key ID does not exist in the rig.')
    result = deepcopy(rig)
    paths = {path['id']: path for path in result['paths']}
    for target in key['targets']:
        path = paths.get(target['path'])
        if path is None:
            _fail('Shape-key target path does not exist in the original rig.')
        source_outline, target_outline = path['outline'], target['outline']
        if len(source_outline) != len(target_outline):
            _fail('Shape-key outlines have incompatible subpath counts.')
        blended = []
        for source_sub, target_sub in zip(source_outline, target_outline):
            if source_sub['closed'] != target_sub['closed']:
                _fail('Shape-key subpaths must agree on closed flags.')
            if len(source_sub['vertices']) != len(target_sub['vertices']):
                source_sub, target_sub = _align_subpaths(source_sub, target_sub)
            vertices = []
            for source_vertex, target_vertex in zip(source_sub['vertices'], target_sub['vertices']):
                if t == 0:
                    mode = source_vertex['mode']
                elif t == 1:
                    mode = target_vertex['mode']
                else:
                    mode = ('corner' if 'corner' in (source_vertex['mode'], target_vertex['mode']) else 'smooth')
                vertex = {'mode': mode}
                for name in ('point', 'handle_in', 'handle_out'):
                    vertex[name] = _mix(source_vertex[name], target_vertex[name], t)
                if source_vertex['mode'] == target_vertex['mode'] == 'smooth' and t not in (0, 1):
                    _align_smooth(vertex)
                vertices.append(vertex)
            blended.append({'closed': source_sub['closed'], 'vertices': vertices})
        path['outline'] = blended
    validate_contract(result)
    return result

