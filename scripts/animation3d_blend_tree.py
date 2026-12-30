"""Stateless numerical sampling for explicit Animation3D blend trees.

Coordinates and clip references are supplied by the caller. Results carry
normalized influences and each clip's local time for a shared cycle phase.
"""
from __future__ import annotations

import math

from rig_errors import RigError, require

MAX_BLEND_SAMPLES = 256
_EPS = 1e-12


def _number(value, label):
    require(type(value) in (int, float) and math.isfinite(value),
            'ANIMATION_BLEND_INPUT', f'{label} must be a finite number.')
    value = float(value)
    require(abs(value) <= 1e9, 'ANIMATION_BLEND_INPUT', f'{label} exceeds the numeric bound.')
    return value


def _phase(value):
    value = _number(value, 'Shared phase')
    require(0 <= value < 1, 'ANIMATION_BLEND_PHASE', 'Shared phase must be in [0,1).')
    return value


def _children(children, dimensions):
    require(isinstance(children, (list, tuple)) and 1 <= len(children) <= MAX_BLEND_SAMPLES,
            'ANIMATION_BLEND_LIMIT', f'Blend trees need 1..{MAX_BLEND_SAMPLES} samples.')
    result, refs = [], set()
    for child in children:
        require(isinstance(child, dict) and set(child) == {'clip', 'coordinate', 'cycle_duration'},
                'ANIMATION_BLEND_CHILD', 'Each child needs exactly clip, coordinate and cycle_duration.')
        clip = child['clip']
        require(isinstance(clip, str) and clip and clip not in refs,
                'ANIMATION_BLEND_DUPLICATE', 'Clip references must be nonempty and unique.')
        refs.add(clip)
        duration = _number(child['cycle_duration'], 'Cycle duration')
        require(duration > 0, 'ANIMATION_BLEND_DURATION', 'Cycle duration must be positive.')
        coord = child['coordinate']
        if dimensions == 1:
            coord = _number(coord, 'Speed sample')
            require(coord >= 0, 'ANIMATION_BLEND_COORDINATE', 'Speed samples must be nonnegative.')
        else:
            require(isinstance(coord, (list, tuple)) and len(coord) == 2,
                    'ANIMATION_BLEND_COORDINATE', 'Direction samples must be 2D coordinates.')
            coord = tuple(_number(x, 'Direction component') for x in coord)
        result.append((clip, coord, duration))
    return result


def _result(weighted, phase):
    total = math.fsum(weight for _, weight, _ in weighted)
    require(math.isfinite(total) and total > 0, 'ANIMATION_BLEND_NUMERICAL', 'Blend weights are not normalizable.')
    normalized = [(clip, max(0.0, weight / total), duration) for clip, weight, duration in weighted if weight > 1e-10 * total]
    # Normalize once more to make the public weights sum to one despite rounding.
    norm = math.fsum(weight for _, weight, _ in normalized)
    return [dict(clip=clip, influence=weight / norm, local_time=phase * duration)
            for clip, weight, duration in normalized]


def blend_speed(children, speed, phase=0.0):
    """Sample sorted speed knots by linear interpolation, clamping at ends.

    ``children`` contains unique ``clip`` references, ``speed`` coordinates,
    and positive ``cycle_duration`` values. Local times are ``phase * duration``.
    """
    samples = _children(children, 1)
    query, phase = _number(speed, 'Query speed'), _phase(phase)
    require(query >= 0, 'ANIMATION_BLEND_COORDINATE', 'Query speed must be nonnegative.')
    ordered = sorted(samples, key=lambda sample: sample[1])
    require(all(a[1] < b[1] for a, b in zip(ordered, ordered[1:])),
            'ANIMATION_BLEND_DUPLICATE', 'Speed sample coordinates must be distinct.')
    if query <= ordered[0][1]:
        return _result([(ordered[0][0], 1.0, ordered[0][2])], phase)
    if query >= ordered[-1][1]:
        return _result([(ordered[-1][0], 1.0, ordered[-1][2])], phase)
    for left, right in zip(ordered, ordered[1:]):
        if left[1] <= query <= right[1]:
            t = (query - left[1]) / (right[1] - left[1])
            return _result([(left[0], 1 - t, left[2]), (right[0], t, right[2])], phase)
    raise AssertionError('speed interval search failed')


def _cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _barycentric(point, a, b, c):
    area = _cross(a, b, c)
    return (_cross(b, c, point) / area,
            _cross(c, a, point) / area,
            _cross(a, b, point) / area)


def _nearest_segment(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    denominator = dx * dx + dy * dy
    t = min(1.0, max(0.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / denominator))
    q = (a[0] + t * dx, a[1] + t * dy)
    return q, (1 - t, t), (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2


def _proper_cross(a, b, c, d):
    ab_c, ab_d = _cross(a, b, c), _cross(a, b, d)
    cd_a, cd_b = _cross(c, d, a), _cross(c, d, b)
    return ab_c * ab_d < -_EPS and cd_a * cd_b < -_EPS


def blend_direction(children, triangles, direction, phase=0.0):
    """Sample a triangular direction layout with linear barycentric weights.

    Each triangle is a triple of child clip references. Outside the triangulated
    boundary, the query is projected to the nearest boundary edge; ties follow
    input triangle order and then edge order. Shared edges yield identical
    weights from either adjacent triangle.
    """
    samples = _children(children, 2)
    coordinates = [sample[1] for sample in samples]
    require(len(set(coordinates)) == len(coordinates), 'ANIMATION_BLEND_DUPLICATE',
            'Direction sample coordinates must be distinct.')
    phase = _phase(phase)
    require(isinstance(direction, (list, tuple)) and len(direction) == 2,
            'ANIMATION_BLEND_COORDINATE', 'Query direction must be a 2D coordinate.')
    point = tuple(_number(x, 'Query direction component') for x in direction)
    require(isinstance(triangles, (list, tuple)) and 1 <= len(triangles) <= MAX_BLEND_SAMPLES * 2,
            'ANIMATION_BLEND_LAYOUT', 'Triangle layout is empty or exceeds its bound.')
    by_clip = {clip: (coord, duration) for clip, coord, duration in samples}
    parsed, seen, edge_counts = [], set(), {}
    for triangle in triangles:
        require(isinstance(triangle, (list, tuple)) and len(triangle) == 3 and
                all(isinstance(ref, str) and ref in by_clip for ref in triangle),
                'ANIMATION_BLEND_LAYOUT', 'Each triangle must reference three supplied clips.')
        canonical = tuple(sorted(triangle))
        require(len(set(triangle)) == 3 and canonical not in seen,
                'ANIMATION_BLEND_DUPLICATE', 'Triangles must have three distinct clips and no duplicate face.')
        seen.add(canonical)
        coords = tuple(by_clip[ref][0] for ref in triangle)
        area = _cross(*coords)
        require(abs(area) > _EPS, 'ANIMATION_BLEND_DEGENERATE', 'Triangle layout contains a degenerate face.')
        parsed.append((triangle, coords))
        for i in range(3):
            edge = tuple(sorted((triangle[i], triangle[(i + 1) % 3])))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
            require(edge_counts[edge] <= 2, 'ANIMATION_BLEND_LAYOUT', 'A layout edge cannot belong to more than two triangles.')
    for index, (refs_a, coords_a) in enumerate(parsed):
        for refs_b, coords_b in parsed[index + 1:]:
            for i in range(3):
                a0, a1 = i, (i + 1) % 3
                for j in range(3):
                    b0, b1 = j, (j + 1) % 3
                    if set((refs_a[a0], refs_a[a1])) & set((refs_b[b0], refs_b[b1])):
                        continue
                    require(not _proper_cross(coords_a[a0], coords_a[a1], coords_b[b0], coords_b[b1]),
                            'ANIMATION_BLEND_LAYOUT', 'Triangle layout edges cross ambiguously.')
            contained_a = any(min(_barycentric(vertex, *coords_b)) > _EPS for vertex in coords_a)
            contained_b = any(min(_barycentric(vertex, *coords_a)) > _EPS for vertex in coords_b)
            require(not contained_a and not contained_b, 'ANIMATION_BLEND_LAYOUT',
                    'Triangle layout faces overlap ambiguously.')
    for refs, coords in parsed:
        weights = _barycentric(point, *coords)
        if min(weights) >= -_EPS:
            weights = tuple(max(0.0, w) for w in weights)
            return _result([(ref, w, by_clip[ref][1]) for ref, w in zip(refs, weights)], phase)
    nearest = None
    for refs, coords in parsed:
        for index in range(3):
            next_index = (index + 1) % 3
            edge = tuple(sorted((refs[index], refs[next_index])))
            if edge_counts[edge] != 1:
                continue
            projected, edge_weights, distance = _nearest_segment(point, coords[index], coords[next_index])
            candidate = (distance, projected, refs, index, next_index, edge_weights)
            if nearest is None or distance < nearest[0] - _EPS:
                nearest = candidate
    require(nearest is not None, 'ANIMATION_BLEND_LAYOUT', 'Triangle layout has no projectable boundary.')
    _, _, refs, first, second, weights = nearest
    return _result([(refs[first], weights[0], by_clip[refs[first]][1]),
                    (refs[second], weights[1], by_clip[refs[second]][1])], phase)


def sample_translation(samples, influences):
    """Blend sampled joint translations using a blend tree result.

    ``samples`` is a sequence of ``{clip, translations}`` records where each
    translation maps a joint name to a finite 3-vector. Every influencing clip
    must provide the same joint set. Returns a fresh joint-to-vector mapping.
    """
    require(isinstance(samples, (list, tuple)) and 1 <= len(samples) <= MAX_BLEND_SAMPLES,
            'ANIMATION_BLEND_LIMIT', f'Translation samples need 1..{MAX_BLEND_SAMPLES} clips.')
    require(isinstance(influences, (list, tuple)) and 1 <= len(influences) <= MAX_BLEND_SAMPLES,
            'ANIMATION_BLEND_LIMIT', f'Influences need 1..{MAX_BLEND_SAMPLES} clips.')
    by_clip = {}
    for sample in samples:
        require(isinstance(sample, dict) and set(sample) == {'clip', 'translations'} and
                isinstance(sample['clip'], str) and sample['clip'] not in by_clip and
                isinstance(sample['translations'], dict) and sample['translations'],
                'ANIMATION_BLEND_SAMPLE', 'Translation samples need unique clips and nonempty joint maps.')
        parsed = {}
        for joint, value in sample['translations'].items():
            require(isinstance(joint, str) and joint and isinstance(value, (list, tuple)) and len(value) == 3,
                    'ANIMATION_BLEND_SAMPLE', 'Each joint translation must be a named 3-vector.')
            parsed[joint] = tuple(_number(component, 'Joint translation') for component in value)
        by_clip[sample['clip']] = parsed
    total = math.fsum(_number(item.get('influence'), 'Influence') for item in influences
                      if isinstance(item, dict))
    require(len(influences) > 0 and all(isinstance(item, dict) and set(item) ==
            {'clip', 'influence', 'local_time'} for item in influences),
            'ANIMATION_BLEND_SAMPLE', 'Influences must be blend tree result records.')
    require(abs(total - 1.0) <= 1e-9, 'ANIMATION_BLEND_SAMPLE', 'Influences must sum to one.')
    refs = [item['clip'] for item in influences]
    require(len(set(refs)) == len(refs) and all(ref in by_clip for ref in refs),
            'ANIMATION_BLEND_SAMPLE', 'Every influence must reference one supplied clip sample.')
    joints = set(by_clip[refs[0]])
    require(all(set(by_clip[ref]) == joints for ref in refs),
            'ANIMATION_BLEND_SAMPLE', 'Influencing clips must sample the same joint set.')
    result = {}
    for joint in sorted(joints):
        result[joint] = [math.fsum(item['influence'] * by_clip[item['clip']][joint][axis]
                                  for item in influences) for axis in range(3)]
    return result
