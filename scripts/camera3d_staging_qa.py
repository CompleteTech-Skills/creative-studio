"""Read-only staging diagnostics for evaluated Camera3D and Scene3D samples.

The caller resolves every position and obstacle bound in canonical world-space
meters. This module checks finite camera-to-subject sight segments and dialogue
camera sides; it never loads or edits a scene.
"""
from collections.abc import Mapping
import math


def _vector(value, label):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) for v in value)):
        raise ValueError(f'{label} must be three finite world coordinates')
    return [float(v) for v in value]


def _bounds(value, label):
    if not isinstance(value, Mapping) or set(value) != {'minimum', 'maximum'}:
        raise ValueError(f'{label} must contain minimum and maximum world bounds')
    low, high = _vector(value['minimum'], f'{label} minimum'), _vector(value['maximum'], f'{label} maximum')
    if any(a > b for a, b in zip(low, high)):
        raise ValueError(f'{label} bounds are inverted')
    return {'minimum': low, 'maximum': high}


def _obstacles(value):
    if not isinstance(value, Mapping):
        raise ValueError('obstacles must map explicit IDs to world bounds')
    result = {}
    for identifier, bound in value.items():
        if not isinstance(identifier, str) or not identifier:
            raise ValueError('obstacle IDs must be nonempty strings')
        result[identifier] = _bounds(bound, f'obstacle {identifier!r}')
    return result


def scene_shot(evaluated, *, subject_id, obstacles, subject_world=None, actors=None,
               dialogue_pair=None):
    """Package one evaluated sample with explicitly resolved world positions.

    ``evaluated`` uses the Camera3D evaluated contract's ``time`` and
    ``world_matrix`` fields. When ``subject_world`` is omitted, the position is
    read from ``evaluated['nodes'][subject_id]['world_matrix']``. Frame identity
    is copied exactly, including ticks. ``actors`` and ``dialogue_pair`` are
    optional dialogue-axis inputs.
    """
    if not isinstance(evaluated, Mapping):
        raise ValueError('evaluated sample must be a mapping')
    time = evaluated.get('time')
    if not isinstance(time, Mapping) or 'frame' not in time or 'subframe_ticks' not in time:
        raise ValueError('evaluated sample must carry exact frame and subframe_ticks')
    matrix = evaluated.get('world_matrix')
    if (not isinstance(matrix, (list, tuple)) or len(matrix) != 4
            or any(not isinstance(row, (list, tuple)) or len(row) != 4 for row in matrix)):
        raise ValueError('evaluated world_matrix must be 4 by 4')
    camera = _vector([matrix[i][3] for i in range(3)], 'camera world position')
    if not isinstance(subject_id, str) or not subject_id:
        raise ValueError('subject ID must be a nonempty string')
    if subject_world is None:
        nodes = evaluated.get('nodes')
        node = nodes.get(subject_id) if isinstance(nodes, Mapping) else None
        if isinstance(node, Mapping) and 'world_position' in node:
            subject_world = node['world_position']
        elif isinstance(node, Mapping) and 'world_matrix' in node:
            subject_matrix = node['world_matrix']
            if (not isinstance(subject_matrix, (list, tuple)) or len(subject_matrix) != 4
                    or any(not isinstance(row, (list, tuple)) or len(row) != 4
                           for row in subject_matrix)):
                raise ValueError('evaluated subject world_matrix must be 4 by 4')
            subject_world = [subject_matrix[i][3] for i in range(3)]
        else:
            raise ValueError('evaluated sample must provide the subject world position')
    subjects = {subject_id: _vector(subject_world, 'subject world position')}
    obstacle_map = _obstacles(obstacles)

    if actors is None:
        actors = {}
    if not isinstance(actors, Mapping):
        raise ValueError('actors must map IDs to world positions')
    actor_positions = {}
    for identifier, position in actors.items():
        if not isinstance(identifier, str) or not identifier:
            raise ValueError('actor IDs must be nonempty strings')
        actor_positions[identifier] = _vector(position, f'actor {identifier!r} world position')
    if dialogue_pair is not None:
        if (not isinstance(dialogue_pair, (list, tuple)) or len(dialogue_pair) != 2
                or any(not isinstance(item, str) or not item for item in dialogue_pair)
                or dialogue_pair[0] == dialogue_pair[1]
                or any(item not in actor_positions for item in dialogue_pair)):
            raise ValueError('dialogue_pair must name two distinct supplied actor IDs in order')
        dialogue_pair = tuple(dialogue_pair)
    return {'time': dict(time), 'camera_world': camera, 'subjects': subjects,
            'obstacles': obstacle_map, 'actors': actor_positions,
            'dialogue_pair': dialogue_pair}


def _segment_box_distance_sq(start, end, box):
    """Exact segment/AABB distance by minimizing each piecewise quadratic."""
    low, high = box['minimum'], box['maximum']
    delta = [b - a for a, b in zip(start, end)]
    cuts = {0.0, 1.0}
    for axis in range(3):
        if delta[axis] != 0:
            for bound in (low[axis], high[axis]):
                t = (bound - start[axis]) / delta[axis]
                if 0 < t < 1:
                    cuts.add(t)
    ordered = sorted(cuts)
    best = math.inf
    best_t = 1.0
    for left, right in zip(ordered, ordered[1:]):
        mid = (left + right) * 0.5
        aa, bb = 0.0, 0.0
        for axis in range(3):
            point = start[axis] + mid * delta[axis]
            if point < low[axis]:
                offset = start[axis] - low[axis]
            elif point > high[axis]:
                offset = start[axis] - high[axis]
            else:
                continue
            aa += delta[axis] * delta[axis]
            bb += delta[axis] * offset
        t = left if aa == 0 else min(right, max(left, -bb / aa))
        distance = 0.0
        for axis in range(3):
            point = start[axis] + t * delta[axis]
            gap = max(low[axis] - point, 0.0, point - high[axis])
            distance += gap * gap
        if distance < best:
            best, best_t = distance, t
    # A zero-length segment has no open interval.
    if len(ordered) == 1:
        point = start
        best = sum(max(low[i] - point[i], 0.0, point[i] - high[i]) ** 2 for i in range(3))
        best_t = 0.0
    return best, best_t


def _blocked(camera, subject, obstacles, radius):
    hits = []
    for identifier, bounds in obstacles.items():
        distance_sq, t = _segment_box_distance_sq(camera, subject, bounds)
        # The subject itself is the terminal endpoint: boxes only touched at
        # exactly t=1 lie beyond the tested sight segment.
        if t < 1.0 and distance_sq <= radius * radius:
            hits.append(identifier)
    return sorted(hits)


def _nudge(camera, subject, obstacles, radius, distance, directions, accept=None):
    if distance == 0:
        return None
    for scale in range(1, 101):
        for dx, dy, dz in directions:
            offset = [distance * scale * dx, distance * scale * dy,
                      distance * scale * dz]
            candidate = [camera[i] + offset[i] for i in range(3)]
            if (not _blocked(candidate, subject, obstacles, radius)
                    and (accept is None or accept(candidate))):
                return offset
    return None


def _cross(a, b, point):
    # XZ is the horizontal plane in canonical Y-up coordinates.
    ux, uz = b[0] - a[0], b[2] - a[2]
    vx, vz = point[0] - a[0], point[2] - a[2]
    return ux * vz - uz * vx, math.hypot(ux, uz), math.hypot(vx, vz)


def _axis_side(shot, pair):
    a, b = (shot['actors'][identifier] for identifier in pair)
    signed, axis_len, offset_len = _cross(a, b, shot['camera_world'])
    if axis_len <= 1e-12:
        return None, 'coincident-actors'
    if abs(signed) <= 1e-12 * max(1.0, axis_len * offset_len):
        return None, 'on-axis'
    return (1 if signed > 0 else -1), None


def check_staging(shots, *, sight_radius_m=0.0, nudge_m=0.1):
    """Return occlusion and dialogue-axis diagnostics without mutating inputs."""
    if (isinstance(sight_radius_m, bool) or not isinstance(sight_radius_m, (int, float))
            or not math.isfinite(sight_radius_m) or sight_radius_m < 0):
        raise ValueError('sight_radius_m must be finite and nonnegative')
    if (isinstance(nudge_m, bool) or not isinstance(nudge_m, (int, float))
            or not math.isfinite(nudge_m) or nudge_m < 0):
        raise ValueError('nudge_m must be finite and nonnegative')
    if not isinstance(shots, (list, tuple)):
        raise ValueError('shots must be an ordered list of scene_shot records')
    findings = []
    directions = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                length = math.sqrt(dx * dx + dy * dy + dz * dz)
                directions.append((dx / length, dy / length, dz / length))
    for shot in shots:
        if not isinstance(shot, Mapping):
            raise ValueError('each shot must be a scene_shot record')
        blocked = _blocked(shot['camera_world'], shot['subjects'][next(iter(shot['subjects']))],
                          shot['obstacles'], float(sight_radius_m))
        if blocked:
            subject = shot['subjects'][next(iter(shot['subjects']))]
            offset = _nudge(shot['camera_world'], subject, shot['obstacles'], float(sight_radius_m),
                            float(nudge_m), directions)
            finding = {'code': 'CAM_OCCLUDED', 'frame': dict(shot['time']), 'objects': blocked}
            if offset is not None:
                finding['nudge_m'] = offset
            findings.append(finding)

    previous = None
    for shot in shots:
        pair = shot.get('dialogue_pair')
        if pair is None:
            previous = None
            continue
        side, reason = _axis_side(shot, pair)
        if reason:
            findings.append({'code': 'CAM_AXIS_UNDEFINED', 'frame': dict(shot['time']),
                             'objects': list(pair), 'reason': reason})
            previous = None
            continue
        if previous is not None and previous[0] == pair and previous[1] != side:
            prior_shot, prior_side = previous[2], previous[1]
            a, b = (shot['actors'][identifier] for identifier in pair)
            axis_len = math.hypot(b[0] - a[0], b[2] - a[2])
            # Signed left/right perpendicular in XZ, oriented to the earlier cut.
            direction = (-(b[2] - a[2]) / axis_len * prior_side, 0.0,
                         (b[0] - a[0]) / axis_len * prior_side)
            subject = shot['subjects'][next(iter(shot['subjects']))]
            offset = _nudge(shot['camera_world'], subject, shot['obstacles'], float(sight_radius_m),
                            float(nudge_m), (direction,
                                             (-direction[0], 0.0, -direction[2])),
                            accept=lambda candidate: _axis_side(
                                {**shot, 'camera_world': candidate}, pair)[0] == prior_side)
            finding = {'code': 'CAM_AXIS_CROSS', 'frame': dict(shot['time']),
                       'objects': list(pair)}
            if offset is not None:
                finding['nudge_m'] = offset
            findings.append(finding)
        previous = (pair, side, shot)
    return findings
