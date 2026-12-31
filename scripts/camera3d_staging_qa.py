"""Read-only staging diagnostics for evaluated Camera3D and Scene3D samples.

The caller resolves positions, obstacle bounds and optional mesh vertices in world
meters. This module checks finite camera-to-subject sight segments and dialogue
camera sides; it never loads or edits a scene.
"""
from collections.abc import Mapping
import math

if __package__:
    from . import camera3d_staging_mesh as staging_mesh
else:
    import camera3d_staging_mesh as staging_mesh

_NUDGE_STEPS = 100
_FAN_POINTS = 8


def _bounds(value, label):
    if not isinstance(value, Mapping) or set(value) not in (
            {'minimum', 'maximum'}, {'minimum', 'maximum', 'mesh'}):
        raise ValueError(f'{label} must contain minimum and maximum world bounds')
    low = staging_mesh.world_vector(value['minimum'], f'{label} minimum')
    high = staging_mesh.world_vector(value['maximum'], f'{label} maximum')
    if any(a > b for a, b in zip(low, high)):
        raise ValueError(f'{label} bounds are inverted')
    bounds = {'minimum': low, 'maximum': high}
    if 'mesh' in value:
        bounds['mesh'] = staging_mesh.validated_mesh(value['mesh'], bounds, label)
    return bounds


def _obstacles(value):
    result = {}
    for identifier, bound in value.items():
        if not isinstance(identifier, str) or not identifier:
            raise ValueError('obstacle IDs must be nonempty strings')
        result[identifier] = _bounds(bound, f'obstacle {identifier!r}')
    return result


def scene_shot(evaluated, *, subject_id, obstacles, subject_world=None, actors=None,
               dialogue_pair=None, subject_radius_m=None, camera_projection=None):
    """Package one evaluated sample with explicitly resolved world positions.

    ``evaluated`` uses the Camera3D evaluated contract's ``time`` and
    ``world_matrix`` fields. When ``subject_world`` is omitted, the position is
    read from ``evaluated['nodes'][subject_id]['world_matrix']``. Frame identity
    is copied exactly, including ticks. ``actors`` and ``dialogue_pair`` are
    optional dialogue-axis inputs. Each obstacle supplies minimum and maximum
    bounds and may include a mesh of world vertices and triangle index triples.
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
    camera = staging_mesh.world_vector([matrix[i][3] for i in range(3)], 'camera world position')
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
    subjects = {subject_id: staging_mesh.world_vector(subject_world, 'subject world position')}
    staging_mesh.MeshBudget().reserve(obstacles, 0)
    obstacle_map = _obstacles(obstacles)

    if actors is None:
        actors = {}
    if not isinstance(actors, Mapping):
        raise ValueError('actors must map IDs to world positions')
    actor_positions = {}
    for identifier, position in actors.items():
        if not isinstance(identifier, str) or not identifier:
            raise ValueError('actor IDs must be nonempty strings')
        actor_positions[identifier] = staging_mesh.world_vector(position, f'actor {identifier!r} world position')
    if dialogue_pair is not None:
        if (not isinstance(dialogue_pair, (list, tuple)) or len(dialogue_pair) != 2
                or any(not isinstance(item, str) or not item for item in dialogue_pair)
                or dialogue_pair[0] == dialogue_pair[1]
                or any(item not in actor_positions for item in dialogue_pair)):
            raise ValueError('dialogue_pair must name two distinct supplied actor IDs in order')
        dialogue_pair = tuple(dialogue_pair)
    if subject_radius_m is not None:
        subject_radius_m = _radius(subject_radius_m)
    if camera_projection is not None and not isinstance(camera_projection, Mapping):
        raise ValueError('camera_projection must be a mapping')
    result = {'time': dict(time), 'camera_world': camera, 'subjects': subjects,
            'obstacles': obstacle_map, 'actors': actor_positions,
            'dialogue_pair': dialogue_pair}
    if subject_radius_m is not None:
        result['subject_radius_m'] = subject_radius_m
    if camera_projection is not None:
        result['camera_projection'] = dict(camera_projection)
    result['camera_world_matrix'] = [[float(value) for value in row] for row in matrix]
    return result


def _radius(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise ValueError('subject_radius_m must be finite and nonnegative')
    return float(value)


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
    limit_sq = radius * radius + 1e-24
    # Include relative roundoff from the triangle projections at tangency.
    mesh_limit_sq = limit_sq + 1e-14 * radius * radius
    for identifier, bounds in obstacles.items():
        distance_sq, t = _segment_box_distance_sq(camera, subject, bounds)
        # The subject itself is the terminal endpoint: boxes only touched at
        # exactly t=1 lie beyond the tested sight segment.
        # Roundoff can leave a mathematically zero gap around 1e-32 when a
        # translated ray is parallel to a box face. Preserve exact-contact
        # blocking at a sub-picometer squared tolerance.
        if 'mesh' in bounds:
            # A loose box may be closest at the subject even when a triangle
            # grazes the capsule earlier. Apply the endpoint rule to the mesh.
            if (distance_sq <= mesh_limit_sq
                    and staging_mesh.mesh_blocks(camera, subject, bounds['mesh'], mesh_limit_sq)):
                hits.append(identifier)
        elif t < 1.0 and distance_sq <= limit_sq:
            hits.append(identifier)
    return sorted(hits)


def _sight_samples(camera, subject, radius):
    """Center and eight points around the apparent subject cross-section."""
    if radius <= 0:
        return [subject]
    view = [subject[i] - camera[i] for i in range(3)]
    length = math.sqrt(sum(value * value for value in view))
    if length <= 1e-12:
        return [subject]
    view = [value / length for value in view]
    reference = [0.0, 1.0, 0.0] if abs(view[1]) < 0.9 else [1.0, 0.0, 0.0]
    right = [view[1]*reference[2]-view[2]*reference[1],
             view[2]*reference[0]-view[0]*reference[2],
             view[0]*reference[1]-view[1]*reference[0]]
    norm = math.sqrt(sum(value*value for value in right))
    right = [value / norm for value in right]
    up = [right[1]*view[2]-right[2]*view[1],
          right[2]*view[0]-right[0]*view[2],
          right[0]*view[1]-right[1]*view[0]]
    return [list(subject)] + [[subject[i] + radius * (math.cos(angle)*right[i] +
            math.sin(angle)*up[i]) for i in range(3)] for angle in
            (2*math.pi*n/_FAN_POINTS for n in range(_FAN_POINTS))]


def _blocked_samples(camera, subject, obstacles, radius, subject_radius):
    hits = set()
    for target in _sight_samples(camera, subject, subject_radius):
        hits.update(_blocked(camera, target, obstacles, radius))
    return sorted(hits)


def _inside_projection(shot, camera, subject):
    metadata = shot.get('camera_projection')
    if not isinstance(metadata, Mapping):
        return None
    if 'projection_matrix' in metadata:
        try:
            from camera3d_math import frustum_contains
            world = [list(row) for row in shot['camera_world_matrix']]
            for i in range(3):
                world[i][3] = camera[i]
            return frustum_contains(subject, world, metadata['projection_matrix'])
        except (KeyError, TypeError, ValueError, ImportError):
            return None
    focal, sensor = metadata.get('focal_length_mm'), metadata.get('sensor_width_mm')
    if (isinstance(focal, (int, float)) and not isinstance(focal, bool) and focal > 0
            and isinstance(sensor, (int, float)) and not isinstance(sensor, bool) and sensor > 0):
        half_fov = math.atan(sensor / (2 * focal))
        delta = [subject[i] - camera[i] for i in range(3)]
        matrix = shot.get('camera_world_matrix')
        forward = [-matrix[i][2] for i in range(3)] if matrix else [0.0, 0.0, -1.0]
        depth = sum(delta[i] * forward[i] for i in range(3))
        lateral = math.sqrt(max(0.0, sum(v*v for v in delta) - depth*depth))
        return depth > 0 and math.atan2(lateral, depth) <= half_fov
    return None


def _nudge(shot, subject, radius, subject_radius, distance, directions, accept=None):
    if distance == 0:
        return None
    camera = shot['camera_world']
    for scale in range(1, _NUDGE_STEPS + 1):
        for dx, dy, dz in directions:
            offset = [distance * scale * dx, distance * scale * dy,
                      distance * scale * dz]
            candidate = [camera[i] + offset[i] for i in range(3)]
            if accept is not None and not accept(candidate):
                continue
            # The fan starts with the center. Stop at the first blocked sample.
            if all(not _blocked(candidate, target, shot['obstacles'], radius)
                   for target in _sight_samples(candidate, subject, subject_radius)):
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


def _prepare_shots(shots, subject_radius_m, nudge_m, direction_count):
    # Reserve every possible query across cuts before walking any geometry.
    # Revalidate mesh records here as callers can edit a packaged scene_shot.
    budget = staging_mesh.MeshBudget()
    mesh_shots = []
    for index, shot in enumerate(shots):
        if not isinstance(shot, Mapping):
            raise ValueError('each shot must be a scene_shot record')
        radius = shot.get('subject_radius_m', subject_radius_m)
        samples = 1 + _FAN_POINTS if radius is not None and _radius(radius) else 1
        attempts = direction_count + (2 if shot.get('dialogue_pair') else 0)
        sightlines = samples * (1 + (_NUDGE_STEPS * attempts if nudge_m else 0))
        if budget.reserve(shot['obstacles'], sightlines):
            mesh_shots.append(index)
    if mesh_shots:
        shots = list(shots)
        for index in mesh_shots:
            shot = shots[index]
            shots[index] = dict(shot, obstacles=_obstacles(shot['obstacles']))
    return shots


def check_staging(shots, *, sight_radius_m=0.0, nudge_m=0.1, subject_radius_m=None):
    """Return occlusion and dialogue-axis diagnostics without mutating inputs."""
    if (isinstance(sight_radius_m, bool) or not isinstance(sight_radius_m, (int, float))
            or not math.isfinite(sight_radius_m) or sight_radius_m < 0):
        raise ValueError('sight_radius_m must be finite and nonnegative')
    if (isinstance(nudge_m, bool) or not isinstance(nudge_m, (int, float))
            or not math.isfinite(nudge_m) or nudge_m < 0):
        raise ValueError('nudge_m must be finite and nonnegative')
    if subject_radius_m is not None:
        subject_radius_m = _radius(subject_radius_m)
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
    shots = _prepare_shots(shots, subject_radius_m, nudge_m, len(directions))

    for shot in shots:
        subject = shot['subjects'][next(iter(shot['subjects']))]
        subject_radius = shot.get('subject_radius_m', subject_radius_m) or 0.0
        blocked = _blocked_samples(shot['camera_world'], subject, shot['obstacles'],
                                   float(sight_radius_m), subject_radius)
        if blocked:
            offset = _nudge(shot, subject, float(sight_radius_m), subject_radius,
                            float(nudge_m), directions)
            finding = {'code': 'CAM_OCCLUDED', 'frame': dict(shot['time']), 'objects': blocked}
            if offset is not None:
                finding['nudge_m'] = offset
                finding['nudge_status'] = 'clear'
                candidate = [shot['camera_world'][i] + offset[i] for i in range(3)]
                inside = _inside_projection(shot, candidate, subject)
                if inside is False:
                    findings.append({'code': 'CAM_SUBJECT_OFFSCREEN', 'frame': dict(shot['time']),
                                     'objects': [next(iter(shot['subjects']))]})
                    length = math.sqrt(sum((subject[i]-candidate[i])**2 for i in range(3)))
                    if length:
                        try:
                            from camera3d_math import look_at
                            finding['suggested_rotation'] = [float(value) for value in
                                                             look_at(candidate, subject)]
                        except (ValueError, ImportError):
                            pass
            else:
                finding['nudge_status'] = 'residual_grazing'
                finding['residual_grazing'] = True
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
            subject_radius = shot.get('subject_radius_m', subject_radius_m) or 0.0
            offset = _nudge(shot, subject, float(sight_radius_m), subject_radius,
                            float(nudge_m), (direction, (-direction[0], 0.0, -direction[2])),
                            accept=lambda candidate: _axis_side(
                                {**shot, 'camera_world': candidate}, pair)[0] == prior_side)
            finding = {'code': 'CAM_AXIS_CROSS', 'frame': dict(shot['time']),
                       'objects': list(pair)}
            if offset is not None:
                finding['nudge_m'] = offset
                finding['nudge_status'] = 'clear'
            else:
                finding['nudge_status'] = 'residual_grazing'
                finding['residual_grazing'] = True
            findings.append(finding)
        previous = (pair, side, shot)
    return findings
