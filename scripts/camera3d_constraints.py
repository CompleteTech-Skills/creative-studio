"""Aim, frame, focus and follow evaluated targets with a Camera3D camera.

Coordinates are canonical: right-handed, +Y up, meters, camera-local -Z forward.
Every function is a pure calculation from its arguments: no clock, no earlier frame,
no change to an input. Targets are the world positions and world boxes that
`camera3d_scene_adapter.SceneTargets` reads from a scene. Nothing is rendered and no
geometry is tested for collisions here. Failures are `RigError`s with a code.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from itertools import product
import math

import numpy as np

from camera3d_contracts import canonical_bytes, validate
from camera3d_math import _matrix, projection_matrix
from rig_errors import RigError, require
from rig_math import axis_angle, decompose, matrix_quaternion, qmatrix, slerp

VERSION = 'camera3d-constraints/1'
MAX_TARGETS = 128
MAX_CONSTRAINTS = 128
MAX_COORDINATE_M = 1e6    # a double still resolves 1e-10 m here
_ANGLE = 1e-6             # radians that still count as aimed or level
_EDGE = 1e-6              # tolerated share of the picture, of a clip distance or of a focus distance
_SMALLEST_M = 1e-9


def _require(condition, message, code='CAMERA_CONSTRAINT_INPUT', **details):
    require(condition, code, message, stage='camera3d', **details)


# Input ----------------------------------------------------------------------

def _number(value, name, low, high):
    # Comparison alone rejects NaN and infinity, and is safe for huge integers.
    _require(isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high,
             f'{name} must be a finite number in [{low:g},{high:g}].')
    return float(value)


def _numbers(value, name, count, low, high):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    _require(isinstance(value, (list, tuple)) and len(value) == count, f'{name} needs {count} numbers.')
    return np.array([_number(item, name, low, high) for item in value])


def _point(value, name):
    return _numbers(value, name, 3, -MAX_COORDINATE_M, MAX_COORDINATE_M)


def _range(value, name):
    low, high = _numbers(value, name, 2, 0, 1e9)
    _require(low <= high, f'{name} is inverted.')
    return float(low), float(high)


def _weights(value, name, count):
    if value is None:
        value = [1]*count
    weights = _numbers(value, name, count, 0, 1e9)
    _require(weights.max() > 0, f'{name} needs at least one positive value.')
    return weights/weights.sum()


def _direction(value, name):
    vector = _point(value, name)
    length = float(np.linalg.norm(vector))
    _require(length > 1e-8, f'{name} must not be zero.')
    return vector/length


def _world(value):
    """A new rigid 4x4 camera matrix."""
    try:
        array = np.asarray(value)
        valid = array.dtype.kind in 'iuf'
        matrix = _matrix(array, rigid=True).copy() if valid else None
    except (TypeError, ValueError, OverflowError, RecursionError):
        matrix = None
    _require(matrix is not None, 'The camera world matrix must be a rigid 4x4 matrix: rotation and position only.')
    _require(bool(np.all(np.abs(matrix[:3, 3]) <= MAX_COORDINATE_M)),
             f'The camera position must stay within {MAX_COORDINATE_M:g} m of the origin.')
    return matrix


def _document(value, kind):
    try:
        return validate(deepcopy(value), kind)
    except (ValueError, TypeError, RecursionError) as exc:
        raise RigError('CAMERA_CONSTRAINT_INPUT', f'Invalid camera3d {kind}: '+str(exc)[:500], stage='camera3d') from exc


def _targets(value):
    _require(isinstance(value, (list, tuple)) and 1 <= len(value) <= MAX_TARGETS and all(isinstance(t, dict) for t in value),
             f'Pass a list of 1..{MAX_TARGETS} resolved targets.')
    return value


def _position(target):
    _require('position' in target, 'A resolved target needs a position.')
    return _point(target['position'], 'A target position')


def _box(target):
    bounds = target.get('bounds')
    _require(bounds is not None, 'Framing needs the bounds of the target; its position alone has no size.',
             'CAMERA_TARGET_BOUNDS', asset=target.get('id') if isinstance(target.get('id'), str) else None,
             correction='Target a node whose bounds are known.')
    _require(isinstance(bounds, dict) and set(bounds) == {'minimum', 'maximum'}, 'Target bounds need a minimum and a maximum.')
    box = np.array([_point(bounds[name], 'Target bounds') for name in ('minimum', 'maximum')])
    _require(bool(np.all(box[0] <= box[1])), 'Target bounds are inverted.')
    return box


def _corners(boxes):
    return np.array([corner for box in boxes for corner in product(*box.T)])


def _safe_area(value):
    left, top, right, bottom = _numbers(value, 'The safe area', 4, 0, 1).tolist()
    _require(left < right and top < bottom, 'The safe area must be [left, top, right, bottom] with a positive size.')
    return left, top, right, bottom


def _projection(optics, render):
    try:
        return projection_matrix(optics, render)
    except ValueError as exc:
        raise RigError('CAMERA_CONSTRAINT_INPUT', 'These optics are too extreme to calculate with.',
                       stage='camera3d') from exc


def _picture_projection(optics, render):
    """The projection of the delivered picture, which overscan only surrounds with a border."""
    return _projection(optics, dict(render, overscan=1))


def _mix(before, after, weight):
    return after if weight == 1 else before*(1-weight)+after*weight


# Aim ------------------------------------------------------------------------

def _facing(backward, up):
    """Rotation whose +Z is `backward` and whose +Y is as close to `up` as possible."""
    pole = abs(float(backward @ up)) > 1-1e-8
    if pole:
        # The world axis furthest from the view, first of X, Y, Z in a tie.
        up = np.eye(3)[int(np.argmin(np.abs(backward)))]
    right = np.cross(up, backward)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(backward, right), backward)), dict(pole_fallback=pole, up_axis=up.tolist())


def _turn(world, rotation, weight):
    if weight == 1:
        world[:3, :3] = rotation
    elif weight:
        world[:3, :3] = qmatrix(slerp(matrix_quaternion(world), matrix_quaternion(rotation), weight))


def look_at_world(world, target, *, up=(0, 1, 0), roll_rad=0., weight=1.):
    """Turn the camera toward a world point; return its matrix and a report.

    When the view is parallel to `up` the picture has no natural top. It is then the
    world axis furthest from the view, X before Y before Z, and the report says so.
    A positive `roll_rad` turns the camera counterclockwise for its operator.
    `weight` is the share of the turn that is made.
    """
    world, point, up = _world(world), _point(target, 'The look-at target'), _direction(up, 'The up direction')
    roll = _number(roll_rad, 'roll_rad', -1e6, 1e6)
    weight = _number(weight, 'weight', 0, 1)
    backward = world[:3, 3]-point
    distance = float(np.linalg.norm(backward))
    _require(distance > _SMALLEST_M, 'The camera is at its look-at target, so it has no direction to face.',
             'CAMERA_TARGET_COINCIDENT')
    rotation, report = _facing(backward/distance, up)
    if roll:
        rotation = rotation @ qmatrix(axis_angle([0, 0, 1], roll))
    _turn(world, rotation, weight)
    return world, report


# Focus ----------------------------------------------------------------------

def calculate_focus_distance(world, targets, *, weights=None, limits=(1e-6, 1e9)):
    """The distance from the camera to the plane of focus through the targets.

    It is measured along the view axis, as lenses and Blender do, not in a straight line
    to the target. Several targets give the weighted mean of their depths. A target with
    weight 0 is ignored.
    """
    world, targets = _world(world), _targets(targets)
    weights = _weights(weights, 'Focus weights', len(targets))
    low, high = _range(limits, 'The focus range')
    forward = -world[:3, 2]
    depths = np.array([(_position(target)-world[:3, 3]) @ forward for target in targets])
    _require(bool(np.all(depths[weights > 0] > _SMALLEST_M)), 'A focus target is beside or behind the camera.',
             'CAMERA_FOCUS_BEHIND', observed=dict(target_depths_m=depths.tolist()))
    distance = float(weights @ depths)
    _require(low*(1-_EDGE) <= distance <= high*(1+_EDGE), 'The targets are outside the focus range.', 'CAMERA_FOCUS_LIMIT',
             expected=[low, high], observed=distance)
    return dict(distance_m=distance, target_depths_m=depths.tolist(), weights=weights.tolist(),
                plane_point=(world[:3, 3]+forward*distance).tolist(), plane_normal=forward.tolist())


def rack_focus(start_m, end_m, progress, *, curve='smoothstep'):
    """The focus distance at `progress` 0..1 of a focus pull, exact at both ends."""
    start, end = (_number(value, 'A focus distance', _SMALLEST_M, 1e9) for value in (start_m, end_m))
    u = _number(progress, 'progress', 0, 1)
    _require(isinstance(curve, str) and curve in ('linear', 'smoothstep'), 'curve must be linear or smoothstep.')
    if curve == 'smoothstep':
        u = u*u*(3-2*u)
    return end if u == 1 else start+(end-start)*u


# Framing --------------------------------------------------------------------

def inspect_framing(world, optics, render, targets, *, safe_rect=(0, 0, 1, 1)):
    """Report whether every corner of the target boxes is inside the safe area and the clip range.

    `safe_rect` and `projected_rect` are [left, top, right, bottom] in fractions of the
    delivered picture, from its top left. Overscan is a border outside 0..1. A box that
    reaches the camera plane has no picture position, so `projected_rect` is null.
    """
    world, optics, render = _world(world), _document(optics, 'optics'), _document(render, 'render')
    left, top, right, bottom = _safe_area(safe_rect)
    corners = _corners([_box(target) for target in _targets(targets)])
    local = (corners-world[:3, 3]) @ world[:3, :3]
    depths, lens = -local[:, 2], optics['projection']
    # Compared as depths: normalized depth is too coarse near the far plane.
    outside = dict(near=depths.min() < lens['near_clip_m']*(1-_EDGE), far=depths.max() > lens['far_clip_m']*(1+_EDGE))
    rect = coverage = None
    if depths.min() > _SMALLEST_M:
        matrix = _picture_projection(optics, render)
        clip = np.c_[local, np.ones(len(local))] @ matrix.T
        picture = clip[:, :2]/clip[:, 3:]*[.5, -.5]+.5
        rect = [*picture.min(axis=0).tolist(), *picture.max(axis=0).tolist()]
        coverage = (rect[2]-rect[0])*(rect[3]-rect[1])
        outside.update(left=rect[0] < left-_EDGE, top=rect[1] < top-_EDGE,
                       right=rect[2] > right+_EDGE, bottom=rect[3] > bottom+_EDGE)
    violations = [name for name, failed in outside.items() if failed]
    return dict(satisfied=not violations, violations=violations, projected_rect=rect, coverage=coverage,
                minimum_depth_m=float(depths.min()), maximum_depth_m=float(depths.max()),
                safe_rect=[left, top, right, bottom])


def frame_subject(world, optics, render, targets, *, safe_rect=(.05, .05, .95, .95),
                  distance_range_m=(.01, 1e6), up=(0, 1, 0), anchor=None, weights=None):
    """Move the camera so that the target boxes fill the safe area; return matrix, optics and report.

    The camera turns toward the group and keeps that view direction. A perspective camera
    then moves as close as the safe area, the distance range and the near clip allow, and
    keeps its lens. An orthographic camera keeps its distance and changes its height.
    The center of the group lands on `anchor`, [x, y] in the picture, by default the middle
    of the safe area. `weights` moves that center toward some targets; all targets still fit.
    The fit is solved directly and then checked by `inspect_framing`.
    """
    world, optics, render = _world(world), _document(optics, 'optics'), _document(render, 'render')
    left, top, right, bottom = _safe_area(safe_rect)
    boxes = np.array([_box(target) for target in _targets(targets)])
    corners = _corners(boxes)
    middle = (corners.min(axis=0)+corners.max(axis=0))/2
    if weights is not None:
        middle = _weights(weights, 'Framing weights', len(boxes)) @ boxes.mean(axis=1)
    nearest, furthest = _range(distance_range_m, 'The distance range')
    x, y = ((left+right)/2, (top+bottom)/2) if anchor is None else _numbers(anchor, 'The anchor', 2, 0, 1).tolist()
    _require(left < x < right and top < y < bottom, 'The anchor must lie inside the safe area.')

    backward = world[:3, 3]-middle
    original = float(np.linalg.norm(backward))
    backward = backward/original if original > _SMALLEST_M else world[:3, 2]
    rotation, aim = _facing(backward, _direction(up, 'The up direction'))
    offsets = (corners-middle) @ rotation
    lens, scale = optics['projection'], _picture_projection(optics, render)[[0, 1], [0, 1]]
    # Everything below is in normalized picture coordinates, -1..1 with +Y up.
    place = np.array([2*x-1, 1-2*y])
    low, high = np.array([2*left-1, 1-2*bottom]), np.array([2*right-1, 1-2*top])
    shift = 2*np.array([lens['shift_x'], lens['shift_y']])
    _require(bool(np.ptp(offsets, axis=0).max() > _SMALLEST_M), 'The targets have no size, so there is nothing to fit.',
             'CAMERA_FRAME_IMPOSSIBLE', correction='Use a look-at for a point, or give the target real bounds.')
    # Depth of the camera behind the center, so that every corner is within the clip range.
    clear, deepest = offsets[:, 2].max()+lens['near_clip_m'], offsets[:, 2].min()+lens['far_clip_m']
    if lens['type'] == 'perspective':
        # Sideways travel per meter of depth that holds the center on the anchor. Each
        # corner's edge condition is then linear in the depth.
        slope = (shift-place)/scale
        fits = max(((scale*offsets[:, :2]+(high-shift)*offsets[:, 2:])/(high-place)).max(),
                   (-(scale*offsets[:, :2]+(low-shift)*offsets[:, 2:])/(place-low)).max())
        stretch = math.sqrt(1+float(slope @ slope))
        limits = {'safe-area': fits, 'distance-range': nearest/stretch, 'near-clip': clear}
        limited_by = max(limits, key=limits.get)
        depth, deepest = float(limits[limited_by]), min(deepest, furthest/stretch)
        sideways = slope*depth
    else:
        # Height at which the widest and the tallest offset reach the edge of the safe area.
        spans = np.maximum(offsets[:, :2].max(axis=0)/(high-place), -offsets[:, :2].min(axis=0)/(place-low))
        height = 2*float(max(spans[0]*scale[0]/scale[1], spans[1]))
        _require(height > _SMALLEST_M, 'Seen from here the targets have no size, so there is nothing to fit.',
                 'CAMERA_FRAME_IMPOSSIBLE', correction='Start from another side of the target.')
        limited_by = 'safe-area'
        sideways = (shift-place)/(scale*lens['orthographic_height_m']/height)
        lens['orthographic_height_m'] = height
        # The distance range is a straight line to the center, so the sideways part counts.
        aside = float(sideways @ sideways)
        deepest = min(deepest, math.sqrt(max(furthest**2-aside, 0)))
        depth = max(clear, math.sqrt(max(nearest**2-aside, 0)), min(original, deepest))
    _require(depth <= deepest*(1+1e-9), 'The targets cannot fit: the camera would have to stand further away than the '
             'distance range or the far clip allows.', 'CAMERA_FRAME_IMPOSSIBLE',
             expected=dict(maximum_depth_m=float(deepest)),
             observed=dict(needed_depth_m=float(depth), limited_by=limited_by),
             correction='Allow a longer distance, use a wider lens or enlarge the safe area.')
    world[:3, :3] = rotation
    world[:3, 3] = middle+rotation @ [*sideways, depth]
    report = inspect_framing(world, optics, render, targets, safe_rect=safe_rect)
    _require(report['satisfied'], 'The solved framing failed its check.', 'CAMERA_FRAME_IMPOSSIBLE', observed=report)
    report.update(aim=aim, limited_by=limited_by, anchor=[x, y], distance_m=float(np.linalg.norm(world[:3, 3]-middle)))
    return dict(world_matrix=world.tolist(), optics=optics, framing=report)


# Follow ---------------------------------------------------------------------

def track_subject(world, target, *, offset_m=(0, 0, 0), follow_position=True, follow_rotation=False, weight=1.,
                  fixed_height_m=None, distance_range_m=None):
    """Place the camera relative to a target of the same frame; return its matrix.

    `offset_m` is in world axes and does not turn with the target. A distance range first
    shortens or lengthens the offset. `fixed_height_m` is the world height of the camera,
    whatever the target and the weight do. The result is checked against the distance
    range, because the height or a weight below 1 can break it. `follow_rotation` copies the
    rotation of the target, which may be scaled but not sheared.
    """
    world, offset = _world(world), _point(offset_m, 'offset_m')
    weight = _number(weight, 'weight', 0, 1)
    _require(isinstance(target, dict), 'Pass one resolved target.')
    _require(isinstance(follow_position, bool) and isinstance(follow_rotation, bool),
             'follow_position and follow_rotation must be booleans.')
    point = _position(target)
    if distance_range_m is not None:
        nearest, furthest = _range(distance_range_m, 'The distance range')
        distance = float(np.linalg.norm(offset))
        if follow_position and not nearest <= distance <= furthest:
            _require(distance > _SMALLEST_M, 'A minimum distance needs an offset that says in which direction.')
            offset *= min(max(distance, nearest), furthest)/distance
    if follow_position:
        world[:3, 3] = _mix(world[:3, 3], point+offset, weight)
    if fixed_height_m is not None:
        world[1, 3] = _number(fixed_height_m, 'fixed_height_m', -MAX_COORDINATE_M, MAX_COORDINATE_M)
    if follow_rotation:
        try:
            rotation = decompose(np.asarray(target.get('world_matrix'), dtype=float))['rotation']
        except (TypeError, ValueError, OverflowError) as exc:
            raise RigError('CAMERA_CONSTRAINT_INPUT', 'This target has no rotation to follow: its world matrix is missing, '
                           'sheared, mirrored or flat.', stage='camera3d') from exc
        _turn(world, qmatrix(rotation), weight)
    if distance_range_m is not None:
        distance = float(np.linalg.norm(world[:3, 3]-point))
        _require(nearest*(1-_EDGE) <= distance <= furthest*(1+_EDGE), 'The height or the weight puts the camera outside '
                 'the distance range.', 'CAMERA_FOLLOW_LIMIT', expected=[nearest, furthest], observed=distance)
    return _world(world)


# Constraint documents -------------------------------------------------------

def _apply(constraint, world, optics, render, targets):
    """Return the camera matrix, optics and a report after one constraint."""
    kind, weight, up = constraint['type'], constraint['weight'], constraint['up']
    if kind == 'look-at':
        world, report = look_at_world(world, _middle(targets), up=up, weight=weight)
    elif kind == 'horizon':
        rotation, report = _facing(world[:3, 2], _direction(up, 'The up direction'))
        world = world.copy()
        _turn(world, rotation, weight)
    elif kind == 'focus':
        report = calculate_focus_distance(world, targets, limits=constraint['distance_range_m'])
        lens, wanted = optics['projection'], report['distance_m']
        _require(lens['type'] != 'perspective' or wanted > lens['focal_length_mm']/1000,
                 'A lens cannot focus on a target that is no further away than its focal length.', 'CAMERA_FOCUS_LIMIT',
                 observed=wanted)
        optics = deepcopy(optics)
        focus = optics['depth_of_field']
        focus['focus_distance_m'] = _mix(focus['focus_distance_m'], wanted, weight)
    else:
        framed = frame_subject(world, optics, render, targets, safe_rect=constraint['safe_rect'],
                               distance_range_m=constraint['distance_range_m'], up=up)
        report, wanted = framed['framing'], np.array(framed['world_matrix'])
        world = world.copy()
        world[:3, 3] = _mix(world[:3, 3], wanted[:3, 3], weight)
        _turn(world, wanted[:3, :3], weight)
        if optics['projection']['type'] == 'orthographic':
            optics, solved = deepcopy(optics), framed['optics']['projection']['orthographic_height_m']
            lens = optics['projection']
            lens['orthographic_height_m'] = _mix(lens['orthographic_height_m'], solved, weight)
    return world, optics, report


def _middle(targets):
    return np.mean([_position(target) for target in _targets(targets)], axis=0)


def _measure(constraint, world, optics, render, targets, collision):
    """Return whether the finished camera meets one constraint, with the measured values."""
    kind = constraint['type']
    if kind == 'look-at':
        aim = _middle(targets)-world[:3, 3]
        error = math.atan2(float(np.linalg.norm(np.cross(-world[:3, 2], aim))), float(-world[:3, 2] @ aim))
        return error <= _ANGLE, dict(aim_error_rad=error)
    if kind == 'horizon':
        up = _direction(constraint['up'], 'The up direction')
        tilt = math.atan2(float(world[:3, 0] @ up), float(world[:3, 1] @ up))
        level = abs(float(world[:3, 0] @ up)) <= _ANGLE and float(world[:3, 1] @ up) >= -_ANGLE
        return level, dict(roll_error_rad=0. if level else tilt)
    if kind == 'focus':
        wanted = calculate_focus_distance(world, targets, limits=constraint['distance_range_m'])['distance_m']
        actual = optics['depth_of_field']['focus_distance_m']
        return math.isclose(wanted, actual, rel_tol=_EDGE), dict(required_m=wanted, actual_m=actual)
    if kind == 'frame':
        report = inspect_framing(world, optics, render, targets, safe_rect=constraint['safe_rect'])
        return report['satisfied'], report
    _require(collision is not None, 'No collision check was supplied for this scene.', 'CAMERA_COLLISION_UNAVAILABLE',
             correction='Pass collision=, or leave the collision constraint out.')
    report = collision(world.copy(), constraint['collision_radius_m'])
    _require(isinstance(report, dict) and isinstance(report.get('clear'), bool),
             'The collision check must return a report with clear set to true or false.', 'CAMERA_COLLISION_UNAVAILABLE')
    canonical_bytes(report)
    return report['clear'], deepcopy(report)


def _failure(exc):
    return dict(exc.report) if isinstance(exc, RigError) else dict(code='CAMERA_TARGET', message=str(exc)[:500])


def _settle(entry, constraint, status, details):
    """Store the outcome of one constraint, and raise when its policy asks for that."""
    entry.update(status=status, details=details)
    if constraint['failure'] != 'reject' or status not in ('unsatisfied', 'overridden'):
        return
    if status == 'overridden':
        details = dict(code='CAMERA_CONSTRAINT_CONFLICT', message='A later constraint moved the camera away from this one.',
                       observed=details['measured'], correction='Change the priorities or weights, or let this one warn.')
    raise RigError(details['code'], f"Constraint {constraint['id']}: {details['message']}", stage='camera3d',
                   asset=constraint['id'], expected=details.get('expected'), observed=details.get('observed'),
                   correction=details.get('correction') or 'Correct the constraint and retry.')


def evaluate_camera_constraints(world, optics, render, constraints, resolve_target, *, collision=None):
    """Apply camera3d-constraint documents in order of priority, then id.

    `resolve_target` turns a target reference into a resolved target, for example
    `SceneTargets.resolver(documents)`. `collision(world, radius_m)` returns a report with
    `clear`. After the last constraint each one is measured on the finished camera:

    - weight 1: the constraint has to hold there. `satisfied`, or `overridden` when a later
      constraint moved the camera away from it.
    - weight between 0 and 1: `blended`. The camera went that share of the way, so the goal
      itself is not expected to hold; the report still says whether it does.
    - weight 0: `skipped`.
    - `unsatisfied`: the goal could not be calculated or, for a collision, is not met. A
      collision has no share: any weight above 0 counts as 1.

    `failure: reject` raises for `unsatisfied` and `overridden`; `warn` only reports them.
    """
    world, optics, render = _world(world), _document(optics, 'optics'), _document(render, 'render')
    _require(isinstance(constraints, (list, tuple)) and len(constraints) <= MAX_CONSTRAINTS,
             f'Pass a list of at most {MAX_CONSTRAINTS} constraints.')
    constraints = [_document(constraint, 'constraint') for constraint in constraints]
    _require(len({constraint['id'] for constraint in constraints}) == len(constraints), 'Two constraints have the same id.')
    ordered = sorted((c for c in constraints if c['enabled']), key=lambda c: (c['priority'], c['id']))
    resolved, applied, diagnostics = {}, [], []

    def resolve(reference):
        key = canonical_bytes(reference)
        if key not in resolved:
            value = resolve_target(deepcopy(reference))
            _require(isinstance(value, dict), 'The resolver returned no target.')
            canonical_bytes(value)
            resolved[key] = value
        return resolved[key]

    for constraint in ordered:
        entry = dict(id=constraint['id'], type=constraint['type'], status='skipped', details=None)
        diagnostics.append(entry)
        if constraint['weight'] == 0:
            continue
        try:
            targets, goal = [resolve(reference) for reference in constraint['targets']], None
            if constraint['type'] != 'collision':
                world, optics, goal = _apply(constraint, world, optics, render, targets)
            applied.append((entry, constraint, targets, goal))
        except ValueError as exc:
            _settle(entry, constraint, 'unsatisfied', _failure(exc))
    world = _world(world)
    for entry, constraint, targets, goal in applied:
        try:
            holds, measured = _measure(constraint, world, optics, render, targets, collision)
        except ValueError as exc:
            holds, measured = False, _failure(exc)
        if constraint['type'] == 'collision':
            if not holds and 'code' not in measured:
                measured = dict(code='CAMERA_COLLISION', message='The camera touches the scene.', observed=measured)
            _settle(entry, constraint, 'satisfied' if holds else 'unsatisfied', measured)
        else:
            _settle(entry, constraint, 'blended' if constraint['weight'] < 1 else 'satisfied' if holds else 'overridden',
                    dict(goal=goal, holds=holds, measured=measured))
    view = np.eye(4)
    view[:3, :3], view[:3, 3] = world[:3, :3].T, -world[:3, :3].T @ world[:3, 3]
    value = dict(world_matrix=world.tolist(), view_matrix=view.tolist(),
                 projection_matrix=_projection(optics, render).tolist(), optics=optics,
                 targets=[resolved[key] for key in sorted(resolved)], diagnostics=diagnostics, evaluator=VERSION)
    value['sha256'] = hashlib.sha256(canonical_bytes(value)).hexdigest()
    return value
