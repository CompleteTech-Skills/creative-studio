"""Deterministic final formation slots on the Scene3D XZ ground plane.

``plan_formation`` accepts actors as {id, radius}, an anchor as a Scene3D
{translation, rotation} transform (world-space XYZW quaternion), and obstacles
as world-space axis-aligned {min, max} XYZ boxes. Radii and clearances are in
meters. Obstacles are projected onto XZ. Slots retain actor order and contain
{id, position, yaw}; yaw rotates local +Z forward about +Y, in radians.

The circle faces the anchor. The wedge is behind the anchor's projected forward
and faces the same direction. The optional leader_radius reserves a circular
footprint at the anchor, including for a conversation focus. The bounded search
tries whole arrangements, so failure does not prove that no layout exists.
This module neither moves actors nor plans paths.
"""

import math
from collections.abc import Mapping


class FormationError(ValueError):
    """The bounded search could not find a collision-free arrangement."""


def _number(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return float(value)


def _vector(value, length, name):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f'{name} must have {length} components')
    return tuple(_number(v, name) for v in value)


def plan_formation(kind, actors, anchor, *, obstacles=(), leader_radius=0, clearance=0):
    """Return final slots, or raise FormationError after a bounded search.

    ``clearance`` is an additional gap between footprints and obstacles. The
    input is read only. Invalid inputs raise ValueError. Up to eight scales and
    sixteen circle rotations are examined in a stable order.
    """
    if kind not in ('circle_conversation', 'wedge'):
        raise ValueError('unsupported formation')
    leader_radius = _number(leader_radius, 'leader_radius', 0)
    clearance = _number(clearance, 'clearance', 0)
    if not isinstance(anchor, dict):
        raise ValueError('anchor must be a transform')
    origin = _vector(anchor.get('translation'), 3, 'translation')
    qx, qy, qz, qw = _vector(anchor.get('rotation'), 4, 'rotation')
    norm = math.hypot(qx, qy, qz, qw)
    if not math.isclose(norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError('rotation must be a unit quaternion')
    qx, qy, qz, qw = (v / norm for v in (qx, qy, qz, qw))
    # Rotate local +Z, then project onto the ground.
    fx = 2 * (qx * qz + qw * qy)
    fz = 1 - 2 * (qx * qx + qy * qy)
    if math.hypot(fx, fz) < 1e-10:
        raise ValueError('anchor forward must have a ground-plane direction')
    yaw = math.atan2(fx, fz)
    if not isinstance(actors, (list, tuple)):
        raise ValueError('actors must be a list')
    parsed = []
    ids = set()
    for actor in actors:
        if not isinstance(actor, dict) or not isinstance(actor.get('id'), str) or not actor['id'] or actor['id'] in ids:
            raise ValueError('actors must have unique nonempty string IDs')
        ids.add(actor['id'])
        radius = _number(actor.get('radius'), 'radius', 0)
        if radius == 0:
            raise ValueError('radius must be positive')
        parsed.append((actor['id'], radius))
    boxes = []
    if isinstance(obstacles, (str, bytes, bytearray, Mapping)):
        raise ValueError('obstacles must be an iterable of boxes')
    try:
        obstacle_iterator = iter(obstacles)
    except TypeError as exc:
        raise ValueError('obstacles must be an iterable of boxes') from exc
    for box in obstacle_iterator:
        if not isinstance(box, dict):
            raise ValueError('obstacle must be a box')
        lo, hi = _vector(box.get('min'), 3, 'box min'), _vector(box.get('max'), 3, 'box max')
        if any(a > b for a, b in zip(lo, hi)):
            raise ValueError('box min must not exceed max')
        boxes.append((lo, hi))
    if not parsed:
        return []

    max_radius = max(r for _, r in parsed)
    step = 2 * max_radius + clearance
    count = len(parsed)
    # A common radius keeps the conversation center at the anchor even with
    # unequal footprints. The chord bound separates every neighboring pair.
    circle_radius = max(leader_radius + max_radius + clearance,
                        step / (2 * math.sin(math.pi / count)) if count > 1 else 0)

    def clear(points):
        for i, (x, z) in enumerate(points):
            radius = parsed[i][1]
            if math.hypot(x - origin[0], z - origin[2]) < radius + leader_radius + clearance:
                return False
            for j, (other_x, other_z) in enumerate(points[:i]):
                if math.hypot(x - other_x, z - other_z) < radius + parsed[j][1] + clearance:
                    return False
            for lo, hi in boxes:
                dx = max(lo[0] - x, 0, x - hi[0])
                dz = max(lo[2] - z, 0, z - hi[2])
                if math.hypot(dx, dz) < radius + clearance:
                    return False
        return True

    for scale in range(8):
        for turn in range(16 if kind == 'circle_conversation' else 1):
            points = []
            for i in range(count):
                if kind == 'circle_conversation':
                    angle = yaw + 2 * math.pi * (i / count + turn / 16)
                    distance = circle_radius + scale * step
                    x = origin[0] + distance * math.sin(angle)
                    z = origin[2] + distance * math.cos(angle)
                else:
                    row = i // 2 + 1
                    side = -1 if i % 2 == 0 else 1
                    back = leader_radius + max_radius + clearance + (row - 1 + scale) * step
                    lateral = side * row * step * (1 + scale) / 2
                    x = origin[0] - back * math.sin(yaw) + lateral * math.cos(yaw)
                    z = origin[2] - back * math.cos(yaw) - lateral * math.sin(yaw)
                points.append((x, z))
            if clear(points):
                return [{'id': actor_id, 'position': [x, origin[1], z],
                         'yaw': math.atan2(origin[0] - x, origin[2] - z) if kind == 'circle_conversation' else yaw}
                        for (actor_id, _), (x, z) in zip(parsed, points)]
    raise FormationError('no collision-free formation found within the bounded search')
