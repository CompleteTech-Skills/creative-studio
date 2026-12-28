"""Deterministic final formation slots on the Scene3D XZ ground plane.

``plan_formation`` accepts actors as {id, radius}, an anchor as a Scene3D
{translation, rotation} transform (world-space XYZW quaternion), and obstacles
as world-space axis-aligned {min, max} XYZ boxes. Radii and clearances are in
meters. Obstacles are projected onto XZ. Slots retain actor order and contain
{id, position, yaw}; yaw rotates local +Z forward about +Y, in radians.

The circle faces the anchor and preserves each intended ground-plane offset to
within 1e-7 of the circle radius. Wedge rows advance strictly behind one
another along the anchor's projected forward and face the same direction.
Slots alternate left and right, each strictly farther from the leader's
centerline than the previous slot on its wing. The
optional leader_radius reserves a circular footprint at the anchor, including
for a conversation focus. The bounded search
tries whole arrangements, so failure does not prove that no layout exists.
This module neither moves actors nor plans paths.
"""

import math
from collections.abc import Mapping
from fractions import Fraction


class FormationError(ValueError):
    """The bounded search could not find a collision-free arrangement."""


def _number(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f'{name} must be a finite number') from exc
    if not math.isfinite(number):
        raise ValueError(f'{name} must be a finite number')
    if number != value:
        raise ValueError(f'{name} must be exactly representable as a float')
    if minimum is not None and number < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return number


def _finite(*values):
    if not all(math.isfinite(value) for value in values):
        raise FormationError('formation geometry exceeds finite numeric range')
    return values[0] if len(values) == 1 else values


def _vector(value, length, name):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f'{name} must have {length} components')
    return tuple(_number(v, name) for v in value)


def plan_formation(kind, actors, anchor, *, obstacles=(), leader_radius=0, clearance=0):
    """Return final slots, or raise FormationError after a bounded search.

    ``clearance`` is an additional gap between footprints and obstacles. The
    input is read only. Integers must be exactly representable as floats.
    Invalid inputs raise ValueError. Up to eight scales and sixteen circle
    rotations are examined in a stable order.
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
    # Pair equal squares so exact quarter turns retain a zero Z component.
    fz = (qw * qw - qy * qy) + (qz * qz - qx * qx)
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
    step = _finite(2 * max_radius + clearance)
    count = len(parsed)
    # A common radius keeps the conversation center at the anchor even with
    # unequal footprints. The chord bound separates every neighboring pair.
    circle_radius = max(_finite(leader_radius + max_radius + clearance),
                        _finite(step / (2 * math.sin(math.pi / count))) if count > 1 else 0)

    def wedge_side(i):
        return -1 if i % 2 == 0 else 1

    def separated(x, z, radius, other_x, other_z, other_radius=0):
        distance = _finite(math.hypot(x - other_x, z - other_z))
        required = _finite(radius + other_radius + clearance)
        # Allow for rounding in the coordinate differences, hypot and two
        # additions. Only near contact do we need exact arithmetic.
        if abs(distance - required) > 4 * math.ulp(required):
            return distance > required

        # Keep even the smallest radius or gap in the comparison. Check the
        # coordinates too, since subtraction or hypot can round distance up.
        exact_required = Fraction(radius) + Fraction(other_radius) + Fraction(clearance)
        if distance < exact_required:
            return False
        dx = Fraction(x) - Fraction(other_x)
        dz = Fraction(z) - Fraction(other_z)
        return dx * dx + dz * dz >= exact_required * exact_required

    def clear(points):
        wing_widths = [0.0, 0.0]
        for i, (x, z) in enumerate(points):
            _finite(x, z)
            radius = parsed[i][1]
            # Check both axes after world-space rounding.
            if kind == 'wedge':
                dx, dz = _finite(x - origin[0], z - origin[2])
                if _finite(dx * fx + dz * fz) >= 0:
                    return False
                outward = wedge_side(i) * _finite(dx * fz - dz * fx)
                if outward <= wing_widths[i % 2]:
                    return False
                wing_widths[i % 2] = outward
            if not separated(x, z, radius, origin[0], origin[2], leader_radius):
                return False
            for j, (other_x, other_z) in enumerate(points[:i]):
                # Every member of a later row must be behind the whole
                # preceding row, even after world-coordinate rounding.
                if kind == 'wedge' and j // 2 == i // 2 - 1:
                    dx, dz = _finite(x - other_x, z - other_z)
                    if _finite(dx * fx + dz * fz) >= 0:
                        return False
                if not separated(x, z, radius, other_x, other_z, parsed[j][1]):
                    return False
            for lo, hi in boxes:
                closest_x = min(max(x, lo[0]), hi[0])
                closest_z = min(max(z, lo[2]), hi[2])
                if not separated(x, z, radius, closest_x, closest_z):
                    return False
        return True

    for scale in range(8):
        for turn in range(16 if kind == 'circle_conversation' else 1):
            points = []
            shape_ok = True
            for i in range(count):
                if kind == 'circle_conversation':
                    angle = yaw + 2 * math.pi * (i / count + turn / 16)
                    distance = _finite(circle_radius + scale * step)
                    offset_x = distance * math.sin(angle)
                    offset_z = distance * math.cos(angle)
                    x = _finite(origin[0] + offset_x)
                    z = _finite(origin[2] + offset_z)
                    actual_x, actual_z = _finite(x - origin[0], z - origin[2])
                    error_x, error_z = _finite(actual_x - offset_x, actual_z - offset_z)
                    if math.hypot(error_x / distance, error_z / distance) > 1e-7:
                        shape_ok = False
                else:
                    row = i // 2 + 1
                    back = _finite(leader_radius + max_radius + clearance + (row - 1 + scale) * step)
                    lateral = _finite(wedge_side(i) * row * step * (1 + scale) / 2)
                    x = origin[0] - back * math.sin(yaw) + lateral * math.cos(yaw)
                    z = origin[2] - back * math.cos(yaw) - lateral * math.sin(yaw)
                points.append((x, z))
            if shape_ok and clear(points):
                return [{'id': actor_id, 'position': [x, origin[1], z],
                         'yaw': math.atan2(origin[0] - x, origin[2] - z) if kind == 'circle_conversation' else yaw}
                        for (actor_id, _), (x, z) in zip(parsed, points)]
    raise FormationError('no collision-free formation found within the bounded search')
