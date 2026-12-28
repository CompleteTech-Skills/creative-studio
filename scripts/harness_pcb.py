"""Offline PCB clearance checks in board-local metres.

Each component is a mapping with a unique ``name``, XY ``center``, positive
XY ``size``, counterclockwise ``angle`` in radians, and increasing ``z``
limits. Holes have a unique ``name``, XY ``center``, and positive ``radius``;
they extend through all heights. Touching counts as a conflict. The returned
list is sorted by conflict type and name, independent of input order.

Whole-metre XY coordinates serve as exact translation anchors. Other
coordinates, sizes and radii allow independent rounding to the nearest float.
Rotations and corner distances allow a few additional local arithmetic rounding steps.
Z endpoints one float step apart count as contact for computed heights.

This module does not load board schemas or build solids. Numbers are bounded
for reliable floating-point geometry; at most 100,000 pairs may be checked.
"""
import math

MAX_PAIRS = 100_000
MAX_ITEMS = 100_000
MAX_MAGNITUDE = 1_000_000


def _number(value):
    if type(value) not in (int, float):
        raise ValueError('Coordinates and dimensions must be finite numbers')
    try:
        if not math.isfinite(value) or abs(value) > MAX_MAGNITUDE:
            raise ValueError('Coordinate or dimension outside supported range')
    except OverflowError as exc:
        raise ValueError('Coordinate or dimension outside supported range') from exc
    return float(value)


def _pair(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError('Expected a pair of numbers')
    return tuple(_number(x) for x in value)


def _name(item, seen):
    if not isinstance(item, dict) or not isinstance(item.get('name'), str) or not item['name'].strip():
        raise ValueError('Each item needs a nonempty name')
    name = item['name']
    if name in seen:
        raise ValueError('Names must be unique within each item type')
    seen.add(name)
    return name


def _component(item, seen):
    name = _name(item, seen)
    try:
        center = _pair(item['center'])
        size = _pair(item['size'])
        z = _pair(item['z'])
        angle = _number(item['angle'])
    except KeyError as exc:
        raise ValueError('Missing component geometry') from exc
    if min(size) <= 0 or z[0] >= z[1]:
        raise ValueError('Component sizes and height must be positive')
    # A residual sine or cosine can tilt a long edge enough to lose contact.
    # Match only exact multiples so nearby rotations keep their real tilt.
    quarter = math.pi / 2
    turns = round(angle / quarter)
    if angle == turns * quarter:
        if turns % 2:
            size = size[::-1]
        return name, center, (size[0]/2, size[1]/2), z, _WORLD, 0.0
    c, s = math.cos(angle), math.sin(angle)
    return (name, center, (size[0]/2, size[1]/2), z, ((c, s), (-s, c)), angle)


def _hole(item, seen):
    name = _name(item, seen)
    try:
        center, radius = _pair(item['center']), _number(item['radius'])
    except KeyError as exc:
        raise ValueError('Missing hole geometry') from exc
    if radius <= 0:
        raise ValueError('Hole radius must be positive')
    return name, center, radius


def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1]


_WORLD = ((1, 0), (0, 1))


def _half_step(value, direction):
    if value.is_integer():
        return 0.0
    return abs(math.nextafter(value, direction) - value) / 2


def _uncertainty(first, second):
    # The relative center can move within a board-aligned rectangle.
    # Spacing can differ on opposite sides of a power of two.
    return tuple((_half_step(a, math.inf) + _half_step(b, -math.inf),
                  _half_step(a, -math.inf) + _half_step(b, math.inf))
                 for a, b in zip(first, second))


def _projection_gap(first, second, bounds, axis, extents, rotated):
    x = (second[0] - first[0]) * axis[0]
    y = (second[1] - first[1]) * axis[1]
    sign = 1 if x + y >= 0 else -1
    allowance = sum((minus if sign * weight >= 0 else plus) * abs(weight)
                    for (minus, plus), weight in zip(bounds, axis))
    extent = math.fsum(extents)
    if rotated:
        allowance += 4 * math.ulp(max(abs(x), abs(y), extent))
    if axis in _WORLD:
        i = _WORLD.index(axis)
        # Each unrotated half-size or radius can round down by half a step.
        # Keep those terms separate so adding them cannot erase a small gap.
        rounding = () if rotated else tuple(math.ulp(e) / 2 for e in extents)
        return math.fsum((sign * second[i], -sign * first[i], -allowance,
                          *(-e for e in extents), *(-r for r in rounding)))
    return abs(x + y) - extent - allowance


def _extents(part, axis):
    return tuple(size * abs(_dot(direction, axis))
                 for size, direction in zip(part[2], part[4]))


def _relative_rotation(first, second):
    # Dot products of nearly perpendicular directions lose the small
    # projection that a long edge contributes. Use the angle difference
    # directly, retaining its rounding residual near multiples of pi/2.
    delta = second - first
    residual = math.fsum((second, -first, -delta))
    c, s = math.cos(delta), math.sin(delta)
    # With bounded angles |residual| <= 2**-33, so cos(residual)
    # rounds to one and sin(residual) rounds to residual.
    return abs(c - residual*s), abs(s + residual*c)


def _overlap(a, b):
    if (a[3][0] > math.nextafter(b[3][1], math.inf) or
            b[3][0] > math.nextafter(a[3][1], math.inf)):
        return False
    bounds = _uncertainty(a[1], b[1])
    # Include the normals of the uncertainty rectangle in the separating axes.
    rotated = a[4] != _WORLD or b[4] != _WORLD
    if rotated:
        c, s = _relative_rotation(a[5], b[5])
        for owner, other in ((a, b), (b, a)):
            if owner[4] == _WORLD:
                continue
            for i, axis in enumerate(owner[4]):
                extents = (owner[2][i], other[2][i]*c, other[2][1-i]*s)
                if _projection_gap(a[1], b[1], bounds, axis, extents, True) > 0:
                    return False
    for axis in _WORLD:
        extents = _extents(a, axis) + _extents(b, axis)
        if _projection_gap(a[1], b[1], bounds, axis, extents, rotated) > 0:
            return False
    return True


def _hole_overlap(part, hole):
    bounds = _uncertainty(part[1], hole[1])
    radius = hole[2]
    if part[4] == _WORLD:
        # The closest X and Y displacements are independent in this case.
        gaps = [_projection_gap(part[1], hole[1], bounds, axis, (size,), False)
                for axis, size in zip(_WORLD, part[2])]
        if min(gaps) <= 0:
            # Include the radius before rounding the final face gap.
            i = 0 if gaps[0] >= gaps[1] else 1
            return _projection_gap(part[1], hole[1], bounds, _WORLD[i],
                                   (part[2][i], radius), False) <= 0
        return math.hypot(*gaps) <= radius + 2 * math.ulp(radius)

    for axis in dict.fromkeys(part[4] + _WORLD):
        extents = _extents(part, axis) + (radius,)
        if _projection_gap(part[1], hole[1], bounds, axis, extents, True) > 0:
            return False

    # Face normals cover edge contacts. For a rounded corner the remaining
    # possible separating normal runs from a vertex to the closest point
    # of the center uncertainty rectangle. Clamp in board coordinates so
    # both local projections use the same displacement.
    u, v = part[4]
    for width in (-part[2][0], part[2][0]):
        for height in (-part[2][1], part[2][1]):
            normal = []
            for i, (minus, plus) in enumerate(bounds):
                delta = math.fsum((hole[1][i], -part[1][i], -width*u[i], -height*v[i]))
                normal.append(max(delta - minus, 0) + min(delta + plus, 0))
            distance = math.hypot(*normal)
            if distance <= radius:
                return True
            axis = tuple(value / distance for value in normal)
            extents = _extents(part, axis) + (radius,)
            if _projection_gap(part[1], hole[1], bounds, axis, extents, True) > 0:
                return False
    return True


def check_clearances(components, holes):
    """Return named component/component and component/hole conflicts.

    Inputs must be lists or tuples, with distinct names within each type. Reject
    oversized boards before examining pairs. Coordinates, sizes, radii, heights
    and angles must be finite and have magnitude at most 1,000,000.
    """
    if not isinstance(components, (list, tuple)) or not isinstance(holes, (list, tuple)):
        raise ValueError('Components and holes must be lists or tuples')
    n, h = len(components), len(holes)
    if n + h > MAX_ITEMS or n*(n-1)//2 + n*h > MAX_PAIRS:
        raise ValueError('Clearance check budget exceeded')
    set_parts, set_holes = set(), set()
    parts = sorted((_component(item, set_parts) for item in components), key=lambda x: x[0])
    bores = sorted((_hole(item, set_holes) for item in holes), key=lambda x: x[0])
    result = []
    for i, part in enumerate(parts):
        for other in parts[i+1:]:
            if _overlap(part, other):
                result.append({'kind': 'component-component', 'components': [part[0], other[0]]})
    for part in parts:
        for bore in bores:
            if _hole_overlap(part, bore):
                result.append({'kind': 'component-hole', 'component': part[0], 'hole': bore[0]})
    return result
