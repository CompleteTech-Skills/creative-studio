"""Offline PCB clearance checks in board-local metres.

Each component is a mapping with a unique ``name``, XY ``center``, positive
XY ``size``, counterclockwise ``angle`` in radians, and increasing ``z``
limits. Holes have a unique ``name``, XY ``center``, and positive ``radius``;
they extend through all heights. Touching counts as a conflict. The returned
list is sorted by conflict type and name, independent of input order.

XY contact includes rounding a translated center to the nearest float
(half a step per coordinate, projected onto the test axis). Rotations and
corner distances allow a few additional local arithmetic rounding steps.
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
    c, s = math.cos(angle), math.sin(angle)
    return (name, center, (size[0]/2, size[1]/2), z, ((c, s), (-s, c)))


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


def _half_step(x, y):
    # Use the spacing towards contact, which can halve at a power of two.
    return max(abs(math.nextafter(x, y) - x), abs(math.nextafter(y, x) - y)) / 2


def _projection_gap(first, second, axis, extents):
    if axis == (1, 0) or axis == (0, 1):
        i = 0 if axis == (1, 0) else 1
        low, high = sorted((first[i], second[i]))
        # Keep the center subtraction and widths in one sum. Rounding
        # the difference first can move a decimal contact past half a step.
        return math.fsum((high, -low, -_half_step(low, high), *(-e for e in extents)))
    x = (second[0] - first[0]) * axis[0]
    y = (second[1] - first[1]) * axis[1]
    extent = math.fsum(extents)
    allowance = sum(_half_step(a, b) * abs(weight)
                    for a, b, weight in zip(first, second, axis))
    # Include product and sum rounding even when the products cancel.
    allowance += 4 * math.ulp(max(abs(x), abs(y), extent))
    return abs(x + y) - extent - allowance


def _overlap(a, b):
    if (a[3][0] > math.nextafter(b[3][1], math.inf) or
            b[3][0] > math.nextafter(a[3][1], math.inf)):
        return False
    for axis in a[4] + b[4]:
        extents = (part[2][i] * abs(_dot(part[4][i], axis))
                   for part in (a, b) for i in (0, 1))
        if _projection_gap(a[1], b[1], axis, extents) > 0:
            return False
    return True


def _hole_overlap(part, hole):
    dx, dy = (max(_projection_gap(part[1], hole[1], axis, (part[2][i],)), 0.0)
              for i, axis in enumerate(part[4]))
    if not dx or not dy:
        return max(dx, dy) <= hole[2]
    return math.hypot(dx, dy) <= hole[2] + 2 * math.ulp(hole[2])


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
