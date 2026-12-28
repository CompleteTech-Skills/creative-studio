"""Offline PCB clearance checks in board-local metres.

Each component is a mapping with a unique ``name``, XY ``center``, positive
XY ``size``, counterclockwise ``angle`` in radians, and increasing ``z``
limits. Holes have a unique ``name``, XY ``center``, and positive ``radius``;
they extend through all heights. Touching counts as a conflict. The returned
list is sorted by conflict type and name, independent of input order.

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


def _greater(a, b):
    # Roundoff at exact contact should not create a false clearance.
    return a > b and not math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0)


def _overlap(a, b):
    if a[3][0] > b[3][1] or b[3][0] > a[3][1]:
        return False
    delta = (b[1][0]-a[1][0], b[1][1]-a[1][1])
    for axis in a[4] + b[4]:
        distance = abs(_dot(delta, axis))
        extent = sum(part[2][i] * abs(_dot(part[4][i], axis))
                     for part in (a, b) for i in (0, 1))
        if _greater(distance, extent):
            return False
    return True


def _hole_overlap(part, hole):
    delta = (hole[1][0]-part[1][0], hole[1][1]-part[1][1])
    dx = max(abs(_dot(delta, part[4][0])) - part[2][0], 0.0)
    dy = max(abs(_dot(delta, part[4][1])) - part[2][1], 0.0)
    return not _greater(math.hypot(dx, dy), hole[2])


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
