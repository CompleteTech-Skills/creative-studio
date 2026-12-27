"""Evaluate an explicit rigid panel tree without optional dependencies.

Sheet points are (x, y) in a common flat coordinate system; they map to
(x, 0, y) in right-handed, Y-up metres. Each panel is a mapping with
``vertices``, ``parent`` (None for the root), and ``hinge`` (two directed
sheet points, or None for the root). Angles are sampled radians, positive by
the right-hand rule about the directed hinge. Missing angles default to zero.
The result maps panel IDs to transformed vertex tuples in their input order.
No polygon, crease membership, collision, thickness or closure validation is
implied by this kinematic evaluation.
"""

import math


def _point(value, scale):
    try:
        x, y = value
        x, y = float(x) * scale, float(y) * scale
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('sheet points must contain two finite numbers') from exc
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError('sheet points must contain two finite numbers')
    return (x, 0.0, y)


def _apply(rotation, offset, point):
    return tuple(sum(rotation[i][j] * point[j] for j in range(3)) + offset[i]
                 for i in range(3))


def _compose(left, right):
    return tuple(tuple(sum(left[i][k] * right[k][j] for k in range(3))
                       for j in range(3)) for i in range(3))


def _hinge_transform(start, end, angle):
    axis = tuple(b - a for a, b in zip(start, end))
    length = math.hypot(*axis)
    if not math.isfinite(length) or length == 0:
        raise ValueError('hinge endpoints must be distinct and finite')
    x, y, z = (value / length for value in axis)
    c, s = math.cos(angle), math.sin(angle)
    t = 1 - c
    rotation = ((t*x*x+c, t*x*y-s*z, t*x*z+s*y),
                (t*x*y+s*z, t*y*y+c, t*y*z-s*x),
                (t*x*z-s*y, t*y*z+s*x, t*z*z+c))
    rotated_start = _apply(rotation, (0, 0, 0), start)
    return rotation, tuple(a-b for a, b in zip(start, rotated_start))


def evaluate_panels(panels, angles, *, unit_scale):
    """Return world-space vertices for one sample; unit_scale is metres per unit.

    All vertices and hinge endpoints use the original flat sheet frame. Each
    child's local hinge rotation is composed after its parent's transform, so
    descendants follow the moving parent. Panel order does not matter.
    """
    try:
        scale = float(unit_scale)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('unit_scale must be positive and finite') from exc
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('unit_scale must be positive and finite')
    if not panels:
        raise ValueError('at least one panel is required')
    if set(angles) - set(panels):
        raise ValueError('angle refers to an unknown panel')

    vertices, parents, hinges, samples = {}, {}, {}, {}
    for name, panel in panels.items():
        try:
            parent = panel['parent']
            vertices[name] = tuple(_point(p, scale) for p in panel['vertices'])
            angle = float(angles.get(name, 0))
            hinge = panel['hinge']
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError('invalid panel or angle') from exc
        if not vertices[name] or not math.isfinite(angle):
            raise ValueError('vertices and finite angles are required')
        if parent is not None and parent not in panels:
            raise ValueError('missing parent')
        if parent is None:
            if hinge is not None or angle != 0:
                raise ValueError('root cannot have a hinge or angle')
        else:
            try:
                start, end = hinge
                hinges[name] = _hinge_transform(_point(start, scale), _point(end, scale), angle)
            except (TypeError, ValueError) as exc:
                raise ValueError('invalid hinge') from exc
        parents[name], samples[name] = parent, angle
    if sum(parent is None for parent in parents.values()) != 1:
        raise ValueError('panel tree must have exactly one root')

    identity = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
    transforms = {}
    for name in panels:
        chain, seen, current = [], set(), name
        while current not in transforms and current is not None:
            if current in seen:
                raise ValueError('cycle in panel tree')
            seen.add(current)
            chain.append(current)
            current = parents[current]
        while chain:
            node = chain.pop()
            parent = parents[node]
            if parent is None:
                transforms[node] = (identity, (0., 0., 0.))
            else:
                parent_rot, parent_offset = transforms[parent]
                local_rot, local_offset = hinges[node]
                transforms[node] = (_compose(parent_rot, local_rot),
                                    _apply(parent_rot, parent_offset, local_offset))
    return {name: tuple(_apply(*transforms[name], point) for point in points)
            for name, points in vertices.items()}
