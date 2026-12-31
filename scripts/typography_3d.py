"""Straight, watertight extrusion of planar typography outlines."""
from __future__ import annotations

import math

from typography_caps import MAX_POINTS, triangulate_rings


def _normal(a, b, c):
    ab = tuple(y - x for x, y in zip(a, b))
    ac = tuple(y - x for x, y in zip(a, c))
    cross = (ab[1] * ac[2] - ab[2] * ac[1],
             ab[2] * ac[0] - ab[0] * ac[2],
             ab[0] * ac[1] - ab[1] * ac[0])
    length = math.sqrt(sum(value * value for value in cross))
    if not math.isfinite(length) or length <= 0:
        raise ValueError('Extrusion contains a collapsed face.')
    return tuple(value / length for value in cross)


def extrude_rings(rings, depth_m):
    """Extrude disjoint XY outline rings into a canonical meter mesh.

    Returns shared-topology positions and triangle faces, outward unit normals
    per face, and normalized UVs per face corner. Rings are unclosed and can
    arrive in any winding; the cap helper orients filled boundaries and holes.
    """
    if (isinstance(depth_m, bool) or not isinstance(depth_m, (int, float))
            or depth_m <= 0 or depth_m > 10):
        raise ValueError('Extrusion depth must be finite and positive.')
    try:
        if not math.isfinite(depth_m):
            raise ValueError('Extrusion depth must be finite and positive.')
    except OverflowError:
        raise ValueError('Extrusion depth must be finite and positive.') from None
    try:
        point_count = sum(len(ring) for ring in rings)
    except (TypeError, AttributeError):
        raise ValueError('Outlines must be a sequence of rings.') from None
    if point_count > MAX_POINTS:
        raise ValueError('Outline exceeds the cap point budget.')
    try:
        planar, cap_faces, boundaries = triangulate_rings(rings)
    except (TypeError, IndexError) as exc:
        raise ValueError('Invalid outline rings.') from exc
    if len(planar) < 3 or not cap_faces:
        raise ValueError('Outline has no filled faces.')

    count = len(planar)
    positions = [(float(x), float(y), 0.0) for x, y in planar]
    positions.extend((float(x), float(y), float(depth_m)) for x, y in planar)
    faces = []
    # The helper emits CCW triangles. Keep the front toward +Z and reverse
    # the back toward -Z.
    faces.extend(tuple(a + count for a in cap) for cap in cap_faces)
    faces.extend(tuple(cap[index] for index in (0, 2, 1)) for cap in cap_faces)
    for boundary in boundaries:
        for a, b in zip(boundary, boundary[1:] + boundary[:1]):
            a_front, b_front = a + count, b + count
            faces.append((a, b, b_front))
            faces.append((a, b_front, a_front))

    normals = [_normal(*(positions[index] for index in face)) for face in faces]
    min_x, max_x = min(p[0] for p in positions), max(p[0] for p in positions)
    min_y, max_y = min(p[1] for p in positions), max(p[1] for p in positions)
    span_x, span_y = max_x - min_x, max_y - min_y
    if span_x <= 0 or span_y <= 0:
        raise ValueError('Outline has collapsed planar faces.')
    # Planar projection gives caps consistent normalized coordinates. On walls
    # the same coordinates remain continuous around the outline and through depth.
    uvs = [[((positions[index][0] - min_x) / span_x,
             (positions[index][1] - min_y) / span_y) for index in face] for face in faces]
    return dict(positions=positions, faces=faces, normals=normals, uvs=uvs)
