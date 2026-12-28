"""Straight extrusion of polygonal vector_svg shapes into native meter geometry.

The supplied matrix is the complete shape-to-output SVG transform (including
any ancestor transforms). Coordinates are transformed, scaled to meters and
flipped to Y up; the back is at Z=0 and the front is at positive thickness.
Only closed straight segments are supported. The cap triangulator bounds the
input to 256 corners and rejects crossing, touching or degenerate contours.
"""
import math
from fractions import Fraction

import numpy as np

from rig_models import Geometry, Mesh
from typography_caps import MAX_POINTS, _contains, _signed_area2, triangulate_rings
from vector_svg import Shape, _apply


def _source_windings(rings):
    """Validate source contours and return exact winding signs before rounding."""
    def intersects(a, b, c, d):
        if any(max(x, y) < min(z, w) or max(z, w) < min(x, y)
               for x, y, z, w in zip(a, b, c, d)):
            return False

        def turn(p, q, r):
            return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])

        def on_segment(p, q, r):
            return all(min(x, y) <= z <= max(x, y) for x, y, z in zip(p, q, r))

        abc, abd, cda, cdb = turn(a, b, c), turn(a, b, d), turn(c, d, a), turn(c, d, b)
        return ((abc * abd < 0 and cda * cdb < 0)
                or (abc == 0 and on_segment(a, b, c))
                or (abd == 0 and on_segment(a, b, d))
                or (cda == 0 and on_segment(c, d, a))
                or (cdb == 0 and on_segment(c, d, b)))

    previous = []
    exact_rings = [[tuple(Fraction(v) for v in point) for point in ring]
                   for ring in rings]
    for exact in exact_rings:
        edges = list(zip(exact, exact[1:] + exact[:1]))
        for i, (a, b) in enumerate(edges):
            for j in range(i + 2, len(edges)):
                if (i or j != len(edges) - 1) and intersects(a, b, *edges[j]):
                    raise ValueError('Self-intersecting outline.')
            if any(intersects(a, b, c, d) for c, d in previous):
                raise ValueError('Outline rings touch or cross.')
        previous.extend(edges)
    signs = []
    for ring in exact_rings:
        area2 = sum(a[0] * b[1] - a[1] * b[0]
                    for a, b in zip(ring, ring[1:] + ring[:1]))
        if area2 == 0:
            raise ValueError('Outline has no area.')
        signs.append(1 if area2 > 0 else -1)
    return signs


def extrude_shape(shape, matrix, meters_per_unit, thickness_m):
    """Return indexed Geometry for one filled Shape, or raise ValueError.

    The transform is supplied explicitly so callers can compose ancestor and
    shape matrices exactly once. Fill opacity and color do not affect geometry.
    """
    if not isinstance(shape, Shape) or shape.fill is None:
        raise ValueError('Expected one filled SVG Shape.')
    if shape.fill_rule not in ('evenodd', 'nonzero'):
        raise ValueError('Unsupported SVG fill rule.')
    for value in (meters_per_unit, thickness_m):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Scale and thickness must be finite and positive.')
    if (not isinstance(matrix, (tuple, list)) or len(matrix) != 6 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in matrix)):
        raise ValueError('Transform must contain six finite numbers.')
    a, b, c, d = map(Fraction, matrix[:4])
    determinant = a * d - b * c
    if determinant == 0:
        raise ValueError('Transform must be nonsingular.')
    if len(shape.subpaths) > MAX_POINTS // 3:
        raise ValueError('Too many SVG contours.')
    source_rings = []
    count = 0
    for subpath in shape.subpaths:
        if not subpath.closed:
            raise ValueError('Open SVG subpath cannot be extruded.')
        count += len(subpath.segments) + 1
        if count > MAX_POINTS + len(source_rings) + 1:
            raise ValueError('Too many outline points.')
        points = [subpath.start]
        for segment in subpath.segments:
            if len(segment) != 1:
                raise ValueError('Curved SVG segments are unsupported.')
            points.append(segment[0])
        if len(points) > 1 and points[-1] == points[0]:
            points.pop()
        if sum(map(len, source_rings)) + len(points) > MAX_POINTS:
            raise ValueError('Too many outline points.')
        if any(not isinstance(point, (tuple, list)) or len(point) != 2 or
               any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
               for point in points):
            raise ValueError('Invalid outline coordinate.')
        source_rings.append(points)
    signs = _source_windings(source_rings)
    rings = []
    for points in source_rings:
        ring = []
        for point in points:
            x, y = _apply(matrix, point)
            ring.append((x * meters_per_unit, -y * meters_per_unit))
        rings.append(ring)
    # Validate all contours before dropping nonzero boundaries that do not
    # change the filled region, so ignored rings cannot hide invalid geometry.
    triangulate_rings(rings)
    # Positive scale preserves winding. Flipping Y reverses the matrix orientation.
    orientation = -1 if determinant > 0 else 1
    for ring, sign in zip(rings, signs):
        if _signed_area2(ring) * orientation * sign <= 0:
            raise ValueError("Transform rounding changed outline winding.")
    if shape.fill_rule == 'nonzero':
        # A common sign change leaves zero winding sums unchanged.
        active = []
        for i, ring in enumerate(rings):
            outside = sum(signs[j] for j, other in enumerate(rings)
                          if i != j and _contains(other, ring[0]))
            if (outside == 0) != (outside + signs[i] == 0):
                active.append(ring)
        rings = active
    vertices, cap, boundaries = triangulate_rings(rings)
    n = len(vertices)
    positions = np.array([(x, y, z) for z in (0., float(thickness_m)) for x, y in vertices], dtype=float)
    faces = [[c, b, a] for a, b, c in cap]
    faces.extend([a+n, b+n, c+n] for a, b, c in cap)
    for boundary in boundaries:
        for a, b in zip(boundary, boundary[1:] + boundary[:1]):
            faces.extend(([a, b, b+n], [a, b+n, a+n]))
    if not np.isfinite(positions).all():
        raise ValueError('Extruded coordinates must be finite.')
    return Geometry([Mesh('svg-extrusion', positions, np.asarray(faces, dtype=np.int64))], [{}])
