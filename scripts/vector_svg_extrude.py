"""Straight extrusion of polygonal vector_svg shapes into native meter geometry.

The supplied matrix is the complete shape-to-output SVG transform (including
any ancestor transforms). Coordinates are transformed, scaled to meters and
flipped to Y up; the back is at Z=0 and the front is at positive thickness.
Only closed straight segments are supported. The cap triangulator bounds the
input to 256 corners and rejects crossing, touching or degenerate contours.
"""
import math

import numpy as np

from rig_models import Geometry, Mesh
from typography_caps import MAX_POINTS, _contains, _signed_area2, triangulate_rings
from vector_svg import Shape, _apply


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
    if len(shape.subpaths) > MAX_POINTS // 3:
        raise ValueError('Too many SVG contours.')
    rings = []
    count = 0
    for subpath in shape.subpaths:
        if not subpath.closed:
            raise ValueError('Open SVG subpath cannot be extruded.')
        count += len(subpath.segments) + 1
        if count > MAX_POINTS + len(rings) + 1:
            raise ValueError('Too many outline points.')
        points = [subpath.start]
        for segment in subpath.segments:
            if len(segment) != 1:
                raise ValueError('Curved SVG segments are unsupported.')
            points.append(segment[0])
        if len(points) > 1 and points[-1] == points[0]:
            points.pop()
        ring = []
        for point in points:
            x, y = _apply(matrix, point)
            ring.append((x * meters_per_unit, -y * meters_per_unit))
        rings.append(ring)
    # Validate all contours before dropping nonzero boundaries that do not
    # change the filled region, so ignored rings cannot hide invalid geometry.
    triangulate_rings(rings)
    if shape.fill_rule == 'nonzero':
        signs = [1 if _signed_area2(r) > 0 else -1 for r in rings]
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
