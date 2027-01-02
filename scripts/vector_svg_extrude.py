"""Straight extrusion of polygonal vector_svg shapes into native meter geometry.

The supplied matrix is the complete shape-to-output SVG transform (including
any ancestor transforms). Coordinates are transformed, scaled to meters and
flipped to Y up; the back is at Z=0 and the front is at positive thickness.
Curves require an explicit output-meter tolerance and are flattened under the
same 256-corner cap as straight contours. The cap triangulator rejects
crossing, touching or degenerate contours.
"""
import math
from fractions import Fraction

import numpy as np

from rig_models import Geometry, Mesh
from typography_caps import MAX_POINTS, _containers, _validate_rings, triangulate_rings
from vector_svg import Shape, _apply, flatten


def _source_topology(exact_rings):
    """Validate source contours and return exact winding signs and nesting before rounding."""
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
    return signs, _containers(exact_rings)


def extrude_shape(shape, matrix, meters_per_unit, thickness_m, *, curve_tolerance_m=None,
                  unsupported_features=()):
    """Return indexed Geometry for one filled Shape, or raise ValueError.

    The transform is supplied explicitly so callers can compose ancestor and
    shape matrices exactly once. Fill opacity and color do not affect geometry.
    Clips are unsupported: callers traversing groups must reject any shape
    beneath a clipped ancestor, since an isolated Shape has no parent link.
    Curves require ``curve_tolerance_m``, the maximum flattening error in
    output meters; omitting it retains the straight-only contract. Pass the
    reader's ``SvgDocument.unsupported`` entries so clipped paths are rejected.
    """
    if not isinstance(shape, Shape) or shape.fill is None:
        raise ValueError('Expected one filled SVG Shape.')
    if shape.clip is not None:
        raise ValueError('Clipped SVG shapes cannot be extruded.')
    if shape.fill_rule not in ('evenodd', 'nonzero'):
        raise ValueError('Unsupported SVG fill rule.')
    if any(getattr(feature, 'feature', feature) == 'clip-path'
           for feature in unsupported_features):
        raise ValueError('Clipped SVG geometry cannot be extruded.')
    for value in (meters_per_unit, thickness_m):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Scale and thickness must be finite and positive.')
    if (not isinstance(matrix, (tuple, list)) or len(matrix) != 6 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in matrix)):
        raise ValueError('Transform must contain six finite numbers.')
    if curve_tolerance_m is not None and (
            type(curve_tolerance_m) not in (int, float) or
            not math.isfinite(curve_tolerance_m) or curve_tolerance_m <= 0):
        raise ValueError('Curve tolerance must be finite and positive.')
    exact_matrix = tuple(map(Fraction, matrix))
    scale = Fraction(meters_per_unit)
    a, b, c, d = exact_matrix[:4]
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
        curved = any(len(segment) != 1 for segment in subpath.segments)
        if curved and curve_tolerance_m is None:
            raise ValueError('Curved SVG segments are unsupported without curve_tolerance_m.')
        if any(len(segment) not in (1, 3) for segment in subpath.segments):
            raise ValueError('Unsupported SVG segment.')
        if curved:
            # flatten() measures its fixed 0.1-unit tolerance after this linear
            # transform. Scale it so that 0.1 output units equal the requested
            # maximum error in meters; translation has no bearing on precision.
            try:
                factor = float(meters_per_unit) * .1 / float(curve_tolerance_m)
            except OverflowError as exc:
                raise ValueError('Curve tolerance is outside the supported range.') from exc
            if not math.isfinite(factor):
                raise ValueError('Curve tolerance is outside the supported range.')
            precision_matrix = tuple(float(v) * factor for v in exact_matrix[:4]) + (0., 0.)
            if not all(math.isfinite(v) for v in precision_matrix):
                raise ValueError('Curve tolerance is outside the supported range.')
            points, _corners = flatten(subpath, precision_matrix)
        else:
            points = [subpath.start]
            points.extend(segment[0] for segment in subpath.segments)
        count += len(points)
        if count > MAX_POINTS + len(source_rings) + 1:
            raise ValueError('Curve subdivision exceeds the outline point budget.')
        if len(points) > 1 and points[-1] == points[0]:
            points.pop()
        if sum(map(len, source_rings)) + len(points) > MAX_POINTS:
            raise ValueError('Too many outline points.')
        if any(not isinstance(point, (tuple, list)) or len(point) != 2 or
               any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
               for point in points):
            raise ValueError('Invalid outline coordinate.')
        source_rings.append([tuple(map(Fraction, point)) for point in points])
    signs, containers = _source_topology(source_rings)
    rings = []
    for points in source_rings:
        ring = []
        for point in points:
            # Round only once, after cancellation, translation and conversion to meters.
            x, y = _apply(exact_matrix, point)
            try:
                ring.append((float(x * scale), float(-y * scale)))
            except OverflowError as exc:
                raise ValueError('Invalid outline coordinate.') from exc
        rings.append(ring)
    # Validate every boundary before nonzero fill can discard any of them.
    rings, areas, transformed_containers = _validate_rings(rings)
    if transformed_containers != containers:
        raise ValueError('Transform rounding changed outline nesting.')
    # Positive scale preserves winding. Flipping Y reverses the matrix orientation.
    orientation = -1 if determinant > 0 else 1
    for area, sign in zip(areas, signs):
        if area * orientation * sign <= 0:
            raise ValueError("Transform rounding changed outline winding.")
    if shape.fill_rule == 'nonzero':
        # A common sign change leaves zero winding sums unchanged.
        active = []
        for i, ring in enumerate(rings):
            outside = sum(signs[j] for j in containers[i])
            if (outside == 0) != (outside + signs[i] == 0):
                active.append(ring)
        rings = active
    vertices, cap, boundaries = triangulate_rings(rings)
    n = len(vertices)
    positions = np.array([(x, y, z) for z in (0., float(thickness_m)) for x, y in vertices], dtype=float)
    # Keep the triangulator's subtraction origin so rounding cannot erase the back normal.
    faces = [[a, c, b] for a, b, c in cap]
    faces.extend([a+n, b+n, c+n] for a, b, c in cap)
    for boundary in boundaries:
        for a, b in zip(boundary, boundary[1:] + boundary[:1]):
            faces.extend(([a, b, b+n], [a, b+n, a+n]))
    if not np.isfinite(positions).all():
        raise ValueError('Extruded coordinates must be finite.')
    return Geometry([Mesh('svg-extrusion', positions, np.asarray(faces, dtype=np.int64))], [{}])
