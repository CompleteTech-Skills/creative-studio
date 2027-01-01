"""Bounded metric bevels for simple convex SVG badge outlines."""
import math

import numpy as np

from rig_models import Geometry, Mesh
from typography_caps import triangulate_rings
from vector_svg import Shape
from vector_svg_extrude import extrude_shape


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _inset_convex(ring, distance):
    """Offset a CCW polygon inward by a Euclidean distance."""
    count = len(ring)
    edges = []
    normals = []
    for a, b in zip(ring, ring[1:] + ring[:1]):
        edge = (b[0] - a[0], b[1] - a[1])
        length = math.hypot(*edge)
        if not math.isfinite(length) or length == 0:
            raise ValueError('Bevel inset has a collapsed edge.')
        edges.append(edge)
        normals.append((-edge[1] / length, edge[0] / length))

    for i in range(count):
        before, after = edges[i - 1], edges[i]
        turn = _cross(before, after)
        scale = math.hypot(*before) * math.hypot(*after)
        if turn <= 1e-10 * scale:
            raise ValueError('Bevel outline must be strictly convex without near-collinear corners.')

    inset = []
    for i, point in enumerate(ring):
        previous_normal, next_normal = normals[i - 1], normals[i]
        first = (point[0] + distance * previous_normal[0],
                 point[1] + distance * previous_normal[1])
        second = (point[0] + distance * next_normal[0],
                  point[1] + distance * next_normal[1])
        denominator = _cross(edges[i - 1], edges[i])
        parameter = _cross((second[0] - first[0], second[1] - first[1]), edges[i]) / denominator
        candidate = (first[0] + parameter * edges[i - 1][0],
                     first[1] + parameter * edges[i - 1][1])
        if not all(math.isfinite(value) for value in candidate):
            raise ValueError('Bevel inset collapsed or exceeded the supported range.')
        inset.append(candidate)

    # An inward offset of a convex polygon must remain at least the requested
    # distance from every source edge. This catches offsets past the inradius.
    tolerance = max(1e-12, distance * 1e-10)
    for point in inset:
        for start, edge, normal in zip(ring, edges, normals):
            signed_distance = ((point[0] - start[0]) * normal[0]
                               + (point[1] - start[1]) * normal[1])
            if signed_distance < distance - tolerance:
                raise ValueError('Bevel inset collapsed inside the outline.')
    try:
        vertices, _faces, _boundaries = triangulate_rings([inset])
    except ValueError as exc:
        raise ValueError('Bevel inset collapsed or became invalid.') from exc
    if len(vertices) != count:
        raise ValueError('Bevel inset collapsed.')
    return vertices


def bevel_shape(shape, matrix, meters_per_unit, thickness_m, bevel_m, *,
                curve_tolerance_m=None, unsupported_features=()):
    """Return native Geometry for one convex, hole-free filled SVG badge.

    A zero metric bevel delegates to ``extrude_shape`` exactly. Positive
    bevels use an inward Euclidean offset at each cap and two shared-index
    bevel bands. Bevel depth must be less than half the total thickness.
    """
    if type(bevel_m) not in (int, float) or not math.isfinite(bevel_m) or bevel_m < 0:
        raise ValueError('Bevel must be finite and nonnegative.')
    if bevel_m == 0:
        return extrude_shape(shape, matrix, meters_per_unit, thickness_m,
                             curve_tolerance_m=curve_tolerance_m,
                             unsupported_features=unsupported_features)
    if not isinstance(shape, Shape) or len(shape.subpaths) != 1:
        raise ValueError('Beveled SVG badge must have one contour and no holes.')
    if type(thickness_m) not in (int, float) or not math.isfinite(thickness_m) or thickness_m <= 0:
        raise ValueError('Thickness must be finite and positive.')
    if bevel_m * 2 >= thickness_m:
        raise ValueError('Bevel is excessive for the extrusion thickness.')

    base = extrude_shape(shape, matrix, meters_per_unit, thickness_m,
                         curve_tolerance_m=curve_tolerance_m,
                         unsupported_features=unsupported_features)
    base_mesh = base.meshes[0]
    n = len(base_mesh.positions) // 2
    # The straight owner has already applied the full affine transform, meter
    # conversion and Y flip. Normalize its boundary to CCW for offset math.
    _vertices, _cap, boundaries = triangulate_rings([base_mesh.positions[:n, :2].tolist()])
    boundary = boundaries[0]
    outer = [tuple(float(v) for v in base_mesh.positions[index, :2]) for index in boundary]
    if len(outer) != n:
        raise ValueError('Unsupported bevel outline topology.')
    inset = _inset_convex(outer, float(bevel_m))
    _cap_vertices, cap, cap_boundaries = triangulate_rings([inset])
    if len(cap_boundaries) != 1 or len(cap_boundaries[0]) != n:
        raise ValueError('Bevel inset changed outline topology.')

    positions = np.asarray(
        [(x, y, z) for ring, z in ((inset, 0.0), (outer, bevel_m),
                                   (outer, thickness_m - bevel_m), (inset, thickness_m))
         for x, y in ring], dtype=float)
    faces = []
    # Back and front cap triangles have opposing normals.
    faces.extend([[c, b, a] for a, b, c in cap])
    faces.extend([[a + 3*n, b + 3*n, c + 3*n] for a, b, c in cap])
    for a, b in zip(range(n), list(range(1, n)) + [0]):
        # Back bevel, straight wall, front bevel; every neighboring band uses
        # the same indexed ring vertices so all edges have exactly two faces.
        faces.extend(([a, b, b+n], [a, b+n, a+n]))
        faces.extend(([a+n, b+n, b+2*n], [a+n, b+2*n, a+2*n]))
        faces.extend(([a+2*n, b+2*n, b+3*n], [a+2*n, b+3*n, a+3*n]))
    if not np.isfinite(positions).all():
        raise ValueError('Beveled coordinates must be finite.')
    return Geometry([Mesh('svg-bevel', positions, np.asarray(faces, dtype=np.int64))], base.materials)
