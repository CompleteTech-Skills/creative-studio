"""Extract bounded, closed isosurfaces from sampled scalar fields.

The fixed Freudenthal decomposition gives every cube face one globally
consistent diagonal. This resolves face saddles deterministically, including
when adjacent cubes visit the same face from opposite sides. Vertices are
cached by their pair of grid samples, so all tetrahedra and cubes share edge
crossings.
"""
import itertools
import math

import numpy as np

MAX_TRIANGLES = 2_000_000
MAX_AXIS = 128


def extract_isosurface(field, bounds, *, level=0.0, max_triangles=MAX_TRIANGLES):
    """Return ``(vertices, faces)`` for a closed level set in a uniform grid.

    ``field`` is indexed ``[x, y, z]`` and ``bounds`` is ``(minimum,
    maximum)``. Each axis needs at least two samples; coordinates are mapped
    linearly to the inclusive bounds. Non-finite samples make their cells
    unsupported. Unsupported cells are omitted, and the result is rejected
    if that omission leaves a boundary or non-manifold edge.

    The zero set must be strictly inside the sampled domain. This prevents
    silently capping a surface at a grid boundary. The triangle budget is
    checked before each face is emitted.
    """
    values = np.asarray(field, dtype=np.float64)
    limits = np.asarray(bounds, dtype=np.float64)
    if (values.ndim != 3 or any(n < 2 or n > MAX_AXIS for n in values.shape)
            or limits.shape != (2, 3) or not np.isfinite(limits).all()
            or np.any(limits[1] <= limits[0])):
        raise ValueError('invalid field shape or bounds')
    if (isinstance(level, (bool, np.bool_)) or not isinstance(level, (int, float, np.integer, np.floating))
            or not math.isfinite(float(level))):
        raise ValueError('level must be finite')
    if (isinstance(max_triangles, (bool, np.bool_)) or not isinstance(max_triangles, (int, np.integer))
            or not 1 <= int(max_triangles) <= MAX_TRIANGLES):
        raise ValueError('invalid triangle budget')
    level = float(level)
    max_triangles = int(max_triangles)
    if np.isinf(values).any():
        raise ValueError('field contains infinite samples')
    values = values - level
    axes = [np.linspace(limits[0, d], limits[1, d], values.shape[d]) for d in range(3)]

    vertices, faces, edge_cache = [], [], {}
    # The 6 tetrahedra are the six permutations of the path from 000 to 111.
    tetrahedra = []
    for order in itertools.permutations(range(3)):
        point = [0, 0, 0]
        corners = [(0, 0, 0)]
        for axis in order:
            point[axis] = 1
            corners.append(tuple(point))
        tetrahedra.append(tuple(corners))

    def crossing(a, b):
        key = (a, b) if a < b else (b, a)
        found = edge_cache.get(key)
        if found is None:
            va, vb = values[a], values[b]
            denom = va - vb
            if denom == 0:
                raise ValueError('iso-level crosses a flat grid edge')
            t = va / denom
            p = tuple(float(axes[d][a[d]] + t * (axes[d][b[d]] - axes[d][a[d]]))
                      for d in range(3))
            found = len(vertices)
            edge_cache[key] = found
            vertices.append(p)
        return found

    def emit(tri, inside, outside):
        if len(faces) >= max_triangles:
            raise ValueError('triangle budget exceeded')
        p = np.asarray([vertices[i] for i in tri])
        in_center = np.mean([[axes[d][q[d]] for d in range(3)] for q in inside], axis=0)
        out_center = np.mean([[axes[d][q[d]] for d in range(3)] for q in outside], axis=0)
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(normal, out_center - in_center) < 0:
            tri = (tri[0], tri[2], tri[1])
        faces.append(tri)

    for base in itertools.product(*(range(n - 1) for n in values.shape)):
        for tetra in tetrahedra:
            cell = [tuple(base[d] + corner[d] for d in range(3)) for corner in tetra]
            sample = np.array([values[q] for q in cell])
            if not np.isfinite(sample).all():
                continue
            # Treat exact-zero samples as outside. Edge interpolation then
            # lands exactly on that shared sample and stays deterministic.
            inside = [q for q, value in zip(cell, sample) if value < 0]
            outside = [q for q, value in zip(cell, sample) if value >= 0]
            if not inside or not outside:
                continue
            if len(inside) == 1:
                emit(tuple(crossing(inside[0], q) for q in outside), inside, outside)
            elif len(outside) == 1:
                emit(tuple(crossing(q, outside[0]) for q in inside), inside, outside)
            else:
                a, b = inside
                c, d = outside
                ac, ad = crossing(a, c), crossing(a, d)
                bc, bd = crossing(b, c), crossing(b, d)
                emit((ac, ad, bd), inside, outside)
                emit((ac, bd, bc), inside, outside)

    if not faces:
        raise ValueError('field has no supported closed isosurface')
    points = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    edges = {}
    for face in triangles:
        for a, b in zip(face, np.roll(face, -1)):
            a, b = int(a), int(b)
            key = (min(a, b), max(a, b))
            edges.setdefault(key, []).append(a < b)
    if any(len(refs) != 2 or refs[0] == refs[1] for refs in edges.values()):
        raise ValueError('incomplete or non-manifold isosurface')
    # Translate before summing to reduce cancellation for off-origin bounds.
    local = points - points[0]
    volume6 = math.fsum(float(np.dot(local[a], np.cross(local[b], local[c])))
                        for a, b, c in triangles)
    if not math.isfinite(volume6) or volume6 == 0:
        raise ValueError('isosurface has zero or invalid signed volume')
    if volume6 < 0:
        triangles[:, [1, 2]] = triangles[:, [2, 1]]
    return points, triangles
