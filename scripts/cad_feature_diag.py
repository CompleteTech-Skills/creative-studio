"""Recover a conservative quad-dominant cage from native indexed triangles.

No vertices are welded and no subdivision surface is evaluated. Source face
winding is retained, including inconsistent or degenerate input triangles.
"""
import math
from numbers import Real

import numpy as np

from model3d_topology import _check_mesh_arrays
from rig_mesh_precision import face_vectors


def extract_subd_quad_cage(mesh, coplanar_angle_deg=15.0):
    """Return (faces, crease_edges) using original vertex and triangle indices.

    Each face is ``(vertex_loop, source_face_indices)`` with tuple values;
    loops preserve the source directed boundary. Creases are sorted undirected
    index pairs, including boundaries, nonmanifold and unsafe shared edges.
    Greedy matching ranks by normal agreement, then minimum corner sine and
    edge-length balance, with edge and face indices as deterministic ties.
    The threshold is both the maximum pair angle and the crease angle in
    degrees. Nonmanifold, reversed, degenerate and concave pairs stay unpaired.
    """
    _check_mesh_arrays(mesh)
    if (isinstance(coplanar_angle_deg, bool) or not isinstance(coplanar_angle_deg, Real)
            or not math.isfinite(coplanar_angle_deg) or not 0 <= coplanar_angle_deg <= 90):
        raise ValueError('coplanar_angle_deg must be finite and between 0 and 90')
    triangles = mesh.triangles
    if not np.isfinite(mesh.positions).all():
        raise ValueError('positions must be finite')
    if triangles.size and (np.any(triangles < 0) or np.any(triangles >= len(mesh.positions))):
        raise ValueError('triangle index outside positions')
    edges = {}
    normals = []
    crosses, _ = face_vectors(mesh.positions, triangles)
    for index, triangle in enumerate(triangles):
        a, b, c = (int(v) for v in triangle)
        n = crosses[index]
        size = np.sqrt(np.dot(n, n))
        normals.append(n / size if size > 0 else None)
        for u, v in ((a, b), (b, c), (c, a)):
            edges.setdefault(tuple(sorted((u, v))), []).append((index, u, v))

    threshold = math.cos(math.radians(coplanar_angle_deg))
    creases, candidates = set(), []
    for edge, refs in edges.items():
        if len(refs) != 2:
            creases.add(edge)
            continue
        (i, a, b), (j, c, d) = refs
        if i == j or a != d or b != c or normals[i] is None or normals[j] is None:
            creases.add(edge)
            continue
        agreement = float(np.clip(np.dot(normals[i], normals[j]), -1, 1))
        if agreement < threshold - 1e-14:
            creases.add(edge)
            continue
        # Walk the directed boundary after removing the shared edge.
        x = next(v for v in map(int, triangles[i]) if v != a and v != b)
        y = next(v for v in map(int, triangles[j]) if v != a and v != b)
        loop = (a, y, b, x)
        if len(set(loop)) != 4:
            creases.add(edge)
            continue
        average = normals[i] + normals[j]
        points = mesh.positions[list(loop)]
        if points.dtype.kind in 'iu':
            vectors = np.array([[int(points[(k + 1) % 4, j]) - int(points[k, j])
                                 for j in range(3)] for k in range(4)], dtype=np.longdouble)
        else:
            points = points.astype(np.longdouble)
            with np.errstate(over='ignore', invalid='ignore'):
                vectors = np.roll(points, -1, axis=0) - points
            if not np.isfinite(vectors).all():
                points = points / 2
                vectors = np.roll(points, -1, axis=0) - points
        scale = np.max(np.abs(vectors))
        if scale == 0:
            creases.add(edge)
            continue
        vectors = vectors / scale
        lengths = [np.sqrt(np.dot(v, v)) for v in vectors]
        if min(lengths) == 0:
            creases.add(edge)
            continue
        corners = [float(np.dot(np.cross(vectors[k - 1], vectors[k]), average) /
                         (lengths[k - 1] * lengths[k] * np.sqrt(np.dot(average, average))))
                   for k in range(4)]
        if min(corners) <= 1e-12:
            creases.add(edge)
            continue
        quality = (min(corners), float(min(lengths) / max(lengths)))
        candidates.append((-agreement, -quality[0], -quality[1], edge, i, j, loop))

    used, paired = set(), {}
    for _, _, _, _, i, j, loop in sorted(candidates):
        if i not in used and j not in used:
            used.update((i, j))
            paired[min(i, j)] = (loop, (min(i, j), max(i, j)))
    faces = []
    for i, tri in enumerate(triangles):
        if i in paired:
            faces.append(paired[i])
        elif i not in used:
            faces.append((tuple(int(v) for v in tri), (i,)))
    return faces, sorted(creases)
