"""Read-only edge protection for a later seam-constrained collapse stage.

Edges are indexed pairs within one Mesh primitive. Coincidence means exact
position equality, not a tolerance-based weld; UV values are compared exactly.
Results are sorted edge keys mapping to sorted reason tuples. Ambiguous
geometric incidence and degenerate faces are protected conservatively.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from model3d_topology import _check
from rig_errors import require
from rig_mesh_precision import face_vectors


def protected_edges(mesh, crease_angle_deg=35.0, lock_uv_seams=True,
                    lock_boundaries=True, *, limits=None):
    """Classify protected indexed edges without changing or welding the mesh.

    Boundary locking refers to indexed open edges, including split UV edges.
    UV seam locking independently compares the endpoint UVs of exactly two
    coincident geometric edge incidences. Three or more incidences are
    nonmanifold/ambiguous and always protected. Creases are compared across
    exactly two incidences, including split vertices. A single Mesh is one
    primitive and one material; this function does not infer face materials.
    """
    budget = _check(mesh, limits)
    require(type(crease_angle_deg) in (int, float) and math.isfinite(crease_angle_deg)
            and 0 <= crease_angle_deg <= 180, 'MODEL3D_DECIMATE', 'Invalid crease angle.')
    require(type(lock_uv_seams) is bool and type(lock_boundaries) is bool,
            'MODEL3D_DECIMATE', 'Edge locks must be booleans.')
    # Account for Python dictionaries, edge/position tuples, reasons, face
    # vectors and temporary arrays, in addition to all native mesh arrays.
    array_bytes = mesh.positions.nbytes + mesh.triangles.nbytes
    array_bytes += sum(a.nbytes for a in mesh.attributes.values())
    array_bytes += sum(a.nbytes for target in mesh.morphs.values() for a in target.values())
    estimate = array_bytes * 4 + len(mesh.positions) * 512 + len(mesh.triangles) * 4096
    require(estimate <= budget['memory_bytes'], 'MODEL3D_DECIMATE_LIMIT',
            'Edge protection working set exceeds memory budget.')

    positions, triangles = mesh.positions, mesh.triangles
    uv = mesh.attributes.get('TEXCOORD_0')
    normals, _ = face_vectors(positions, triangles)
    lengths = np.linalg.norm(normals, axis=1)
    indexed = defaultdict(list)
    geometric = defaultdict(list)
    for fi, face in enumerate(triangles):
        for i in range(3):
            a, b = int(face[i]), int(face[(i + 1) % 3])
            edge = (min(a, b), max(a, b))
            pa, pb = tuple(positions[a]), tuple(positions[b])
            key = (pa, pb) if pa <= pb else (pb, pa)
            indexed[edge].append(fi)
            geometric[key].append((edge, fi, a, b))

    reasons = defaultdict(set)
    for edge, faces in indexed.items():
        if lock_boundaries and len(faces) == 1:
            reasons[edge].add('boundary')
        if len(faces) > 2 or len(faces) != len(set(faces)):
            reasons[edge].add('nonmanifold')
        if edge[0] == edge[1] or any(lengths[f] == 0 for f in faces):
            reasons[edge].add('degenerate')

    for key, refs in geometric.items():
        if len(refs) > 2 or (len(refs) == 2 and refs[0][1] == refs[1][1]):
            for edge, _, _, _ in refs:
                reasons[edge].add('nonmanifold')
            continue
        if len(refs) != 2 or key[0] == key[1]:
            continue
        (edge1, f1, a1, b1), (edge2, f2, a2, b2) = refs
        if lengths[f1] and lengths[f2]:
            dot = float(np.dot(normals[f1], normals[f2]) / (lengths[f1] * lengths[f2]))
            angle = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
            if angle + 1e-10 >= crease_angle_deg:
                reasons[edge1].add('crease')
                reasons[edge2].add('crease')
        if lock_uv_seams and uv is not None and edge1 != edge2:
            def endpoints(a, b):
                return (tuple(uv[a]), tuple(uv[b])) if tuple(positions[a]) == key[0] else (tuple(uv[b]), tuple(uv[a]))
            if endpoints(a1, b1) != endpoints(a2, b2):
                reasons[edge1].add('uv_seam')
                reasons[edge2].add('uv_seam')

    return {edge: tuple(sorted(reasons[edge])) for edge in sorted(reasons) if reasons[edge]}
