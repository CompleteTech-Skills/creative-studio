"""Split disconnected incident triangle fans without changing surface geometry.

This operation does not repair non-manifold edges, slivers or T-junctions.
Only edges with exactly two incident triangles connect fans.
"""
from collections import defaultdict

import numpy as np

from model3d_topology import _check, _check_output, _edges, _select
from rig_models import Mesh


def split_pinched_vertices(mesh: Mesh, *, limits=None):
    """Return (copied mesh, number of vertex splits), in stable index order.

The earliest incident fan retains the original vertex. Additional fans get
one vertex apiece, ordered by original vertex and first incident face. All
indexed attributes and morph deltas are copied from their source vertices.
    """
    limits = _check(mesh, limits)
    incident = defaultdict(set)
    for face, triangle in enumerate(mesh.triangles):
        for vertex in triangle:
            incident[int(vertex)].add(face)

    neighbors = defaultdict(list)
    for (a, b), refs in _edges(mesh.triangles).items():
        if len(refs) == 2 and refs[0][0] != refs[1][0]:
            first, second = refs[0][0], refs[1][0]
            for vertex in (a, b):
                neighbors[vertex, first].append(second)
                neighbors[vertex, second].append(first)

    splits = []
    for vertex in sorted(incident):
        remaining = incident[vertex].copy()
        first_fan = True
        for start in sorted(incident[vertex]):
            if start not in remaining:
                continue
            remaining.remove(start)
            stack = [start]
            fan = []
            while stack:
                face = stack.pop()
                fan.append(face)
                for other in neighbors[vertex, face]:
                    if other in remaining:
                        remaining.remove(other)
                        stack.append(other)
            if first_fan:
                first_fan = False
            else:
                splits.append((vertex, fan))

    count = len(splits)
    _check_output(mesh, limits, vertices=len(mesh.positions) + count,
                  triangle_dtype=np.dtype(np.int64))
    vertex_ids = np.arange(len(mesh.positions) + count, dtype=np.int64)
    triangles = mesh.triangles.astype(np.int64, copy=True)
    for offset, (vertex, faces) in enumerate(splits, len(mesh.positions)):
        vertex_ids[offset] = vertex
        for face in faces:
            triangles[face, triangles[face] == vertex] = offset
    return _select(mesh, vertex_ids, triangles), count
