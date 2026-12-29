"""Bounded topology measurements on original polygon loops.

This audit uses indices, not positions: it does not weld vertices, inspect
geometry, recover quads from triangles, or test orientation or intersections.
"""
from numbers import Integral

MAX_VERTICES = 1_000_000
MAX_POLYGONS = 1_000_000
MAX_CORNERS = 1_000_000
MAX_FACE_CORNERS = 256


def audit_quad_quality(vertex_count, faces):
    """Measure a polygon cage given a vertex count and finite sequences of loops.

    Each loop contains 3..256 distinct integer indices in [0, vertex_count).
    EditableMesh.faces can be supplied directly with len(source_positions).
    Boundary vertices touch an edge used by one face. A non-manifold vertex
    has a disconnected incident face fan, an edge used by more than two faces,
    or a boundary edge count other than zero or two. Isolated vertices are
    reported separately. Only used, manifold, non-boundary vertices enter the
    interior valence-four ratio and poles; valence counts distinct edge
    neighbors. Both ratios are 0.0 when their denominator is empty. Lists are
    sorted and independent of face order. Invalid or oversized inputs raise
    ValueError before unbounded iteration or allocation.
    """
    if (not isinstance(vertex_count, Integral) or isinstance(vertex_count, bool)
            or not 0 <= vertex_count <= MAX_VERTICES):
        raise ValueError('Invalid vertex count')
    if not isinstance(faces, (list, tuple)) or len(faces) > MAX_POLYGONS:
        raise ValueError('Expected bounded polygon loops')

    corners = 0
    for face in faces:
        if not isinstance(face, (list, tuple)) or not 3 <= len(face) <= MAX_FACE_CORNERS:
            raise ValueError('Invalid polygon loop')
        corners += len(face)
        if corners > MAX_CORNERS:
            raise ValueError('Corner budget exceeded')

    edges = {}
    incident = {}
    parent = []
    rank = []
    quads = 0
    for face in faces:
        if any(not isinstance(v, Integral) or isinstance(v, bool)
               or not 0 <= v < vertex_count for v in face):
            raise ValueError('Invalid polygon index')
        loop = tuple(int(v) for v in face)
        if len(set(loop)) != len(loop):
            raise ValueError('Repeated polygon index')
        quads += len(loop) == 4
        nodes = {}
        for v in loop:
            node = len(parent)
            parent.append(node)
            rank.append(0)
            nodes[v] = node
            incident.setdefault(v, []).append(node)
        for a, b in zip(loop, loop[1:] + loop[:1]):
            edge = (min(a, b), max(a, b))
            edges.setdefault(edge, []).append((nodes[edge[0]], nodes[edge[1]]))

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        a, b = root(a), root(b)
        if a != b:
            if rank[a] < rank[b]:
                a, b = b, a
            parent[b] = a
            if rank[a] == rank[b]:
                rank[a] += 1

    valence = {v: 0 for v in incident}
    boundary_count = {v: 0 for v in incident}
    nonmanifold = set()
    nonmanifold_edges = []
    for (a, b), refs in edges.items():
        valence[a] += 1
        valence[b] += 1
        if len(refs) == 1:
            boundary_count[a] += 1
            boundary_count[b] += 1
        elif len(refs) > 2:
            nonmanifold_edges.append([a, b])
            nonmanifold.update((a, b))
        for left, right in refs[1:]:
            union(refs[0][0], left)
            union(refs[0][1], right)
    for v, nodes in incident.items():
        if boundary_count[v] not in (0, 2) or len({root(n) for n in nodes}) != 1:
            nonmanifold.add(v)
    boundary = sorted(v for v in incident if boundary_count[v])
    interior = [v for v in incident if not boundary_count[v] and v not in nonmanifold]
    poles = sorted(v for v in interior if valence[v] != 4)
    nonmanifold_edges.sort()
    return dict(polygon_count=len(faces), quad_fraction=quads / len(faces) if faces else 0.0,
                boundary_vertices=boundary, isolated_vertices=sorted(set(range(vertex_count)) - incident.keys()),
                interior_valence_four_ratio=(len(interior) - len(poles)) / len(interior) if interior else 0.0,
                singularity_poles=poles, nonmanifold_edges=nonmanifold_edges,
                nonmanifold_edge_count=len(nonmanifold_edges),
                nonmanifold_vertices=sorted(nonmanifold), nonmanifold_vertex_count=len(nonmanifold))
