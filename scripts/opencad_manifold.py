"""Indexed solid measurements for native meshes in meters.

A closed, consistently wound 2-manifold is necessary but not sufficient for
an embedded solid: self-intersections are not tested. Volumes are algebraic,
so nesting and reversed shells are not interpreted as material occupancy.
"""
from collections import defaultdict
from fractions import Fraction
import math

import numpy as np

from model3d_topology import topology_report, _exact_closed_volume6


def _finite_volume(exact):
    """Convert an exact volume, rejecting overflow and nonzero underflow."""
    try:
        value = float(exact)
    except OverflowError:
        return None
    if not math.isfinite(value) or (exact and value == 0):
        return None
    return value


def solid_measure_report(mesh, limits=None):
    """Return topology and per-face-component Euler and signed volume data.

    Vertices are indexed, never welded. Vertex links must be a single cycle
    (interior) or path (boundary); shells touching at a vertex fail this test.
    Volume is available only for closed, nondegenerate, consistently wound
    2-manifolds and is computed with a local origin in exact input arithmetic,
    then converted to a finite float in cubic meters. Input validation and
    resource limits are those of topology_report.
    """
    topology = topology_report(mesh, limits=limits)
    triangles = mesh.triangles
    components = topology['face_components']
    face_component = {face: i for i, group in enumerate(components) for face in group}
    vertices = [set() for _ in components]
    edges = [set() for _ in components]
    links = defaultdict(list)
    for face, triangle in enumerate(triangles):
        a, b, c = (int(v) for v in triangle)
        index = face_component[face]
        vertices[index].update((a, b, c))
        for v, x, y in ((a, b, c), (b, c, a), (c, a, b)):
            links[v].append((x, y))
            edges[index].add(tuple(sorted((v, x))))

    bad_vertices = set()
    for vertex, pairs in links.items():
        neighbors = defaultdict(list)
        for a, b in pairs:
            neighbors[a].append(b)
            neighbors[b].append(a)
        degrees = [len(n) for n in neighbors.values()]
        seen = set()
        stack = [next(iter(neighbors))]
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(neighbors[current])
        if (len(seen) != len(neighbors) or any(d not in (1, 2) for d in degrees)
                or degrees.count(1) not in (0, 2)):
            bad_vertices.add(vertex)

    boundary = {tuple(edge) for edge in topology['boundary_edges']}
    nonmanifold = {tuple(edge) for edge in topology['nonmanifold_edges']}
    inconsistent = {tuple(edge) for edge in topology['inconsistent_edges']}
    degenerate = set(topology['degenerate_faces'])
    duplicates = topology['duplicate_faces']
    results = []
    exact_total = Fraction(0)
    for i, faces in enumerate(components):
        reasons = []
        if edges[i] & boundary:
            reasons.append('boundary edges: shell is open')
        if edges[i] & nonmanifold:
            reasons.append('nonmanifold edges')
        if vertices[i] & bad_vertices:
            reasons.append('nonmanifold vertex fans')
        if degenerate.intersection(faces):
            reasons.append('degenerate faces')
        if edges[i] & inconsistent:
            reasons.append('inconsistent winding')
        # Duplicate faces can form a topological double cover of zero thickness.
        face_keys = [tuple(sorted(int(v) for v in triangles[f])) for f in faces]
        if duplicates and len(set(face_keys)) != len(face_keys):
            reasons.append('duplicate faces')
        value = None
        if not reasons:
            vertex_ids, inverse = np.unique(triangles[faces], return_inverse=True)
            local_triangles = inverse.reshape(-1, 3)
            exact = Fraction(_exact_closed_volume6(mesh.positions[vertex_ids], local_triangles), 6)
            value = _finite_volume(exact)
            if value is None:
                reasons.append('volume outside finite floating-point range')
            else:
                exact_total += exact
        results.append(dict(faces=len(faces), vertices=len(vertices[i]), edges=len(edges[i]),
                            euler_characteristic=len(vertices[i]) - len(edges[i]) + len(faces),
                            signed_volume_m3=value, unavailable_reasons=reasons))
    total = None
    total_unavailable_reason = None
    if all(part['signed_volume_m3'] is not None for part in results):
        total = _finite_volume(exact_total)
        if total is None:
            total_unavailable_reason = 'total volume outside finite floating-point range'
    else:
        total_unavailable_reason = 'one or more component volumes are unavailable'
    return dict(kind='opencad-solid-measures', schema_version=1, topology=topology,
                nonmanifold_vertices=sorted(bad_vertices), components=results,
                signed_volume_m3=total, total_unavailable_reason=total_unavailable_reason)
