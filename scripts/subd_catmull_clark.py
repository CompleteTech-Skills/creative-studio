"""Bounded Catmull-Clark refinement of editable polygon control cages.

Creases map undirected pairs of control indices to nonnegative sharpness. Each
refinement consumes one unit of sharpness; boundary edges are always sharp.
At vertices, the second and third strongest incident weights blend the smooth,
crease and corner masks respectively; a single sharp edge is a smooth dart.
Output quads retain shared control indices. Their render triangles use the
same fixed diagonal, so nonplanar refined quads can use the native mesh builder.
UVs and other render attributes are not interpolated.
"""
from collections import defaultdict
import math
import numbers

import numpy as np

from model3d_primitives import EditableMesh, editable_mesh, _limits
from rig_errors import require


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _admit(v, e, f, corners, mode, limits, *, rendered=None, triangles=None):
    # Conservative allowance for Python incidence dictionaries, lists, numeric
    # work arrays, both generations, and the native triangulation/validation.
    if rendered is None:
        rendered = 6 * f if mode == 'flat' else v
    if triangles is None:
        triangles = 2 * f
    memory = 2048 * (v + e + f + corners) + 512 * rendered
    require(v <= limits['vertices'] and rendered <= limits['vertices']
            and triangles <= limits['triangles'] and memory <= limits['memory_bytes'],
            'MODEL3D_TOPOLOGY_LIMIT', 'Subdivision exceeds vertex, triangle or working memory budget.')


def _topology(faces, count):
    edges = {}
    incident = [[] for _ in range(count)]
    for fi, face in enumerate(faces):
        for a, b in zip(face, face[1:] + face[:1]):
            key = _edge(a, b)
            edges.setdefault(key, []).append((fi, a, b))
            incident[a].append(fi)
    neighbors = [[] for _ in range(count)]
    graph = [defaultdict(list) for _ in range(count)]
    for (a, b), refs in edges.items():
        require(len(refs) <= 2, 'MODEL3D_TOPOLOGY', 'An edge has more than two incident faces.')
        if len(refs) == 2:
            require(refs[0][1:] == refs[1][1:][::-1], 'MODEL3D_TOPOLOGY', 'Inconsistent face winding.')
            x, y = refs[0][0], refs[1][0]
            for vertex in (a, b):
                graph[vertex][x].append(y)
                graph[vertex][y].append(x)
        neighbors[a].append(b); neighbors[b].append(a)
    for vertex, fs in enumerate(incident):
        require(bool(fs), 'MODEL3D_TOPOLOGY', 'Unused vertices are ambiguous.')
        boundary = sum(len(edges[_edge(vertex, n)]) == 1 for n in neighbors[vertex])
        require(boundary in (0, 2), 'MODEL3D_TOPOLOGY', 'Nonmanifold vertex boundary.')
        seen = {fs[0]}; stack = [fs[0]]
        while stack:
            for nxt in graph[vertex][stack.pop()]:
                if nxt not in seen:
                    seen.add(nxt); stack.append(nxt)
        require(len(seen) == len(fs), 'MODEL3D_TOPOLOGY', 'Disconnected vertex fan.')
    return edges, incident, neighbors


def subdivide(cage, *, levels=1, creases=None, limits=None):
    """Return an EditableMesh after deterministic polygon subdivision.

    ``levels`` is a nonnegative integer. Crease keys are original control-edge
    index pairs, with finite nonnegative real weights. Invalid topology and
    crease specifications raise RigError. Budgets are checked before allocating
    each projected level, including native output and conservative temporaries.
    """
    require(isinstance(cage, EditableMesh), 'MODEL3D_PARAMETER', 'Expected an EditableMesh.')
    require(isinstance(levels, int) and not isinstance(levels, bool) and levels >= 0,
            'MODEL3D_PARAMETER', 'levels must be a nonnegative integer.')
    bounds = _limits(limits)
    positions, faces = cage.source_positions, cage.faces
    require(isinstance(positions, np.ndarray) and positions.ndim == 2
            and positions.shape[1] == 3 and positions.dtype.kind in 'iuf',
            'MODEL3D_TOPOLOGY', 'Expected a real numeric Nx3 array of control positions.')
    require(isinstance(faces, (tuple, list)) and faces,
            'MODEL3D_TOPOLOGY', 'Expected nonempty control faces.')
    corners = 0
    for face in faces:
        require(isinstance(face, (tuple, list)) and len(face) >= 3,
                'MODEL3D_TOPOLOGY', 'Control loops need at least three indices.')
        corners += len(face)
    _admit(len(positions), corners, len(faces), corners, cage.normal_mode, bounds,
           rendered=len(cage.mesh.positions), triangles=len(cage.mesh.triangles))
    for face in faces:
        require(all(type(i) is int and 0 <= i < len(positions) for i in face)
                and len(set(face)) == len(face),
                'MODEL3D_TOPOLOGY', 'Control indices must be distinct integers in range.')
    edges, incident, neighbors = _topology(faces, len(positions))
    require(creases is None or isinstance(creases, dict), 'MODEL3D_PARAMETER', 'Creases must be a mapping.')
    weights = {}
    for pair, value in (creases or {}).items():
        require(isinstance(pair, tuple) and len(pair) == 2 and all(type(i) is int for i in pair)
                and _edge(*pair) in edges and _edge(*pair) not in weights,
                'MODEL3D_PARAMETER', 'Crease keys must name distinct control edges.')
        require(isinstance(value, numbers.Real) and not isinstance(value, (bool, np.timedelta64))
                and value >= 0,
                'MODEL3D_PARAMETER', 'Crease sharpness must be finite and nonnegative.')
        try:
            sharpness = float(value)
        except (OverflowError, ValueError):
            require(False, 'MODEL3D_PARAMETER', 'Crease sharpness must be finite and nonnegative.')
        require(math.isfinite(sharpness) and sharpness >= 0,
                'MODEL3D_PARAMETER', 'Crease sharpness must be finite and nonnegative.')
        weights[_edge(*pair)] = sharpness
    # Preflight every level before allocating the first generation.
    v, e, f, c = len(positions), len(edges), len(faces), corners
    for _ in range(levels):
        v, e, f, c = v+e+f, 2*e+c, c, 4*c
        _admit(v, e, f, c, cage.normal_mode, bounds)
    # Match editable_mesh's coordinate range and precision before any mask arithmetic.
    with np.errstate(over='ignore', under='ignore'):
        positions = np.asarray(positions, dtype=np.float64)
    require(np.isfinite(positions).all() and (np.abs(positions) <= 1e100).all(),
            'MODEL3D_TOPOLOGY', 'Control positions must be finite and within ±1e100.')
    if not levels:
        return cage
    for level in range(levels):
        if level:
            edges, incident, neighbors = _topology(faces, len(positions))
        # Keep face centers as local offsets until each mask is complete.
        # Rounding an absolute center first can lose detail far from the origin.
        origins = [positions[face[0]] for face in faces]
        offsets = [np.mean(positions[list(face)] - origin, axis=0)
                   for face, origin in zip(faces, origins)]

        def face_delta(index, p):
            return (origins[index] - p) + offsets[index]

        edge_keys = sorted(edges)
        edge_index = {edge: len(positions)+i for i, edge in enumerate(edge_keys)}
        edge_points = []
        for a, b in edge_keys:
            refs = edges[(a, b)]
            p = positions[a]
            midpoint_delta = (positions[b] - p) / 2
            sharpness = min(1.0, weights.get((a, b), 0.0))
            delta = midpoint_delta
            if len(refs) == 2 and sharpness < 1:
                left, right = (face_delta(ref[0], p) for ref in refs)
                smooth_delta = (2 * midpoint_delta + left + right) / 4
                delta = (1 - sharpness) * smooth_delta + sharpness * midpoint_delta
            edge_points.append(p + delta)
        vertex_points = []
        for i, adjacent in enumerate(neighbors):
            p = positions[i]; n = len(adjacent)
            # In coordinates relative to p, twice the mean edge midpoint
            # is the mean neighbor offset and the (n-3)*p term vanishes.
            face_mean = np.mean([face_delta(j, p) for j in incident[i]], axis=0)
            neighbor_mean = np.mean(positions[adjacent] - p, axis=0)
            smooth_delta = (face_mean + neighbor_mean) / n
            ranked = sorted(((1.0 if len(edges[_edge(i,j)]) == 1 else min(1.0, weights.get(_edge(i,j), 0.0)), j)
                             for j in adjacent), key=lambda x: (-x[0], x[1]))
            second = ranked[1][0] if n >= 2 else 0
            third = ranked[2][0] if n >= 3 else 0
            a, b = ranked[0][1], ranked[1][1]
            crease_delta = ((positions[a] - p) + (positions[b] - p)) / 8
            delta = (1 - second) * smooth_delta + (second - third) * crease_delta
            vertex_points.append(p + delta)
        face_offset = len(positions)+len(edge_keys)
        child_faces = []
        for fi, face in enumerate(faces):
            for k, vertex in enumerate(face):
                child_faces.append((vertex, edge_index[_edge(vertex, face[(k+1)%len(face)])],
                                    face_offset+fi, edge_index[_edge(face[k-1], vertex)]))
        new_weights = {}
        for (a,b), value in weights.items():
            if value > 1:
                mid = edge_index[(a,b)]
                new_weights[_edge(a, mid)] = value-1
                new_weights[_edge(b, mid)] = value-1
        face_points = [origin + delta for origin, delta in zip(origins, offsets)]
        next_positions = np.asarray(vertex_points+edge_points+face_points)
        # Parents within the native planarity tolerance define a front. Check
        # both child triangles, including at intermediate refinement levels.
        offset = 0
        for face in faces:
            parent = positions[list(face)]
            scale = np.max(np.ptp(parent, axis=0))
            require(np.isfinite(scale) and scale > 0, 'MODEL3D_TOPOLOGY',
                    'Subdivision produced a degenerate face.')
            local = (parent - parent[0]) / scale
            normal = np.sum(np.cross(local, np.roll(local, -1, axis=0)), axis=0)
            length = np.linalg.norm(normal)
            if length > 1e-12:
                normal /= length
                if np.max(np.abs(local @ normal)) <= 1e-5:
                    for child in child_faces[offset:offset+len(face)]:
                        quad = next_positions[list(child)]
                        for a, b, c in ((0, 1, 2), (0, 2, 3)):
                            triangle = quad[[a, b, c]]
                            extent = np.max(np.ptp(triangle, axis=0))
                            require(np.isfinite(extent) and extent > 0, 'MODEL3D_TOPOLOGY',
                                    'Subdivision produced a degenerate triangle.')
                            local_triangle = (triangle - triangle[0]) / extent
                            cross = np.cross(local_triangle[1], local_triangle[2])
                            require(np.linalg.norm(cross) > 1e-12, 'MODEL3D_TOPOLOGY',
                                    'Subdivision produced a degenerate triangle.')
                            require(np.dot(cross, normal) > 0,
                                    'MODEL3D_TOPOLOGY', 'Subdivision folds a planar face.')
            offset += len(face)
        positions = next_positions
        faces = tuple(child_faces)
        weights = new_weights
    # The native polygon triangulator rejects warped quads. Build its render
    # mesh from triangles, then retain the actual shared quad control loops.
    triangles = [tri for a,b,c,d in faces for tri in ((a,b,c), (a,c,d))]
    built = editable_mesh(positions, triangles, name=cage.mesh.name, mesh_id=cage.mesh.id,
                          normal_mode=cage.normal_mode, limits=bounds)
    owners = np.repeat(np.arange(len(faces), dtype=np.int64), 2)
    owners.setflags(write=False)
    return EditableMesh(built.mesh, built.source_positions, faces, owners, built.normal_mode)
