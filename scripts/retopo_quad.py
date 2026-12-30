"""Bounded topology measurements and deterministic triangle-to-quad flow.

The audit uses indices and the optimizer preserves the supplied points. No
vertices are welded and no intersections or artistic quality are inferred.
"""
import math
from numbers import Integral

import numpy as np

from rig_models import Mesh
from cad_feature_diag import extract_subd_quad_cage

MAX_VERTICES = 1_000_000
MAX_POLYGONS = 1_000_000
MAX_CORNERS = 1_000_000
MAX_FACE_CORNERS = 256
MAX_WORK = 1_000_000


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


def _edge_uses(faces):
    uses = {}
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            edge = (min(a, b), max(a, b))
            uses[edge] = uses.get(edge, 0) + 1
    return uses


def _alignment_error(positions, faces):
    """Mean normalized nonplanarity of quads; triangles contribute no error."""
    errors = []
    for face in faces:
        if len(face) != 4:
            continue
        p = positions[list(face)]
        a, b, c, d = p
        n0 = np.cross(b-a, c-a)
        n1 = np.cross(c-a, d-a)
        l0, l1 = float(np.linalg.norm(n0)), float(np.linalg.norm(n1))
        if not l0 or not l1:
            return math.inf
        errors.append(1.0 - min(1.0, max(-1.0, float(np.dot(n0, n1)/(l0*l1)))) )
    return sum(errors) / len(errors) if errors else 0.0


def optimize_quad_flow(vertex_count, positions, triangles, *, protected_edges=(), work_budget=4096):
    """Pair safe neighboring triangles and locally reconsider pair thresholds.

    Positions and source triangles are never modified. Each candidate is made
    by the established conservative CAD pairing routine, then protected edges,
    source boundary loops, duplicate faces and manifold output are checked.
    The bounded deterministic sweep favors quad coverage, interior valence four,
    then face alignment. Returns polygon loops and audits before and after.
    """
    if (not isinstance(work_budget, Integral) or isinstance(work_budget, bool)
            or not 1 <= work_budget <= MAX_WORK):
        raise ValueError('work_budget must be a bounded positive integer')
    if (not isinstance(vertex_count, Integral) or isinstance(vertex_count, bool)
            or not 0 <= vertex_count <= MAX_VERTICES):
        raise ValueError('Invalid vertex count')
    try:
        points = np.asarray(positions, dtype=float)
        source = np.asarray(triangles)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Invalid triangle mesh') from exc
    if points.shape != (vertex_count, 3) or not np.isfinite(points).all():
        raise ValueError('positions must be finite 3D points matching vertex_count')
    if source.ndim != 2 or source.shape[1:] != (3,) or len(source) > MAX_POLYGONS:
        raise ValueError('triangles must be a bounded Nx3 array')
    if source.dtype.kind not in 'iu' or (source.size and
            (int(source.min()) < 0 or int(source.max()) >= vertex_count)):
        raise ValueError('triangle indices must be in range integers')
    tris = np.asarray(source, dtype=np.int64)
    if any(len(set(map(int, tri))) != 3 for tri in tris):
        raise ValueError('triangles must have three distinct indices')
    protected = set()
    try:
        for edge in protected_edges:
            if (not isinstance(edge, (tuple, list)) or len(edge) != 2 or
                    any(not isinstance(v, Integral) or isinstance(v, bool) or
                        not 0 <= v < vertex_count for v in edge) or edge[0] == edge[1]):
                raise ValueError('Invalid protected edge')
            protected.add(tuple(sorted(map(int, edge))))
    except TypeError as exc:
        raise ValueError('Invalid protected edges') from exc

    mesh = Mesh('retopo-input', points.copy(), tris.copy())
    initial, _ = extract_subd_quad_cage(mesh)
    base_faces = tuple(tuple(loop) for loop, _ in initial)
    source_loops = [tuple(map(int, t)) for t in tris]
    source_edge_uses = _edge_uses(source_loops)
    boundaries = {edge for edge, count in source_edge_uses.items() if count == 1}
    boundary_directions = {(a, b) for tri in source_loops
                           for a, b in zip(tri, tri[1:] + tri[:1])
                           if source_edge_uses[tuple(sorted((a, b)))] == 1}

    def safe_faces(raw):
        output = []
        for loop, ids in raw:
            shared = ({tuple(sorted((int(a), int(b))))
                       for a, b in zip(tris[ids[0]], np.roll(tris[ids[0]], -1))} &
                      {tuple(sorted((int(a), int(b))))
                       for a, b in zip(tris[ids[1]], np.roll(tris[ids[1]], -1))}) if len(ids) == 2 else set()
            if shared & protected:
                output.extend(tuple(map(int, tris[i])) for i in ids)
            else:
                output.append(tuple(map(int, loop)))
        return tuple(output)

    def valid(faces):
        canonical = [tuple(sorted(face)) for face in faces]
        if len(set(canonical)) != len(canonical):
            return False
        uses = _edge_uses(faces)
        if {edge for edge, count in uses.items() if count == 1} != boundaries:
            return False
        directed = {(a, b) for face in faces
                    for a, b in zip(face, face[1:] + face[:1])
                    if uses[tuple(sorted((a, b)))] == 1}
        if directed != boundary_directions:
            return False
        # Reject zero area, reflex or reversed loops. CAD pair candidates are
        # convex by construction; this also guards unpaired source triangles.
        for face in faces:
            p = points[list(face)]
            normal = np.zeros(3, dtype=float)
            for a, b in zip(p, np.roll(p, -1, axis=0)):
                normal += np.cross(a, b)
            length = float(np.linalg.norm(normal))
            if not math.isfinite(length) or length <= 1e-14:
                return False
            for a, b, c in zip(p, np.roll(p, -1, axis=0), np.roll(p, -2, axis=0)):
                turn = float(np.dot(np.cross(b-a, c-b), normal))
                if not math.isfinite(turn) or turn <= 1e-14 * length:
                    return False
        result = audit_quad_quality(vertex_count, list(faces))
        return (set(map(tuple, result['nonmanifold_edges'])) <=
                set(map(tuple, before['nonmanifold_edges'])) and
                set(result['nonmanifold_vertices']) <= set(before['nonmanifold_vertices']))

    base_faces = safe_faces(initial)
    before = audit_quad_quality(vertex_count, list(base_faces))
    if not valid(base_faces):
        # Conservative fallback retains original triangles if source is irregular.
        base_faces = tuple(tuple(map(int, tri)) for tri in tris)
        before = audit_quad_quality(vertex_count, list(base_faces))
    best = base_faces
    best_audit = before
    best_error = _alignment_error(points, best)
    work = 0
    # Reconsider progressively broader neighboring pairings. The CAD routine
    # supplies only convex, consistently wound pairs; this pass changes no point.
    for angle in (20.0, 30.0, 45.0, 60.0, 75.0, 90.0):
        cost = max(1, len(tris))
        if work + cost > work_budget:
            break
        candidate_raw, _ = extract_subd_quad_cage(mesh, coplanar_angle_deg=angle)
        work += cost
        candidate = safe_faces(candidate_raw)
        if not valid(candidate):
            continue
        audit = audit_quad_quality(vertex_count, list(candidate))
        error = _alignment_error(points, candidate)
        score = (audit['quad_fraction'], audit['interior_valence_four_ratio'],
                 -len(audit['singularity_poles']), -error)
        best_score = (best_audit['quad_fraction'], best_audit['interior_valence_four_ratio'],
                      -len(best_audit['singularity_poles']), -best_error)
        if score > best_score:
            best, best_audit, best_error = candidate, audit, error
    return dict(faces=best, before=before, after=best_audit, work_used=work,
                before_alignment_error=_alignment_error(points, base_faces),
                after_alignment_error=best_error)
