"""Deterministic, seam-constrained quadric edge collapse for static meshes."""
from __future__ import annotations

import math
import numpy as np

from mesh_decimate_uv import protected_edges
from rig_errors import require
from rig_mesh_precision import face_vectors, weighted_normal_sums
from rig_models import Mesh
from model3d_topology import _check


def _quadric_data(positions, triangles):
    quadrics = np.zeros((len(positions), 4, 4), dtype=np.float64)
    points = positions.astype(np.float64, copy=False)
    for tri in triangles:
        p = points[tri]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        length = np.linalg.norm(n)
        if not np.isfinite(length) or length == 0:
            continue
        n /= length
        plane = np.r_[n, -np.dot(n, p[0])]
        q = np.outer(plane, plane)
        for v in tri:
            quadrics[int(v)] += q
    return quadrics


def _cost(q, point):
    h = np.r_[point, 1.0]
    return float(h @ q @ h)


def _candidate(q, a, b, positions):
    options = [positions[a], positions[b], (positions[a] + positions[b]) * 0.5]
    try:
        matrix, rhs = q[:3, :3], -q[:3, 3]
        if np.linalg.cond(matrix) < 1e12:
            solved = np.linalg.solve(matrix, rhs)
            if np.isfinite(solved).all():
                options.insert(0, solved)
    except np.linalg.LinAlgError:
        pass
    finite = [(max(0.0, _cost(q, p)), np.asarray(p, dtype=np.float64))
              for p in options if np.isfinite(p).all()]
    return min(finite, key=lambda item: (item[0], tuple(item[1])))[1]


def _valid_collapse(positions, triangles, a, b, point):
    incident_a = set(np.flatnonzero(np.any(triangles == a, axis=1)))
    incident_b = set(np.flatnonzero(np.any(triangles == b, axis=1)))
    link_a = {int(v) for fi in incident_a for v in triangles[fi] if int(v) != a}
    link_b = {int(v) for fi in incident_b for v in triangles[fi] if int(v) != b}
    edge_faces = incident_a & incident_b
    opposite = {int(v) for fi in edge_faces for v in triangles[fi] if int(v) not in (a, b)}
    if link_a & link_b != opposite:
        return False
    changed = []
    for fi, tri in enumerate(triangles):
        if a not in tri and b not in tri:
            changed.append(tuple(map(int, tri)))
            continue
        repl = [a if int(v) == b else int(v) for v in tri]
        if len(set(repl)) < 3:
            continue
        old = positions[tri].astype(np.float64)
        new = positions[np.asarray(repl)].astype(np.float64).copy()
        new[np.asarray(repl) == a] = point
        oldn = np.cross(old[1]-old[0], old[2]-old[0])
        newn = np.cross(new[1]-new[0], new[2]-new[0])
        if not np.isfinite(newn).all() or np.linalg.norm(newn) <= 1e-14 or np.dot(oldn, newn) <= 0:
            return False
        changed.append(tuple(repl))
    active = [f for f in changed if len(set(f)) == 3]
    if len(active) != len(set(tuple(sorted(f)) for f in active)):
        return False
    return True


def decimate(mesh: Mesh, target_faces: int) -> Mesh:
    """Simplify a static triangular Mesh to at most target_faces triangles.

    Boundary and UV-seam edge endpoints are pinned. If topology constraints
    prevent reaching the requested count, a MODEL3D_QEM error is raised.
    """
    require(type(target_faces) is int and target_faces >= 0,
            'MODEL3D_QEM', 'Target face count must be a nonnegative integer.')
    _check(mesh)
    require(not mesh.morphs and not mesh.morph_defaults,
            'MODEL3D_QEM', 'Morph data is unsupported by static QEM decimation.')
    require(set(mesh.attributes) <= {'NORMAL', 'TEXCOORD_0', 'TEXCOORD_1'}, 'MODEL3D_QEM',
            'QEM decimation supports positions, UV coordinates, and generated normals only.')
    require(target_faces <= len(mesh.triangles), 'MODEL3D_QEM',
            'Target face count cannot exceed the input face count.')
    positions = mesh.positions.astype(np.float64, copy=True)
    triangles = mesh.triangles.astype(np.int64, copy=True)
    attributes = {name: values.copy() for name, values in mesh.attributes.items()
                  if name.startswith('TEXCOORD_')}
    if target_faces == len(triangles):
        out_attributes = {name: values.copy() for name, values in attributes.items()}
        out_attributes['NORMAL'] = _normals(positions, triangles)
        return Mesh(mesh.id, positions, triangles, mesh.material,
                    out_attributes, name=mesh.name,
                    region=mesh.region, source_node=mesh.source_node)
    max_steps = max(1, len(triangles) * 8)
    steps = 0
    candidate_budget = max(1, len(triangles) * 16)
    candidates_checked = 0
    while len(triangles) > target_faces and steps < max_steps:
        steps += 1
        current = Mesh(mesh.id, positions, triangles, mesh.material, attributes)
        protected = protected_edges(current, crease_angle_deg=180)
        pinned = {v for edge in protected for v in edge}
        quadrics = _quadric_data(positions, triangles)
        edges = sorted({(min(int(a), int(b)), max(int(a), int(b)))
                        for tri in triangles for a, b in zip(tri, np.roll(tri, -1))})
        ranked = []
        for a, b in edges:
            if a in pinned or b in pinned:
                continue
            q = quadrics[a] + quadrics[b]
            p = _candidate(q, a, b, positions)
            ranked.append((_cost(q, p), a, b, p))
        ranked.sort(key=lambda item: (item[0], item[1], item[2], tuple(item[3])))
        accepted = None
        for _, a, b, p in ranked:
            if candidates_checked >= candidate_budget:
                break
            candidates_checked += 1
            if _valid_collapse(positions, triangles, a, b, p):
                accepted = a, b, p
                break
        if accepted is None:
            break
        a, b, p = accepted
        edge = positions[b] - positions[a]
        denom = float(np.dot(edge, edge))
        amount = 0.5 if denom == 0 else float(np.clip(np.dot(p - positions[a], edge) / denom, 0, 1))
        for values in attributes.values():
            values[a] = values[a] * (1 - amount) + values[b] * amount
        positions[a] = p
        keep = []
        for tri in triangles:
            repl = np.where(tri == b, a, tri)
            if len(set(map(int, repl))) == 3:
                keep.append(repl)
        triangles = np.asarray(keep, dtype=np.int64).reshape((-1, 3))
    require(len(triangles) <= target_faces, 'MODEL3D_QEM_UNREACHABLE',
            f'Could not reach target of {target_faces} faces; protection or topology constraints block further collapses.')
    used = sorted(set(map(int, triangles.flat)))
    remap = {old: new for new, old in enumerate(used)}
    out_positions = positions[used].copy()
    out_triangles = np.asarray([[remap[int(v)] for v in tri] for tri in triangles], dtype=np.int64)
    out_attributes = {name: values[used].copy() for name, values in attributes.items()}
    out_attributes['NORMAL'] = _normals(out_positions, out_triangles)
    return Mesh(mesh.id, out_positions, out_triangles, mesh.material,
                out_attributes, name=mesh.name,
                region=mesh.region, source_node=mesh.source_node)


def _normals(positions, triangles):
    data = face_vectors(positions, triangles, with_errors=True)
    normals = weighted_normal_sums(positions, triangles, data)
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 0
    normals[valid] /= lengths[valid, None]
    return normals
