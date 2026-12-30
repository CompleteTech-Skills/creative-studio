"""Bounded proper triangle-crossing diagnostics for evaluated rig surfaces.

This reports proper crossings between indexed nonadjacent faces. It is a
bounded diagnostic, not a proof that arbitrary surfaces are collision-free.
"""
from __future__ import annotations

import numpy as np

_DEFAULT_PAIR_BUDGET = 250_000
_DEFAULT_EXAMPLE_LIMIT = 32


def _limit(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f'{label} must be a nonnegative integer')
    return value


def _classify(a, b, scale):
    """Return crossing, clear, or ambiguous for an AABB candidate pair."""
    eps = max(scale * 1e-12, np.finfo(float).tiny)
    na = np.cross(a[1]-a[0], a[2]-a[0]); nb = np.cross(b[1]-b[0], b[2]-b[0])
    la, lb = float(np.linalg.norm(na)), float(np.linalg.norm(nb))
    if la <= max(scale*scale*1e-14, np.finfo(float).tiny) or lb <= max(scale*scale*1e-14, np.finfo(float).tiny):
        return 'ambiguous'
    da = (b-a[0]) @ na / la; db = (a-b[0]) @ nb / lb
    if np.all(np.abs(da) <= eps) or np.all(np.abs(db) <= eps):
        return 'ambiguous'  # coplanar contact needs a more general solver
    line = np.cross(na, nb); length = float(np.linalg.norm(line))
    if length <= max(la*lb*1e-12, np.finfo(float).tiny):
        if (np.all(da > eps) or np.all(da < -eps) or np.all(db > eps) or np.all(db < -eps)):
            return 'clear'
        return 'ambiguous'

    def section(triangle, distances):
        points = []
        for i in range(3):
            j = (i+1) % 3; x, y = float(distances[i]), float(distances[j])
            if abs(x) <= eps: points.append(triangle[i])
            if (x < -eps and y > eps) or (x > eps and y < -eps):
                points.append(triangle[i] + (triangle[j]-triangle[i])*(x/(x-y)))
        unique = []
        for point in points:
            if not any(np.linalg.norm(point-other) <= eps for other in unique): unique.append(point)
        return unique

    pa, pb = section(a, db), section(b, da)
    if len(pa) < 2 or len(pb) < 2:
        return 'ambiguous' if pa or pb else 'clear'
    direction = line / length
    ia = sorted(float(p @ direction) for p in pa); ib = sorted(float(p @ direction) for p in pb)
    overlap = min(ia[-1], ib[-1]) - max(ia[0], ib[0])
    return 'crossing' if overlap > eps else 'ambiguous' if overlap >= -eps else 'clear'


def _scan(meshes, positions, pose_id, budget, limit):
    hits = []; ambiguous = tests = degenerate_faces = 0; exhausted = False
    for mesh in meshes:
        coords = np.asarray(positions[mesh.id], dtype=np.float64)
        faces = np.asarray(mesh.triangles, dtype=np.int64)
        triangles = coords[faces]
        if not len(faces): continue
        lo, hi = triangles.min(axis=1), triangles.max(axis=1)
        scale = max(float(np.max(hi)-np.min(lo)), np.finfo(float).tiny)
        face_norms = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                                             triangles[:, 2]-triangles[:, 0]), axis=1)
        degenerate_faces += int(np.count_nonzero(face_norms <= max(scale*scale*1e-14,
                                                                   np.finfo(float).tiny)))
        order = np.argsort(lo[:, 0], kind='stable')
        for oi, left in enumerate(order):
            for oj in range(oi+1, len(order)):
                right = order[oj]
                if lo[right, 0] > hi[left, 0] + scale*1e-12: break
                if np.intersect1d(faces[left], faces[right]).size: continue
                if tests >= budget:
                    exhausted = True; break
                # Count broad-phase candidates too, so a stack of long, thin
                # bounds cannot turn the supposedly bounded diagnostic into
                # unbounded pair work.
                tests += 1
                if np.any(hi[left, 1:] < lo[right, 1:]-scale*1e-12) or np.any(hi[right, 1:] < lo[left, 1:]-scale*1e-12): continue
                state = _classify(triangles[left], triangles[right], scale)
                if state == 'ambiguous': ambiguous += 1
                elif state == 'crossing': hits.append((mesh.id, int(min(left,right)), int(max(left,right))))
            if exhausted: break
        if exhausted: break
    result = dict(count=len(hits), examples=[dict(mesh=m, pose=pose_id, faces=[a,b]) for m,a,b in hits[:limit]],
                  examples_omitted=max(0, len(hits)-limit))
    return result, hits, ambiguous, tests, exhausted, degenerate_faces


def analyze_surface_crossings(meshes, posed_positions, *, rest_positions=None,
                              max_pair_tests=_DEFAULT_PAIR_BUDGET,
                              example_limit=_DEFAULT_EXAMPLE_LIMIT, pose_id='posed'):
    """Analyze proper crossings in evaluated positions with explicit coverage.

    The pair budget bounds narrow-phase tests. Coplanar/degenerate candidates
    and exhausted budgets make coverage incomplete; this is not general
    collision-clearance validation.
    """
    budget = _limit(max_pair_tests, 'max_pair_tests'); limit = _limit(example_limit, 'example_limit')
    meshes = list(meshes)
    posed, posed_hits, ambiguous, tests, exhausted, degenerate = _scan(
        meshes, posed_positions, pose_id, budget, limit)
    rest = dict(count=0, examples=[], examples_omitted=0); rest_hits = []
    if rest_positions is not None and not exhausted:
        rest, rest_hits, rest_ambiguous, rest_tests, exhausted, rest_degenerate = _scan(
            meshes, rest_positions, 'rest', max(0, budget-tests), limit)
        ambiguous += rest_ambiguous; tests += rest_tests
        degenerate += rest_degenerate
    old = set(rest_hits); new_hits = [hit for hit in posed_hits if hit not in old]
    introduced = dict(count=len(new_hits),
                      examples=[dict(mesh=m, pose=pose_id, faces=[a,b]) for m,a,b in new_hits[:limit]],
                      examples_omitted=max(0, len(new_hits)-limit))
    return dict(rest=rest, posed=posed, introduced=introduced,
                coverage=dict(complete=ambiguous == 0 and degenerate == 0 and not exhausted,
                              ambiguous_pairs=ambiguous, degenerate_faces=degenerate,
                              budget_exhausted=exhausted,
                              pair_tests=tests, max_pair_tests=budget))
