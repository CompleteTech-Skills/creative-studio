"""Explicit bounded LODs for smooth unrigged geometry; source meshes stay untouched.

Uses the preserved component-local remesher. Rich vertex attributes require an
appropriate backend and are rejected, never silently discarded. Measurements are
bounded spatially indexed surface-to-surface distance bounds over referenced vertices
and triangle interiors in both directions, closed-mesh before/after volumes, and
three-axis pixel silhouettes (not artistic approval).
"""
from __future__ import annotations
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import tempfile
import shutil
import numpy as np
from atomic_publish import _rename_no_replace
from rig_contracts import DEFAULT_LIMITS
from rig_errors import require
from rig_models import Geometry, validate_geometry, save_geometry, load_geometry, _portable_vertex_data
from model3d_topology import topology_report, clean_mesh, orient_mesh, _limits
from model3d_optimization_remesh import vertex_cluster_remesh, closed_mesh_volume, compare_mesh_volumes


def mesh_hash(mesh):
    """Geometry/identity dependency fingerprint, including native vertex data."""
    h=hashlib.sha256()
    h.update(json.dumps([mesh.id,mesh.name,mesh.region,mesh.material,mesh.source_node,
                         mesh.morph_defaults],sort_keys=True,allow_nan=False).encode())
    # Match the on-disk representation used by rig_models.save_geometry.
    triangles=np.asarray(mesh.triangles)
    require(triangles.dtype.kind in 'iu' and (not triangles.size or
            (triangles.min()>=0 and triangles.max()<=np.iinfo(np.uint32).max)),
            'MODEL3D_LOD_INPUT','Triangle indices must fit native uint32 storage.')
    positions=_portable_vertex_data(np.asarray(mesh.positions),mesh.id+':positions')
    stored=positions.astype('<f8',copy=False)
    if positions.dtype.kind in 'iu' and positions.dtype.itemsize==8:
        # Mixed integer/float comparisons can round both sides identically.
        with np.errstate(invalid='ignore'):
            require(np.array_equal(positions,stored.astype(positions.dtype)),
                    'RIG_GEOMETRY_PRECISION','Native float64 storage cannot preserve integer positions exactly.',
                    asset=mesh.id)
    arrays=[('positions',stored),
            ('triangles',triangles.astype('<u4',copy=False))]
    arrays += [('attribute:'+k,v) for k,v in sorted(mesh.attributes.items())]
    arrays += [('morph:'+n+':'+k,v) for n,t in sorted(mesh.morphs.items()) for k,v in sorted(t.items())]
    for key,a in arrays:
        a=_portable_vertex_data(a,mesh.id+':'+key)
        h.update(json.dumps([key,a.dtype.str,a.shape]).encode());h.update(a.tobytes(order='C'))
    return h.hexdigest()


def invalidated_derivatives(before, after, dependencies):
    """Check recorded fingerprints against after only, including previews rebuilt since before.

    Dependencies map derivative IDs to {mesh_id: expected_mesh_hash}. Unknown
    referenced meshes invalidate. Nonmesh material/source dependencies remain
    the caller's responsibility and must not be represented as mesh hashes.
    """
    require(isinstance(dependencies,dict) and all(isinstance(k,str) and isinstance(v,dict)
        and all(isinstance(m,str) and isinstance(h,str) and len(h)==64 for m,h in v.items())
        for k,v in dependencies.items()),'MODEL3D_LOD_DEPENDENCY','Expected hash-bound mesh dependencies.')
    new={m.id:mesh_hash(m) for m in after.meshes}
    return sorted(k for k,refs in dependencies.items() if any(new.get(m)!=h for m,h in refs.items()))


def repair_mesh(mesh, *, policy, limits=None):
    """Copy-based native cleanup/orientation, controlled by explicit boolean policy."""
    allowed={'remove_degenerate','remove_duplicate_faces','remove_unused_vertices','weld_exact_vertices','orient','outward'}
    require(isinstance(policy,dict) and set(policy)<=allowed and all(type(v) is bool for v in policy.values()),
            'MODEL3D_REPAIR_POLICY','Repair flags must be explicitly selected booleans.')
    require(not policy.get('outward') or policy.get('orient'),'MODEL3D_REPAIR_POLICY','Outward repair requires orientation.')
    before=topology_report(mesh,limits)
    result=clean_mesh(mesh,**{k:v for k,v in policy.items() if k not in ('orient','outward')},limits=limits)
    if policy.get('orient'):result=orient_mesh(result,outward=policy.get('outward',False),limits=limits)
    return result,dict(before=before,after=topology_report(result,limits),policy=dict(policy),
                       source_sha256=mesh_hash(mesh),result_sha256=mesh_hash(result))


DEFAULT_DISTANCE_BUDGET = 50_000_000
MAX_DISTANCE_BUDGET = 200_000_000
DEFAULT_PIXEL_BUDGET = 4_000_000
DISTANCE_RTOL = 1e-3
DISTANCE_ATOL_SCALE = 1e-7
_INV_SQRT3 = 1.0 / math.sqrt(3.0)
_MAX_DISTANCE_SUBDIVISIONS = 200_000
_EPS = np.finfo(float).eps


def _morton3d(coords_01):
    q = np.clip(np.floor(coords_01 * 2097151.0), 0, 2097151).astype(np.uint64)
    def part1by2(n):
        n = (n | (n << np.uint64(32))) & np.uint64(0x1f00000000ffff)
        n = (n | (n << np.uint64(16))) & np.uint64(0x1f0000ff0000ff)
        n = (n | (n << np.uint64(8)))  & np.uint64(0x100f00f00f00f00f)
        n = (n | (n << np.uint64(4)))  & np.uint64(0x10c30c30c30c30c3)
        n = (n | (n << np.uint64(2)))  & np.uint64(0x1249249249249249)
        return n
    return (part1by2(q[:, 0]) << np.uint64(2)) | (part1by2(q[:, 1]) << np.uint64(1)) | part1by2(q[:, 2])


def _point_tri_d2(p, a, b, c, *, with_lower=False):
    """Bound squared distance from above and optionally linear distance from below."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.einsum('...i,...i->...', ab, ap)
    d2 = np.einsum('...i,...i->...', ac, ap)
    bp = p - b
    d3 = np.einsum('...i,...i->...', ab, bp)
    d4 = np.einsum('...i,...i->...', ac, bp)
    cp = p - c
    d5 = np.einsum('...i,...i->...', ab, cp)
    d6 = np.einsum('...i,...i->...', ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    m_b = (~m_a) & (d3 >= 0.0) & (d4 <= d3)
    m_c = (~m_a) & (~m_b) & (d6 >= 0.0) & (d5 <= d6)
    m_ab = (~m_a) & (~m_b) & (~m_c) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    m_ac = (~m_a) & (~m_b) & (~m_c) & (~m_ab) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    m_bc = (~m_a) & (~m_b) & (~m_c) & (~m_ab) & (~m_ac) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    m_face = ~(m_a | m_b | m_c | m_ab | m_ac | m_bc)

    v = np.zeros_like(d1)
    w = np.zeros_like(d1)
    den_ab = d1 - d3
    v = np.where(m_ab, np.clip(np.where(den_ab > 0.0, d1 / np.where(den_ab > 0.0, den_ab, 1.0), 0.0), 0.0, 1.0), v)
    den_ac = d2 - d6
    w = np.where(m_ac, np.clip(np.where(den_ac > 0.0, d2 / np.where(den_ac > 0.0, den_ac, 1.0), 0.0), 0.0, 1.0), w)
    num_bc = d4 - d3
    den_bc = num_bc + (d5 - d6)
    t_bc = np.clip(np.where(den_bc > 0.0, num_bc / np.where(den_bc > 0.0, den_bc, 1.0), 0.0), 0.0, 1.0)
    v = np.where(m_bc, 1.0 - t_bc, v)
    w = np.where(m_bc, t_bc, w)
    den_f = va + vb + vc
    safe_den = np.where(den_f > 0.0, den_f, 1.0)
    valid_f = m_face & (den_f > 0.0)
    # Even if the region tests or barycentrics lose precision, use a
    # witness inside the triangle (up to rounding of 1-v).
    v = np.clip(np.where(valid_f, vb / safe_den, v), 0., 1.)
    w = np.clip(np.where(valid_f, vc / safe_den, w), 0., 1. - v)
    diff = ap - v[..., None] * ab - w[..., None] * ac
    # Reconstructing B or C from A can erase the entire separation.
    diff = np.where(m_b[..., None], bp, np.where(m_c[..., None], cp, diff))
    norm2 = np.einsum('...i,...i->...', diff, diff)
    # Bound subtraction, the dot product and square root. Preserve exact
    # coincidences but don't let a nonzero offset square to zero.
    tiny = np.finfo(float).tiny
    norm2 = np.where((norm2 < tiny) & np.any(diff != 0., axis=-1), tiny, norm2)
    upper = np.sqrt(norm2) * (1. + 8.*_EPS)
    # Each weighted edge includes a subtraction and product, followed by
    # two subtractions from ap. Allow also for rounding 1-v. Since both
    # weights are bounded, the absolute loss scales with the edge lengths.
    edges = np.sqrt(np.einsum('...i,...i->...', ab, ab) + np.einsum('...i,...i->...', ac, ac))
    upper += np.where(m_a | m_b | m_c, 0., 16.*_EPS * edges)
    if not with_lower:
        return upper * upper
    # A rounded witness need not be closest. Project all three offsets
    # onto diff/upper (length <= 1). The smallest projection bounds the
    # whole convex hull from below. BVH coordinates lie in [0,1], so an
    # absolute allowance covers subtraction, three products and division.
    support = np.minimum(np.einsum('...i,...i->...', ap, diff),
                         np.minimum(np.einsum('...i,...i->...', bp, diff),
                                    np.einsum('...i,...i->...', cp, diff)))
    lower = np.maximum(0., support / np.where(upper > 0., upper, 1.) - 16.*_EPS)
    return upper * upper, lower


class _TriangleBVH:
    """Deterministic Morton-ordered 4-ary AABB BVH with vectorized batch queries."""

    LEAF_SIZE = 8
    BRANCH = 4

    def __init__(self, positions, triangles):
        self.positions = positions
        self.triangles_orig = triangles
        tri = positions[triangles]
        tmin = tri.min(axis=1)
        tmax = tri.max(axis=1)
        cen = (tmin + tmax) * 0.5
        cmin = cen.min(axis=0)
        cspan = cen.max(axis=0) - cmin
        safe_span = np.where(cspan > 0.0, cspan, 1.0)
        morton = _morton3d((cen - cmin) / safe_span)
        order = np.argsort(morton, kind='mergesort')

        self.cmin = cmin
        self.safe_span = safe_span
        self.tri = np.ascontiguousarray(tri[order])
        self.a = self.tri[:, 0]
        self.b = self.tri[:, 1]
        self.c = self.tri[:, 2]
        self.orig_idx = order
        self.n_tris = len(tri)

        tmin_s = tmin[order]
        tmax_s = tmax[order]
        morton_s = morton[order]
        leaf = self.LEAF_SIZE
        n_leaves = (self.n_tris + leaf - 1) // leaf
        self.n_leaves = n_leaves
        pad = n_leaves * leaf - self.n_tris
        if pad:
            self.pad_a = np.vstack([self.a, np.repeat(self.a[-1:], pad, axis=0)]).reshape(n_leaves, leaf, 3)
            self.pad_b = np.vstack([self.b, np.repeat(self.b[-1:], pad, axis=0)]).reshape(n_leaves, leaf, 3)
            self.pad_c = np.vstack([self.c, np.repeat(self.c[-1:], pad, axis=0)]).reshape(n_leaves, leaf, 3)
            lmin = np.vstack([tmin_s, np.repeat(tmin_s[-1:], pad, axis=0)]).reshape(n_leaves, leaf, 3).min(axis=1)
            lmax = np.vstack([tmax_s, np.repeat(tmax_s[-1:], pad, axis=0)]).reshape(n_leaves, leaf, 3).max(axis=1)
            self.leaf_morton_max = np.concatenate([morton_s, np.repeat(morton_s[-1:], pad)]).reshape(n_leaves, leaf)[:, -1]
        else:
            self.pad_a = self.a.reshape(n_leaves, leaf, 3)
            self.pad_b = self.b.reshape(n_leaves, leaf, 3)
            self.pad_c = self.c.reshape(n_leaves, leaf, 3)
            lmin = tmin_s.reshape(n_leaves, leaf, 3).min(axis=1)
            lmax = tmax_s.reshape(n_leaves, leaf, 3).max(axis=1)
            self.leaf_morton_max = morton_s.reshape(n_leaves, leaf)[:, -1]

        branch = self.BRANCH
        levels_min = [lmin]
        levels_max = [lmax]
        cur_min, cur_max = lmin, lmax
        while len(cur_min) > 1:
            n = len(cur_min)
            n_parent = (n + branch - 1) // branch
            rem = n_parent * branch - n
            if rem:
                cur_min_p = np.vstack([cur_min, np.full((rem, 3), np.inf)])
                cur_max_p = np.vstack([cur_max, np.full((rem, 3), -np.inf)])
            else:
                cur_min_p, cur_max_p = cur_min, cur_max
            cur_min = cur_min_p.reshape(n_parent, branch, 3).min(axis=1)
            cur_max = cur_max_p.reshape(n_parent, branch, 3).max(axis=1)
            levels_min.append(cur_min)
            levels_max.append(cur_max)
        self.levels_min = levels_min[::-1]
        self.levels_max = levels_max[::-1]
        self._adj_list = None

    def query(self, points, *, budget, used, memory_bytes=DEFAULT_LIMITS['memory_bytes']):
        n_pts = len(points)
        if n_pts == 0:
            return np.zeros(0), np.zeros(0, dtype=np.int64), used, 0.
        out_d2 = np.full(n_pts, np.inf)
        out_tri = np.zeros(n_pts, dtype=np.int64)
        tests = used
        lower = 0.
        branch = self.BRANCH
        leaf = self.LEAF_SIZE
        depth = len(self.levels_min) - 1
        work_bytes = max(65536, min(int(memory_bytes) // 8, 64 * 1024 * 1024))
        per_pair_bytes = 1024 + 16 * (max(1, depth) * (branch - 1) + 1)
        pair_batch = max(1, min(8192, work_bytes // per_pair_bytes))
        leaf_batch = max(1, min(8192, work_bytes // 4096))
        chunk = max(1, min(4096, pair_batch, work_bytes // 8192))

        for start in range(0, n_pts, chunk):
            stop = min(n_pts, start + chunk)
            pts = points[start:stop]
            m = len(pts)

            # Greedy root-to-leaf descent gives a tight initial upper bound per point.
            node = np.zeros(m, dtype=np.int64)
            for lvl in range(depth):
                cmin = self.levels_min[lvl + 1]
                cmax = self.levels_max[lvl + 1]
                n_c = len(cmin)
                base = node[:, None] * branch + np.arange(branch)[None, :]
                valid = base < n_c
                safe_c = np.where(valid, base, 0)
                diff = np.maximum(0.0, np.maximum(cmin[safe_c] - pts[:, None, :], pts[:, None, :] - cmax[safe_c]))
                bd2 = np.einsum('ijk,ijk->ij', diff, diff)
                bd2 = np.where(valid, bd2, np.inf)
                node = safe_c[np.arange(m), np.argmin(bd2, axis=1)]

            tests += m * leaf
            require(tests <= budget, 'MODEL3D_LOD_METRIC_BUDGET', 'Surface distance work budget exceeded.',
                    expected=budget, observed=tests, correction='Increase distance_budget within its allowed range.')
            d2_leaf, low = _point_tri_d2(pts[:, None, :], self.pad_a[node], self.pad_b[node],
                                         self.pad_c[node], with_lower=True)
            best_low = low.min(axis=1)
            best_k = np.argmin(d2_leaf, axis=1)
            best_d2 = d2_leaf[np.arange(m), best_k]
            best_tri = np.minimum(node * leaf + best_k, self.n_tris - 1)

            pm = _morton3d((pts - self.cmin) / self.safe_span)
            ml = np.clip(np.searchsorted(self.leaf_morton_max, pm), 0, self.n_leaves - 1)
            diff_m = ml != node
            if diff_m.any():
                idx_m = np.flatnonzero(diff_m)
                lm = ml[idx_m]
                tests += len(idx_m) * leaf
                require(tests <= budget, 'MODEL3D_LOD_METRIC_BUDGET', 'Surface distance work budget exceeded.',
                        expected=budget, observed=tests, correction='Increase distance_budget within its allowed range.')
                d2_m, low = _point_tri_d2(pts[idx_m, None, :], self.pad_a[lm], self.pad_b[lm],
                                          self.pad_c[lm], with_lower=True)
                best_low[idx_m] = np.minimum(best_low[idx_m], low.min(axis=1))
                bk = np.argmin(d2_m, axis=1)
                bd = d2_m[np.arange(len(idx_m)), bk]
                imp = bd < best_d2[idx_m]
                if imp.any():
                    ii = idx_m[imp]
                    best_d2[ii] = bd[imp]
                    best_tri[ii] = np.minimum(lm[imp] * leaf + bk[imp], self.n_tris - 1)

            # Bounded-batch depth-first traversal caps live pair arrays against memory_bytes
            # even when many coincident components share identical bounding boxes.
            if depth > 0:
                stack = [(0, np.arange(m, dtype=np.int64), np.zeros(m, dtype=np.int64))]
                while stack:
                    lvl, bp, bn = stack.pop()
                    if lvl == depth:
                        not_done = (bn != node[bp]) & (bn != ml[bp])
                        bp, bn = bp[not_done], bn[not_done]
                        if len(bp) == 0:
                            continue
                        for bstart in range(0, len(bp), leaf_batch):
                            sbp = bp[bstart:bstart + leaf_batch]
                            sbn = bn[bstart:bstart + leaf_batch]
                            q = pts[sbp]
                            diff = np.maximum(0.0, np.maximum(
                                self.levels_min[-1][sbn] - q, q - self.levels_max[-1][sbn],
                            ))
                            bd2 = np.einsum('ij,ij->i', diff, diff)
                            keep = bd2 <= best_d2[sbp] * (1.0 + 1e-12)
                            sbp, sbn = sbp[keep], sbn[keep]
                            if len(sbp) == 0:
                                continue
                            tests += len(sbp) * leaf
                            require(tests <= budget, 'MODEL3D_LOD_METRIC_BUDGET', 'Surface distance work budget exceeded.',
                                    expected=budget, observed=tests, correction='Increase distance_budget within its allowed range.')
                            d2_l, low = _point_tri_d2(pts[sbp, None, :], self.pad_a[sbn], self.pad_b[sbn],
                                                      self.pad_c[sbn], with_lower=True)
                            np.minimum.at(best_low, sbp, low.min(axis=1))
                            bk = np.argmin(d2_l, axis=1)
                            bd = d2_l[np.arange(len(sbp)), bk]
                            bt = np.minimum(sbn * leaf + bk, self.n_tris - 1)
                            imp = bd < best_d2[sbp]
                            if imp.any():
                                ibp, ibd, ibt = sbp[imp], bd[imp], bt[imp]
                                ord_d = np.argsort(-ibd, kind='mergesort')
                                ibp, ibd, ibt = ibp[ord_d], ibd[ord_d], ibt[ord_d]
                                best_d2[ibp] = ibd
                                best_tri[ibp] = ibt
                        continue
                    cmin = self.levels_min[lvl + 1]
                    cmax = self.levels_max[lvl + 1]
                    n_c = len(cmin)
                    children = bn[:, None] * branch + np.arange(branch)[None, :]
                    valid = children < n_c
                    pv = np.broadcast_to(bp[:, None], children.shape)[valid]
                    cv = children[valid]
                    q = pts[pv]
                    diff = np.maximum(0.0, np.maximum(cmin[cv] - q, q - cmax[cv]))
                    bd2 = np.einsum('ij,ij->i', diff, diff)
                    keep = bd2 <= best_d2[pv] * (1.0 + 1e-12)
                    kp = pv[keep]
                    kn = cv[keep]
                    n_keep = len(kp)
                    if n_keep == 0:
                        continue
                    next_lvl = lvl + 1
                    slices = [
                        (next_lvl, kp[s:s + pair_batch], kn[s:s + pair_batch])
                        for s in range(0, n_keep, pair_batch)
                    ]
                    for item in reversed(slices):
                        stack.append(item)

            out_d2[start:stop] = best_d2
            out_tri[start:stop] = best_tri
            lower = max(lower, float(best_low.max()))

        return np.sqrt(np.maximum(0.0, out_d2)), out_tri, tests, lower

    def _ensure_adjacency(self):
        if self._adj_list is not None:
            return
        tris = np.asarray(self.triangles_orig, dtype=np.int64)
        nf = len(tris)
        u = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
        v = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
        faces = np.tile(np.arange(nf, dtype=np.int64), 3)
        e0 = np.minimum(u, v)
        e1 = np.maximum(u, v)
        fwd = u < v
        nv = int(len(self.positions))
        keys = e0 * nv + e1
        order = np.argsort(keys, kind='mergesort')
        ks = keys[order]
        fs = faces[order]
        fw = fwd[order]
        same_next = np.empty(len(ks), dtype=bool)
        same_next[:-1] = ks[:-1] == ks[1:]
        same_next[-1] = False
        same_prev = np.empty(len(ks), dtype=bool)
        same_prev[0] = False
        same_prev[1:] = same_next[:-1]
        run2 = same_next & (~same_prev)
        run2[:-1] &= ~same_next[1:]
        i0 = np.flatnonzero(run2)
        i1 = i0 + 1
        good = (fw[i0] != fw[i1]) & (fs[i0] != fs[i1])
        f0 = fs[i0[good]].tolist()
        f1 = fs[i1[good]].tolist()
        adj = [[] for _ in range(nf)]
        for a, b in zip(f0, f1):
            adj[a].append(b)
            adj[b].append(a)
        self._adj_list = adj
        self._pos_list = self.positions.tolist()
        self._tri_list = tris.tolist()
        tv = self.positions[tris]
        edge1 = tv[:, 1] - tv[:, 0]
        edge2 = tv[:, 2] - tv[:, 0]
        un = np.cross(edge1, edge2)
        un_len = np.linalg.norm(un, axis=1)
        un = np.where(un_len[:, None] > 0.0, un / np.where(un_len > 0.0, un_len, 1.0)[:, None], 0.0)
        edge1_len = np.linalg.norm(edge1, axis=1)
        edge2_len = np.linalg.norm(edge2, axis=1)
        edge_max = np.maximum(edge1_len, edge2_len)
        reliable = ((un_len > 1e-6 * edge1_len * edge2_len)
                    & (np.abs(np.einsum('ij,ij->i', edge1, un)) <= 1e-12 * edge_max)
                    & (np.abs(np.einsum('ij,ij->i', edge2, un)) <= 1e-12 * edge_max))
        # A zero normal disables the face-plane shortcut, leaving the
        # vertex-height bound and subdivision available for slivers.
        un[~reliable] = 0.0
        self._tri_n_list = un.tolist()
        self._orig_idx_list = self.orig_idx.tolist()

    def projection_patch_bound(self, tri_pts_list, seed_sorted_tri, delta, max_patch=512):
        """Rigorous winding-number upper bound on sup_{p in T} d(p, Q) via orthogonal projection.

        Flood-fills a consistently oriented patch of target faces overlapping T's 2D
        projection whose vertical distance to T is <= delta (via either face-vertex
        heights or face-plane height at T's corners). If an interior point of T is
        covered and no uncanceled patch boundary edge enters the inset triangle T_eps,
        Green's theorem certifies the entire interior of T within max_d + 4e-11*L.
        """
        (v0x, v0y, v0z), (v1x, v1y, v1z), (v2x, v2y, v2z) = tri_pts_list
        e1x = v1x - v0x; e1y = v1y - v0y; e1z = v1z - v0z
        l1 = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
        if l1 == 0.0:
            return math.inf
        inv_l1 = 1.0 / l1
        u1x = e1x * inv_l1; u1y = e1y * inv_l1; u1z = e1z * inv_l1
        d2x = v2x - v0x; d2y = v2y - v0y; d2z = v2z - v0z
        nx = e1y * d2z - e1z * d2y
        ny = e1z * d2x - e1x * d2z
        nz = e1x * d2y - e1y * d2x
        nn = math.sqrt(nx * nx + ny * ny + nz * nz)
        l2 = math.sqrt(d2x * d2x + d2y * d2y + d2z * d2z)
        if nn <= 1e-6 * l1 * l2:
            return math.inf
        inv_nn = 1.0 / nn
        nx *= inv_nn; ny *= inv_nn; nz *= inv_nn
        edge_max = max(l1, l2)
        if (abs(e1x * nx + e1y * ny + e1z * nz) > 1e-12 * edge_max
                or abs(d2x * nx + d2y * ny + d2z * nz) > 1e-12 * edge_max):
            return math.inf
        u2x = ny * u1z - nz * u1y
        u2y = nz * u1x - nx * u1z
        u2z = nx * u1y - ny * u1x

        x2 = d2x * u1x + d2y * u1y + d2z * u1z
        y2 = d2x * u2x + d2y * u2y + d2z * u2z
        if y2 <= 0.0:
            return math.inf
        area_t = l1 * y2
        l_max = max(l1, math.hypot(x2, y2), math.hypot(x2 - l1, y2))

        self._ensure_adjacency()
        pos_l = self._pos_list
        tri_l = self._tri_list
        adj_l = self._adj_list
        tn_l = self._tri_n_list
        seed = self._orig_idx_list[seed_sorted_tri]

        def eval_face(fi):
            ia, ib, ic = tri_l[fi]
            ax, ay, az = pos_l[ia]
            bx, by, bz = pos_l[ib]
            cx, cy, cz = pos_l[ic]
            h0 = abs((ax - v0x) * nx + (ay - v0y) * ny + (az - v0z) * nz)
            h1 = abs((bx - v0x) * nx + (by - v0y) * ny + (bz - v0z) * nz)
            h2 = abs((cx - v0x) * nx + (cy - v0y) * ny + (cz - v0z) * nz)
            best = h0 if h0 >= h1 else h1
            if h2 > best:
                best = h2
            if best > delta:
                tnx, tny, tnz = tn_l[fi]
                den = abs(nx * tnx + ny * tny + nz * tnz)
                if den > 1e-3:
                    inv_den = (1.0 + 1e-9) / den
                    k0 = abs((v0x - ax) * tnx + (v0y - ay) * tny + (v0z - az) * tnz)
                    k1 = abs((v1x - ax) * tnx + (v1y - ay) * tny + (v1z - az) * tnz)
                    k2 = abs((v2x - ax) * tnx + (v2y - ay) * tny + (v2z - az) * tnz)
                    b2 = k0 if k0 >= k1 else k1
                    if k2 > b2:
                        b2 = k2
                    b2 *= inv_den
                    if b2 < best:
                        best = b2
            return best, (ax, ay, az, bx, by, bz, cx, cy, cz)

        d_seed, (ax, ay, az, bx, by, bz, cx, cy, cz) = eval_face(seed)
        if d_seed > delta:
            return math.inf
        sx0 = (ax - v0x) * u1x + (ay - v0y) * u1y + (az - v0z) * u1z
        sy0 = (ax - v0x) * u2x + (ay - v0y) * u2y + (az - v0z) * u2z
        sx1 = (bx - v0x) * u1x + (by - v0y) * u1y + (bz - v0z) * u1z
        sy1 = (bx - v0x) * u2x + (by - v0y) * u2y + (bz - v0z) * u2z
        sx2 = (cx - v0x) * u1x + (cy - v0y) * u1y + (cz - v0z) * u1z
        sy2 = (cx - v0x) * u2x + (cy - v0y) * u2y + (cz - v0z) * u2z
        area_s = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0)
        area_eps = 1e-18 * area_t
        if abs(area_s) <= area_eps:
            return math.inf
        sign_s = 1.0 if area_s > 0.0 else -1.0

        t_xmin = 0.0 if x2 >= 0.0 else x2
        t_xmax = l1 if l1 >= x2 else x2
        p1x = (l1 + x2) / 3.0; p1y = y2 / 3.0
        p2x = 0.31 * l1 + 0.37 * x2; p2y = 0.37 * y2

        def inside(px, py, x0, y0, x1, y1, x2_, y2_):
            return (sign_s * ((x1 - x0) * (py - y0) - (y1 - y0) * (px - x0)) > 0.0
                    and sign_s * ((x2_ - x1) * (py - y1) - (y2_ - y1) * (px - x1)) > 0.0
                    and sign_s * ((x0 - x2_) * (py - y2_) - (y0 - y2_) * (px - x2_)) > 0.0)

        covered = (inside(p1x, p1y, sx0, sy0, sx1, sy1, sx2, sy2)
                   or inside(p2x, p2y, sx0, sy0, sx1, sy1, sx2, sy2))
        visited = {seed}
        stack = [seed]
        max_d = d_seed

        while stack:
            fi = stack.pop()
            for nb in adj_l[fi]:
                if nb in visited:
                    continue
                ia, ib, ic = tri_l[nb]
                ax, ay, az = pos_l[ia]; bx, by, bz = pos_l[ib]; cx, cy, cz = pos_l[ic]
                rx0 = (ax - v0x) * u1x + (ay - v0y) * u1y + (az - v0z) * u1z
                rx1 = (bx - v0x) * u1x + (by - v0y) * u1y + (bz - v0z) * u1z
                rx2 = (cx - v0x) * u1x + (cy - v0y) * u1y + (cz - v0z) * u1z
                if (rx0 < t_xmin and rx1 < t_xmin and rx2 < t_xmin) or (rx0 > t_xmax and rx1 > t_xmax and rx2 > t_xmax):
                    continue
                ry0 = (ax - v0x) * u2x + (ay - v0y) * u2y + (az - v0z) * u2z
                ry1 = (bx - v0x) * u2x + (by - v0y) * u2y + (bz - v0z) * u2z
                ry2 = (cx - v0x) * u2x + (cy - v0y) * u2y + (cz - v0z) * u2z
                if (ry0 < 0.0 and ry1 < 0.0 and ry2 < 0.0) or (ry0 > y2 and ry1 > y2 and ry2 > y2):
                    continue
                na = (rx1 - rx0) * (ry2 - ry0) - (ry1 - ry0) * (rx2 - rx0)
                if sign_s * na <= area_eps:
                    continue
                nd, _ = eval_face(nb)
                if nd > delta:
                    continue
                visited.add(nb)
                if len(visited) > max_patch:
                    return math.inf
                if nd > max_d:
                    max_d = nd
                if not covered:
                    covered = (inside(p1x, p1y, rx0, ry0, rx1, ry1, rx2, ry2)
                               or inside(p2x, p2y, rx0, ry0, rx1, ry1, rx2, ry2))
                stack.append(nb)

        if not covered:
            return math.inf

        half_edges = {}
        for fi in visited:
            u, v, w = tri_l[fi]
            for a, b in ((u, v), (v, w), (w, u)):
                rev = (b, a)
                c_rev = half_edges.get(rev, 0)
                if c_rev > 0:
                    if c_rev == 1:
                        del half_edges[rev]
                    else:
                        half_edges[rev] = c_rev - 1
                else:
                    half_edges[(a, b)] = half_edges.get((a, b), 0) + 1

        eps_t = 1e-11 * area_t
        ex1 = x2 - l1; ey1 = y2; ex2 = -x2; ey2 = -y2
        for a, b in half_edges:
            ax, ay, az = pos_l[a]; bx, by, bz = pos_l[b]
            px = (ax - v0x) * u1x + (ay - v0y) * u1y + (az - v0z) * u1z
            py = (ax - v0x) * u2x + (ay - v0y) * u2y + (az - v0z) * u2z
            qx = (bx - v0x) * u1x + (by - v0y) * u1y + (bz - v0z) * u1z
            qy = (bx - v0x) * u2x + (by - v0y) * u2y + (bz - v0z) * u2z
            lo = 0.0; hi = 1.0
            fp = l1 * py - eps_t; fq = l1 * qy - eps_t; df = fq - fp
            if df == 0.0:
                if fp <= 0.0:
                    continue
            elif df > 0.0:
                t = -fp / df
                if t > lo:
                    lo = t
            else:
                t = -fp / df
                if t < hi:
                    hi = t
            if lo >= hi:
                continue
            fp = ex1 * py - ey1 * (px - l1) - eps_t
            fq = ex1 * qy - ey1 * (qx - l1) - eps_t
            df = fq - fp
            if df == 0.0:
                if fp <= 0.0:
                    continue
            elif df > 0.0:
                t = -fp / df
                if t > lo:
                    lo = t
            else:
                t = -fp / df
                if t < hi:
                    hi = t
            if lo >= hi:
                continue
            fp = ex2 * (py - y2) - ey2 * (px - x2) - eps_t
            fq = ex2 * (qy - y2) - ey2 * (qx - x2) - eps_t
            df = fq - fp
            if df == 0.0:
                if fp <= 0.0:
                    continue
            elif df > 0.0:
                t = -fp / df
                if t > lo:
                    lo = t
            else:
                t = -fp / df
                if t < hi:
                    hi = t
            if hi > lo:
                return math.inf

        return max_d + 4e-11 * l_max


def _directed_surface_distance(src_pos, src_tri, tgt_bvh, *, distance_budget,
                               memory_bytes=DEFAULT_LIMITS['memory_bytes'],
                               init_lower=0.0, stop_above=None,
                               rtol=DISTANCE_RTOL, atol=DISTANCE_ATOL_SCALE):
    """Compute guaranteed (lower, upper) bounds on sup_{p in src} d(p, tgt)."""
    work_bytes = max(65536, min(int(memory_bytes) // 8, 64 * 1024 * 1024))
    # Keep input/BVH storage and scratch for queries, child construction
    # and bound calculations separate from the subdivision queue. Each
    # pending face has 9 coordinates, 3 distances, 3 indices, an upper
    # bound and a cumulative midpoint error.
    # Reserve four copies for filtering, sorting and joining the frontier.
    fixed = _distance_storage(src_pos, src_tri, tgt_bvh.positions, tgt_bvh.triangles_orig)
    queue_bytes = memory_bytes - fixed - 3 * work_bytes
    bytes_per_face = 4 * 17 * 8
    queue_limit = queue_bytes // bytes_per_face
    require(len(src_tri) <= queue_limit, 'RIG_LIMIT_MEMORY',
            'Surface distance subdivision storage exceeds memory budget.')
    v_dist, v_tri, tests, vertex_lower = tgt_bvh.query(
        src_pos, budget=distance_budget, used=0, memory_bytes=memory_bytes)
    lower = max(float(init_lower), vertex_lower)
    ub_batch = max(1, min(65536, work_bytes // 2048))
    sub_batch = max(1, min(4096, work_bytes // 8192))

    def charge_tests(n_pairs):
        nonlocal tests
        tests += int(n_pairs)
        require(tests <= distance_budget, 'MODEL3D_LOD_METRIC_BUDGET',
                'Surface distance work budget exceeded.',
                expected=distance_budget, observed=tests,
                correction='Increase distance_budget within its allowed range.')

    def prune_threshold(cur_lower):
        thresh = cur_lower + max(rtol * cur_lower, atol)
        if stop_above is not None and stop_above < thresh:
            return stop_above
        return thresh

    a_idx, b_idx, c_idx = src_tri[:, 0], src_tri[:, 1], src_tri[:, 2]
    pts = src_pos[src_tri]
    vd = np.stack([v_dist[a_idx], v_dist[b_idx], v_dist[c_idx]], axis=1)
    vt = np.stack([v_tri[a_idx], v_tri[b_idx], v_tri[c_idx]], axis=1)

    def compute_ub(p_tri, d_tri, t_tri):
        e01 = np.linalg.norm(p_tri[:, 1] - p_tri[:, 0], axis=1)
        e12 = np.linalg.norm(p_tri[:, 2] - p_tri[:, 1], axis=1)
        e20 = np.linalg.norm(p_tri[:, 0] - p_tri[:, 2], axis=1)
        longest = np.maximum(np.maximum(e01, e12), e20)
        ub_lip = np.minimum(
            d_tri.max(axis=1) + longest * _INV_SQRT3,
            np.minimum(
                d_tri[:, 0] + np.maximum(e01, e20),
                np.minimum(d_tri[:, 1] + np.maximum(e01, e12),
                           d_tri[:, 2] + np.maximum(e12, e20)),
            ),
        )
        same = (t_tri[:, 0] == t_tri[:, 1]) & (t_tri[:, 1] == t_tri[:, 2])
        ub = np.where(same, d_tri.max(axis=1), ub_lip * (1. + 8.*_EPS))
        diff_idx = np.flatnonzero(~same)
        for dstart in range(0, len(diff_idx), ub_batch):
            cidx = diff_idx[dstart:dstart + ub_batch]
            dp = p_tri[cidx]
            dt = t_tri[cidx]
            best_c = ub[cidx].copy()
            n_pairs = 3 * len(cidx)
            for k in range(3):
                tk = dt[:, k]
                ta = tgt_bvh.a[tk][:, None, :]
                tb = tgt_bvh.b[tk][:, None, :]
                tc = tgt_bvh.c[tk][:, None, :]
                charge_tests(n_pairs)
                d2 = _point_tri_d2(dp, ta, tb, tc)
                best_c = np.minimum(best_c, np.sqrt(np.maximum(0.0, d2.max(axis=1))))
            ub[cidx] = best_c
        return ub

    # Subdivision cannot improve the witness at an original vertex. Keep
    # its uncertainty in the upper bound even if the lower bound is zero.
    pruned_ub = float(v_dist.max())
    ub = compute_ub(pts, vd, vt)
    if stop_above is not None and pruned_ub > stop_above:
        return lower, max(pruned_ub, float(ub.max())), tests
    thresh = prune_threshold(lower)
    keep = ub > thresh
    if not keep.all():
        pruned_ub = max(pruned_ub, float(ub[~keep].max()))
    pts, vd, vt, ub = pts[keep], vd[keep], vt[keep], ub[keep]

    if len(pts):
        cen = pts.mean(axis=1)
        cd, ct, tests, cmax = tgt_bvh.query(cen, budget=distance_budget, used=tests,
                                            memory_bytes=memory_bytes)
        cmax -= 4.*_EPS  # The rounded centroid may be off the source face.
        if cmax > lower:
            lower = cmax
            if stop_above is not None and lower > stop_above:
                return lower, max(lower, pruned_ub, float(ub.max())), tests
        ub_c = np.empty(len(pts), dtype=np.float64)
        for cstart in range(0, len(pts), ub_batch):
            cstop = min(len(pts), cstart + ub_batch)
            c_pts_slice = pts[cstart:cstop]
            c_ct = ct[cstart:cstop]
            ta = tgt_bvh.a[c_ct][:, None, :]
            tb = tgt_bvh.b[c_ct][:, None, :]
            tc = tgt_bvh.c[c_ct][:, None, :]
            charge_tests(3 * len(c_pts_slice))
            d2_c = _point_tri_d2(c_pts_slice, ta, tb, tc)
            ub_c[cstart:cstop] = np.sqrt(np.maximum(0.0, d2_c.max(axis=1)))
        rc = np.linalg.norm(pts - cen[:, None, :], axis=2).max(axis=1)
        ub = np.minimum(ub, np.minimum(ub_c, (cd + rc) * (1. + 8.*_EPS)))
        thresh = prune_threshold(lower)
        keep = ub > thresh
        if not keep.all():
            pruned_ub = max(pruned_ub, float(ub[~keep].max()))
        pts, vd, vt, ub, ct = pts[keep], vd[keep], vt[keep], ub[keep], ct[keep]

        if len(pts):
            # Projection builds Python adjacency and coordinate lists that
            # remain live through subdivision, plus temporary edge arrays.
            queue_bytes -= 192 * len(tgt_bvh.positions) + 1024 * tgt_bvh.n_tris
            queue_limit = queue_bytes // bytes_per_face
            require(len(pts) <= queue_limit, 'RIG_LIMIT_MEMORY',
                    'Surface distance projection and subdivision exceed memory budget.')
            thresh = prune_threshold(lower)
            surv = np.ones(len(pts), dtype=bool)
            for idx_i in range(len(pts)):
                pb = tgt_bvh.projection_patch_bound(pts[idx_i].tolist(), int(ct[idx_i]), thresh)
                if pb < ub[idx_i]:
                    ub[idx_i] = pb
                if ub[idx_i] <= thresh:
                    if ub[idx_i] > pruned_ub:
                        pruned_ub = float(ub[idx_i])
                    surv[idx_i] = False
            pts, vd, vt, ub = pts[surv], vd[surv], vt[surv], ub[surv]

    subs = 0
    errors = np.zeros(len(pts))
    while len(pts):
        thresh = prune_threshold(lower)
        keep = ub > thresh
        if not keep.all():
            pruned_ub = max(pruned_ub, float(ub[~keep].max()))
        if not keep.any():
            pts = pts[:0]
            ub = ub[:0]
            break
        if not keep.all():
            pts, vd, vt, ub, errors = pts[keep], vd[keep], vt[keep], ub[keep], errors[keep]
        if subs >= _MAX_DISTANCE_SUBDIVISIONS:
            break
        # Each parent may leave four children. Check before allocating any
        # copies, including the sorted remainder and the unfiltered children.
        k_sub = min(len(pts), sub_batch, _MAX_DISTANCE_SUBDIVISIONS - subs,
                    (queue_limit - len(pts)) // 3)
        require(k_sub > 0, 'RIG_LIMIT_MEMORY',
                'Surface distance subdivision queue exceeds memory budget.')
        if k_sub < len(pts):
            order_ub = np.argsort(-ub, kind='mergesort')
            part = order_ub[:k_sub]
            rest = order_ub[k_sub:]
        else:
            part, rest = slice(None), None
        p_sub, d_sub, t_sub, ub_sub = pts[part], vd[part], vt[part], ub[part]

        subs += len(p_sub)
        m01 = 0.5 * (p_sub[:, 0] + p_sub[:, 1])
        m12 = 0.5 * (p_sub[:, 1] + p_sub[:, 2])
        m20 = 0.5 * (p_sub[:, 2] + p_sub[:, 0])
        mids = np.vstack([m01, m12, m20])
        md, mt, tests, mmax = tgt_bvh.query(mids, budget=distance_budget, used=tests,
                                            memory_bytes=memory_bytes)
        # A rounded midpoint is at most two epsilons from the exact
        # average in the normalized cube. Interpolation carries forward
        # at most the largest existing displacement on the parent.
        child_error = errors[part] + 2.*_EPS
        mmax -= float(child_error.max())
        if mmax > lower:
            lower = mmax
            if stop_above is not None and lower > stop_above:
                return lower, max(lower, pruned_ub, float(ub.max())), tests
        n = len(p_sub)
        d01, d12, d20 = md[:n], md[n:2 * n], md[2 * n:]
        t01, t12, t20 = mt[:n], mt[n:2 * n], mt[2 * n:]

        v0, v1, v2 = p_sub[:, 0], p_sub[:, 1], p_sub[:, 2]
        c_pts = np.concatenate([
            np.stack([v0, m01, m20], axis=1),
            np.stack([m01, v1, m12], axis=1),
            np.stack([m20, m12, v2], axis=1),
            np.stack([m01, m12, m20], axis=1),
        ], axis=0)
        c_vd = np.concatenate([
            np.stack([d_sub[:, 0], d01, d20], axis=1),
            np.stack([d01, d_sub[:, 1], d12], axis=1),
            np.stack([d20, d12, d_sub[:, 2]], axis=1),
            np.stack([d01, d12, d20], axis=1),
        ], axis=0)
        c_vt = np.concatenate([
            np.stack([t_sub[:, 0], t01, t20], axis=1),
            np.stack([t01, t_sub[:, 1], t12], axis=1),
            np.stack([t20, t12, t_sub[:, 2]], axis=1),
            np.stack([t01, t12, t20], axis=1),
        ], axis=0)
        c_errors = np.tile(child_error, 4)
        c_ub = np.minimum(compute_ub(c_pts, c_vd, c_vt) + c_errors, np.tile(ub_sub, 4))
        thresh = prune_threshold(lower)
        ck = c_ub > thresh
        if not ck.all():
            pruned_ub = max(pruned_ub, float(c_ub[~ck].max()))
        c_pts, c_vd, c_vt, c_ub = c_pts[ck], c_vd[ck], c_vt[ck], c_ub[ck]

        if rest is not None:
            pts = np.concatenate([pts[rest], c_pts])
            vd = np.concatenate([vd[rest], c_vd])
            vt = np.concatenate([vt[rest], c_vt])
            ub = np.concatenate([ub[rest], c_ub])
            errors = np.concatenate([errors[rest], c_errors[ck]])
        else:
            pts, vd, vt, ub = c_pts, c_vd, c_vt, c_ub
            errors = c_errors[ck]

    upper = max(lower, pruned_ub, float(ub.max()) if len(ub) else 0.0)
    return lower, upper, tests


def _translation_errors(positions, origin, local):
    """Largest absolute subtraction residual on each axis, in meters."""
    # TwoDiff recovers the exact low part of positions - origin even when
    # both the subtraction and the inverse translation would round.
    virtual_origin = positions - local
    residual = (positions - (local + virtual_origin)) + (virtual_origin - origin)
    return np.max(np.abs(residual), axis=0)


def _distance_storage(src_pos, src_tri, tgt_pos, tgt_tri):
    return (len(src_pos) + len(tgt_pos)) * 128 + (len(src_tri) + len(tgt_tri)) * 512


def _surface_distance(source, target, distance_budget, *,
                      memory_bytes=DEFAULT_LIMITS['memory_bytes'], stop_above=None):
    """Symmetric spatially indexed surface-to-surface distance bound in both directions."""
    # A shared corner keeps nearby coordinates small, but subtracting it
    # can erase features on a distant component. Bound both displacements.
    origin = np.minimum(source.positions.min(axis=0), target.positions.min(axis=0))
    s_local = source.positions - origin
    t_local = target.positions - origin
    max_span = float(max(np.max(np.abs(s_local)), np.max(np.abs(t_local))))
    require(max_span > 0.0 and math.isfinite(max_span),
            'MODEL3D_LOD_NUMERIC', 'Metrics support finite nonflat geometry in bounded canonical coordinates.')
    _, exp = math.frexp(max_span)
    # Barycentric interpolation moves every face point by at most the
    # maximum vertex displacement. Sum the two L1 bounds, rounding outwards.
    error = math.fsum([*_translation_errors(source.positions, origin, s_local),
                       *_translation_errors(target.positions, origin, t_local)])
    if error:
        error = math.nextafter(error, math.inf)
    with np.errstate(under='ignore'):
        s_pos = np.ldexp(s_local, -exp)
        t_pos = np.ldexp(t_local, -exp)
    require(np.array_equal(np.ldexp(s_pos, exp), s_local)
            and np.array_equal(np.ldexp(t_pos, exp), t_local),
            'MODEL3D_LOD_NUMERIC', 'Distance scaling loses coordinate precision.')
    s_tri = np.asarray(source.triangles, dtype=np.int64)
    t_tri = np.asarray(target.triangles, dtype=np.int64)
    for pos, tri in ((s_pos, s_tri), (t_pos, t_tri)):
        verts = pos[tri]
        n = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
        den = np.einsum('ij,ij->i', n, n)
        require(np.all(den > 0.0) and np.isfinite(den).all(),
                'MODEL3D_LOD_NUMERIC', 'Distance metric requires stable triangles.')
    stop_scaled = math.ldexp(float(stop_above), -exp) if stop_above is not None else None
    bvh_target = _TriangleBVH(t_pos, t_tri)
    fl, fu, ft = _directed_surface_distance(
        s_pos, s_tri, bvh_target, distance_budget=distance_budget,
        memory_bytes=memory_bytes, stop_above=stop_scaled,
    )
    del bvh_target

    def upper_m(value):
        meters = math.ldexp(value, exp)
        return math.nextafter(meters + error, math.inf) if error else meters

    def lower_m(value):
        meters = math.ldexp(value, exp)
        return max(0., math.nextafter(meters - error, -math.inf)) if error else meters

    if stop_scaled is not None and fl > stop_scaled:
        return dict(
            lower_bound=lower_m(fl),
            upper_bound=upper_m(fu),
            forward_max=upper_m(fu),
            reverse_max=None,
            tests=[ft, 0],
            tolerance=dict(relative=DISTANCE_RTOL, absolute_m=math.ldexp(DISTANCE_ATOL_SCALE, exp)),
        )
    bvh_source = _TriangleBVH(s_pos, s_tri)
    rl, ru, rt = _directed_surface_distance(
        t_pos, t_tri, bvh_source, distance_budget=distance_budget,
        memory_bytes=memory_bytes, stop_above=stop_scaled,
    )
    return dict(
        lower_bound=lower_m(max(fl, rl)),
        upper_bound=upper_m(max(fu, ru)),
        forward_max=upper_m(fu),
        reverse_max=upper_m(ru),
        tests=[ft, rt],
        tolerance=dict(relative=DISTANCE_RTOL, absolute_m=math.ldexp(DISTANCE_ATOL_SCALE, exp)),
    )


def _raster_tile(mask, triangle, x, y):
    positive = np.ones(mask.shape, dtype=bool)
    negative = np.ones(mask.shape, dtype=bool)
    for i in range(3):
        a, b = triangle[i-1], triangle[i]
        edge = (b[0]-a[0]) * (y-a[1]) - (b[1]-a[1]) * (x-a[0])
        positive &= edge >= 0
        negative &= edge <= 0
    mask |= positive | negative


def _silhouette(mesh,axes,bounds,resolution,pixel_budget,memory_bytes):
    minimum,maximum=bounds;extent=maximum-minimum
    require(np.all(extent>0),'MODEL3D_LOD_METRIC','Silhouette planes need nonzero extents.')
    # Reserve both masks and their union, projected vertices and faces,
    # plus the coordinate vector and small fixed arrays. A row tile holds
    # two edge arrays during reassignment, sign masks and ufunc scratch.
    fixed = 3*resolution**2 + 64*(len(mesh.positions) + len(mesh.triangles)) + 8192
    tile_pixels = (memory_bytes - fixed) // 64
    require(tile_pixels >= resolution, 'RIG_LIMIT_MEMORY',
            'Silhouette masks and raster working space exceed memory budget.')
    centers = np.arange(resolution, dtype=np.float64) + .5
    uv=(mesh.positions[:,axes]-minimum)/extent*(resolution-2)+.5
    mask=np.zeros((resolution,resolution),dtype=bool);operations=0
    for t in uv[mesh.triangles]:
        low=np.maximum(0,np.floor(t.min(axis=0)).astype(int));high=np.minimum(resolution-1,np.ceil(t.max(axis=0)).astype(int))
        operations+=int(np.prod(high-low+1))
        require(operations<=pixel_budget,'MODEL3D_LOD_METRIC_BUDGET','Silhouette raster budget exceeded.',
                expected=pixel_budget,observed=operations,correction='Increase pixel_budget within its allowed range.')
        x0, y0 = low
        x1, y1 = high + 1
        rows = tile_pixels // int(x1-x0)
        for start in range(y0, y1, rows):
            stop = min(start+rows, y1)
            _raster_tile(mask[start:stop, x0:x1], t, centers[None, x0:x1], centers[start:stop, None])
    return mask


def _metric_surface(mesh):
    """Keep only triangle vertices, preserving face order and distinct coincident indices."""
    surface = copy.copy(mesh)
    positions, triangles = np.asarray(mesh.positions), np.asarray(mesh.triangles)
    require(triangles.ndim == 2 and triangles.shape[1] == 3 and len(triangles)
            and triangles.dtype.kind in 'iu' and triangles.min() >= 0 and triangles.max() < len(positions),
            'MODEL3D_LOD_METRIC', 'Surface metrics require valid indexed triangles.', asset=mesh.id)
    used = np.zeros(len(positions), dtype=bool)
    used[triangles] = True
    if not used.all():
        positions = positions[used]
        triangles = np.cumsum(used, dtype=np.int64)[triangles] - 1
    positions = _portable_vertex_data(positions, mesh.id+':positions')
    surface.positions = np.asarray(positions, dtype=np.float64)
    surface.triangles = triangles
    require(np.isfinite(surface.positions).all() and np.max(np.abs(surface.positions)) <= 1e10
            and np.min(np.ptp(surface.positions, axis=0)) >= 1e-10,
            'MODEL3D_LOD_NUMERIC', 'Metrics support finite nonflat geometry in bounded canonical coordinates.')
    return surface


def compare_meshes(source,target,*,resolution=64,distance_budget=DEFAULT_DISTANCE_BUDGET,
                   pixel_budget=DEFAULT_PIXEL_BUDGET,limits=None,_stop_above=None):
    """Symmetric bounded surface-to-surface distance, closed-mesh volume, and three orthographic pixel IoUs."""
    limits=_limits(limits)
    require(type(resolution) is int and 8<=resolution<=256,
            'MODEL3D_LOD_METRIC','Metric resolution exceeds bounded range.')
    require(type(distance_budget) is int and 1<=distance_budget<=MAX_DISTANCE_BUDGET,
            'MODEL3D_LOD_METRIC_BUDGET','Invalid metric work budget.')
    require(type(pixel_budget) is int and 1<=pixel_budget<=20_000_000,
            'MODEL3D_LOD_METRIC_BUDGET','Invalid metric work budget.')
    # Check the input estimate before allocating vertex masks or compact copies.
    est_bytes = _distance_storage(source.positions, source.triangles, target.positions, target.triangles)
    require(est_bytes <= limits['memory_bytes'], 'RIG_LIMIT_MEMORY',
            'Surface distance working estimate exceeds memory budget before allocation.')
    source,target=_metric_surface(source),_metric_surface(target)
    dist=_surface_distance(source,target,distance_budget,memory_bytes=limits['memory_bytes'],stop_above=_stop_above)
    minimum = np.minimum(source.positions.min(axis=0), target.positions.min(axis=0))
    maximum = np.maximum(source.positions.max(axis=0), target.positions.max(axis=0))
    views={}
    for label,axes in [('front',(0,1)),('side',(2,1)),('top',(0,2))]:
        bounds=(minimum[list(axes)], maximum[list(axes)])
        a=_silhouette(source,axes,bounds,resolution,pixel_budget,limits['memory_bytes'])
        b=_silhouette(target,axes,bounds,resolution,pixel_budget,limits['memory_bytes'])
        union=int(np.count_nonzero(a|b));require(union>0,'MODEL3D_LOD_METRIC','Silhouette contains no sampled pixels.')
        views[label]=dict(iou=float(np.count_nonzero(a&b)/union),source_pixels=int(a.sum()),target_pixels=int(b.sum()))
        del a, b
    volume=compare_mesh_volumes(
        closed_mesh_volume(source.positions,source.triangles),
        closed_mesh_volume(target.positions,target.triangles),
    )
    return dict(
        surface_distance_max=dist['upper_bound'],
        surface_distance_lower_bound=dist['lower_bound'],
        surface_distance_forward_max=dist['forward_max'],
        surface_distance_reverse_max=dist['reverse_max'],
        surface_distance_tolerance=dist['tolerance'],
        distance_tests=dist['tests'],
        silhouettes=views,
        resolution=resolution,
        volume=volume,
        limitations=[
            'Surface distance is a bounded spatial-index upper bound over referenced vertices and triangle interiors in both directions within search tolerance, not visual or artistic approval.',
            'Three orthographic pixel views do not establish all-view silhouette or visual approval.',
            'Enclosed volume is reported only for closed manifold consistently wound meshes; open meshes record volume as unavailable.',
        ],
    )


@dataclass(frozen=True)
class LODResult:
    levels: tuple[Geometry,...]
    report: dict
    receipt: bytes


def _receipt(report):
    return (json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def _untextured(geometry):
    return not geometry.images and not geometry.textures


def _require_lod_source(model):
    require(not model.skeleton and not model.weights and not model.clips,'MODEL3D_LOD_ATTRIBUTE','Rigged/animated input requires a skin-aware simplifier.')
    require(not model.report.get('obj_has_vertex_payload'), 'MODEL3D_LOD_ATTRIBUTE',
            'OBJ vertex positions must contain only XYZ. Extra vertex fields and #MRGB colors require another importer.')


def _metadata_hashes(geometry):
    # JSON normalizes native tuples to arrays on disk. Preserve the existing
    # material fingerprint and bind the other retained glTF resources too.
    hashes={}
    for key in ('materials','samplers','extensions_used'):
        data=json.dumps(getattr(geometry,key),sort_keys=True,allow_nan=False).encode()
        hashes[key+'_sha256']=hashlib.sha256(data).hexdigest()
    return hashes


def _verify_geometry(geometry,expected_meshes,report):
    require(_untextured(geometry),'MODEL3D_LOD_CHANGED','Images or textures added after measurement.')
    try:
        matches=([(m.id,mesh_hash(m)) for m in geometry.meshes]==expected_meshes and
                 all(report[key]==digest for key,digest in _metadata_hashes(geometry).items()))
    except (TypeError,ValueError,OverflowError,RecursionError,AttributeError):
        matches=False
    require(matches,'MODEL3D_LOD_CHANGED','Mesh data, part order or material resources differ from measurement.')


def _aggregate_volume(parts):
    vols=[p['comparison']['volume'] for p in parts]
    if all(v['available'] for v in vols):
        src=math.fsum(v['source_m3'] for v in vols)
        tgt=math.fsum(v['target_m3'] for v in vols)
        delta=tgt-src
        if math.isfinite(src) and math.isfinite(tgt) and math.isfinite(delta):
            ratio=(tgt/src) if src>0.0 else None
            rel=(delta/src) if src>0.0 else None
            return dict(available=True,closed=True,unit='cubic_meter',
                        source_m3=float(src),target_m3=float(tgt),delta_m3=float(delta),
                        relative_change=float(rel) if rel is not None else None,
                        ratio=float(ratio) if ratio is not None else None)
    return dict(available=False,closed=all(v['closed'] for v in vols),unit='cubic_meter',
                source_m3=None,target_m3=None,delta_m3=None,
                relative_change=None,ratio=None,
                reason='one or more parts do not have an enclosed volume')


def _measure_part(source, target, policy):
    comparison = compare_meshes(source, target, distance_budget=policy['distance_budget'],
                                pixel_budget=policy['pixel_budget'], limits=policy['native_limits'],
                                _stop_above=policy['max_distance_m'])
    require(comparison['surface_distance_max'] <= policy['max_distance_m']
            and all(view['iou'] >= policy['min_silhouette_iou'] for view in comparison['silhouettes'].values()),
            'MODEL3D_LOD_QUALITY', 'LOD exceeds explicit measured quality thresholds.', asset=source.id)
    return comparison


def generate_lods(geometry,*,cell_sizes,source_version,regenerate_normals=False,max_distance=.1,min_silhouette_iou=.85,
                  distance_budget=DEFAULT_DISTANCE_BUDGET,pixel_budget=DEFAULT_PIXEL_BUDGET,
                  budgets=None,per_part=None,protected_vertices=None,limits=None):
    """Generate LOD0 plus explicit increasing grid sizes. Reject unmet budgets/quality.

    Each distance direction per mesh covers referenced vertices and triangle interiors
    with a spatially indexed upper bound within distance_budget point-triangle
    tests. Each mesh view allows pixel_budget raster tests. Closed meshes also
    record before/after enclosed volume; open meshes mark volume unavailable.
    Mesh/material identities and independent parts remain.
    Simplification supports smooth untextured position-only geometry; NORMAL may
    be replaced only under regenerate_normals=True. UV/hard-edge/morph data reject.
    """
    limits=_limits(limits);validate_geometry(geometry,limits)
    require(type(regenerate_normals) is bool,'MODEL3D_LOD_POLICY','Normal policy must be boolean.')
    require(isinstance(cell_sizes,(list,tuple)) and 2<=len(cell_sizes)<=5 and all(type(v) in (int,float) and 0<v<=1e100 and math.isfinite(v) for v in cell_sizes)
            and all(a<b for a,b in zip(cell_sizes,cell_sizes[1:])), 'MODEL3D_LOD_POLICY','Supply 2–5 strictly increasing positive cell sizes.')
    require(type(max_distance) in (int,float) and 0<=max_distance<=1e100 and math.isfinite(max_distance)
            and type(min_silhouette_iou) in (int,float) and 0<=min_silhouette_iou<=1,'MODEL3D_LOD_POLICY','Invalid distance/silhouette thresholds.')
    require(budgets is None or (isinstance(budgets,dict) and set(budgets)<= {'vertices','triangles','materials','texture_pixels'}),'MODEL3D_LOD_BUDGET','Unknown budget.')
    require(per_part is None or isinstance(per_part,dict),'MODEL3D_LOD_BUDGET','Part budgets must be a mapping.')
    require(protected_vertices is None or isinstance(protected_vertices,dict),'MODEL3D_LOD_POLICY','Protected vertices must be a mesh mapping.')
    protected_vertices=dict(protected_vertices or {})
    require(set(protected_vertices)<=set(geometry.by_id()),'MODEL3D_LOD_POLICY','Unknown protected mesh ID.')
    budgets=dict(budgets or {});per_part=dict(per_part or {})
    require(set(per_part)<=set(geometry.by_id()) and all(isinstance(v,dict) and set(v)<={'vertices','triangles'} for v in per_part.values()),'MODEL3D_LOD_BUDGET','Invalid per-part budget.')
    for value in [*budgets.values(),*(v for p in per_part.values() for v in p.values())]:
        require(type(value) is int and 0<value<=2**53-1,'MODEL3D_LOD_BUDGET','Budgets must be bounded positive integers.')
    require(_untextured(geometry),'MODEL3D_LOD_ATTRIBUTE','Textured simplification needs a UV-aware backend; retain source and choose another policy.')
    require(len(geometry.materials)<=budgets.get('materials',4096),'MODEL3D_LOD_BUDGET','Material budget exceeded.')
    estimated=sum(m.positions.nbytes+m.triangles.nbytes+sum(a.nbytes for a in m.attributes.values())
                  for m in geometry.meshes)*(len(cell_sizes)+2)*4
    require(estimated<=limits['memory_bytes'],'MODEL3D_LOD_BUDGET','Retained LOD working memory exceeds budget before copies.')
    policy=dict(distance_budget=distance_budget,pixel_budget=pixel_budget,
                max_distance_m=float(max_distance),min_silhouette_iou=float(min_silhouette_iou),
                native_limits=dict(limits))
    source=copy.deepcopy(geometry);levels=[source];reports=[]
    for size in cell_sizes:
        result=copy.deepcopy(geometry);parts=[]
        for i,m in enumerate(geometry.meshes):
            candidate=copy.deepcopy(m)
            if regenerate_normals and set(candidate.attributes)<={'NORMAL'}:candidate.attributes={}
            reduced=vertex_cluster_remesh(candidate,cell_size=size,source_version=source_version,limits=limits,protected_vertices=protected_vertices.get(m.id,()))
            comparison=_measure_part(m,reduced.mesh,policy)
            part_budget=per_part.get(m.id,{})
            require(len(reduced.mesh.positions)<=part_budget.get('vertices',limits['vertices']) and len(reduced.mesh.triangles)<=part_budget.get('triangles',limits['triangles']),'MODEL3D_LOD_BUDGET','Part exceeds its budget.',asset=m.id)
            result.meshes[i]=reduced.mesh;parts.append(dict(mesh=m.id,source_sha256=mesh_hash(m),sha256=mesh_hash(reduced.mesh),remesh=reduced.report,comparison=comparison))
        validate_geometry(result,limits)
        require(result.vertex_count<=budgets.get('vertices',limits['vertices']) and result.triangle_count<=budgets.get('triangles',limits['triangles']),'MODEL3D_LOD_BUDGET','LOD exceeds hard asset budget.')
        require(result.triangle_count<levels[-1].triangle_count,'MODEL3D_LOD_REDUCTION','Each requested LOD must actually reduce triangle count; choose different explicit cells.')
        levels.append(result);reports.append(dict(level=len(levels)-1,cell_size=size,vertices=result.vertex_count,triangles=result.triangle_count,volume=_aggregate_volume(parts),parts=parts))
    policy.update(regenerate_normals=regenerate_normals,budgets=dict(budgets),per_part=copy.deepcopy(per_part),
                  protected_vertices={k:list(v) for k,v in protected_vertices.items()})
    report=dict(schema_version=1,kind='hatch-model3d-lods',source_version=source_version,
                source_meshes={m.id:mesh_hash(m) for m in geometry.meshes},policy=policy,
                **_metadata_hashes(geometry),levels=reports,source_preserved=True,
                limitations=['Smooth position-only remeshing; no texture/UV/hard-edge/morph simplification.',
                             'Vertex clustering can lose volume on closed CAD/hard-edge parts with fine fillets; inspect the recorded before/after volume.',
                             'Self-intersection measurements unavailable; source orientation/manifold/boundary gates execute.',
                             'Registry publication and nonmesh dependency invalidation remain with owning lifecycle service.'])
    return LODResult(tuple(levels),report,_receipt(report))


def _measure_encoded_level(directory, level, format, source, policy):
    from rig_import import load_character_model
    from rig_errors import sha256
    encoded = load_character_model(directory/f'model.{format}', limits=policy['native_limits']).geometry
    # Interchange checks each part's face corners in native order. Imported
    # IDs can differ, particularly for OBJ, so retain the source IDs here.
    require(len(encoded.meshes) == len(source.meshes), 'MODEL3D_EXPORT_ROUNDTRIP',
            'Encoded LOD changed mesh partitioning.')
    parts = [dict(mesh=m.id, comparison=_measure_part(m, decoded, policy))
             for m, decoded in zip(source.meshes, encoded.meshes)]
    return dict(level=level, manifest_sha256=sha256(directory/'manifest.json'),
                vertices=encoded.vertex_count, triangles=encoded.triangle_count,
                parts=parts, volume=_aggregate_volume(parts))


def export_lods(result,destination,*,format='glb',source_snapshot=None):
    """Exclusively publish all actual LOD exports, sourceLOD0 and reports together."""
    destination, _ = _publish_lods(result, destination, format=format, source_snapshot=source_snapshot)
    return destination


def _publish_lods(result, destination, *, format, source_snapshot):
    from model3d_interchange import export_mesh
    require(isinstance(result,LODResult),'MODEL3D_LOD_INPUT','Expected generated LOD result.')
    try:
        unchanged=_receipt(result.report)==result.receipt
    except (TypeError,ValueError,OverflowError,RecursionError):
        unchanged=False
    require(unchanged,'MODEL3D_LOD_CHANGED','LOD report changed after measurement.')
    report=json.loads(result.receipt)
    limits=report['policy']['native_limits']
    require(len(result.levels)==len(report['levels'])+1,'MODEL3D_LOD_CHANGED','LOD count changed after measurement.')
    # JSON object keys are sorted. The part list retains the measured mesh order.
    source_meshes=[(p['mesh'],report['source_meshes'][p['mesh']]) for p in report['levels'][0]['parts']]
    _verify_geometry(result.levels[0],source_meshes,report)
    for level,record in zip(result.levels[1:],report['levels']):
        _verify_geometry(level,[(p['mesh'],p['sha256']) for p in record['parts']],report)
    if source_snapshot is not None:
        _require_lod_source(source_snapshot.model)
        _verify_geometry(source_snapshot.model.geometry,source_meshes,report)
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.model3d-lod-',dir=destination.parent))
    try:
        report['encoded']=dict(format=format,levels=[])
        for i,g in enumerate(result.levels):
            original=source_snapshot if i==0 else None
            directory=stage/f'lod{i}'
            export_mesh(original.model.geometry if original else g,directory,format=format,source_snapshot=original,limits=limits)
            report['encoded']['levels'].append(
                _measure_encoded_level(directory,i,format,result.levels[0],report['policy']))
        descriptor=save_geometry(stage,result.levels[0],limits=limits)
        # save_geometry only validates the in-memory geometry. Reload the staged bundle with the
        # recorded limits, as a later reader would, so archive_bytes/archive_files are enforced too.
        stored=load_geometry(stage,descriptor,limits)
        _verify_geometry(stored,source_meshes,report)
        (stage/'source.json').write_text(json.dumps(descriptor,sort_keys=True,indent=2)+'\n')
        (stage/'lods.json').write_bytes(_receipt(report))
        _rename_no_replace(stage,destination)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return destination,report


def main():
    """Standalone additive command; central Model3D CLI remains separately owned."""
    import argparse
    from rig_source_snapshot import import_snapshot
    from rig_errors import RigError
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path);p.add_argument('--destination',required=True,type=Path)
    p.add_argument('--cells',required=True,nargs='+',type=float);p.add_argument('--source-version',required=True)
    p.add_argument('--regenerate-normals',action='store_true');p.add_argument('--max-distance',type=float,default=.1)
    p.add_argument('--min-silhouette-iou',type=float,default=.85);p.add_argument('--format',choices=['glb','gltf','obj'],default='glb')
    p.add_argument('--distance-budget',type=int,default=DEFAULT_DISTANCE_BUDGET,
                   help='Point-triangle distance tests per mesh direction (1–200000000, default %(default)s).')
    p.add_argument('--pixel-budget',type=int,default=DEFAULT_PIXEL_BUDGET,
                   help='Raster tests per mesh per view (1–20000000, default %(default)s).')
    a=p.parse_args()
    try:
        with import_snapshot(a.input) as snapshot:
            model=snapshot.model
            _require_lod_source(model)
            result=generate_lods(model.geometry,cell_sizes=a.cells,source_version=a.source_version,
                distance_budget=a.distance_budget,pixel_budget=a.pixel_budget,
                regenerate_normals=a.regenerate_normals,max_distance=a.max_distance,min_silhouette_iou=a.min_silhouette_iou)
            _,report=_publish_lods(result,a.destination,format=a.format,source_snapshot=snapshot)
        print(json.dumps(report,sort_keys=True));return 0
    except RigError as error:
        print(json.dumps(error.report,sort_keys=True));return 1
    except OSError as error:
        print(json.dumps(dict(code='MODEL3D_LOD_IO',message=str(error))));return 1

if __name__=='__main__':raise SystemExit(main())
