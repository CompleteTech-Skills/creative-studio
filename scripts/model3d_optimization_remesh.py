"""Explicit component-local grid remeshing with protected open boundaries.

This is a bounded smooth, position-only profile, not a general surface repairer.
UVs, authored normals/hard edges, tangents, colors and morphs require a richer
remesher and are rejected. Source evidence is retained as immutable JSON bytes;
caller-provided source_version is a label, not authenticated registry approval.
"""
from __future__ import annotations
from dataclasses import dataclass
import copy
import hashlib
import json
import math
import numpy as np
from rig_contracts import DEFAULT_LIMITS
from rig_errors import require
from rig_geometry import connected_components
from model3d_topology import _degenerate, _exact_closed_volume6, _face_vectors, _normals
from rig_models import Mesh


def _shell_winding_number(point, comp_pos, local_tris):
    """Return integer winding number (+1, 0, -1) of point inside closed shell, or None if on-surface/ambiguous."""
    with np.errstate(over='ignore', invalid='ignore'):
        rel = comp_pos - point
    if not np.isfinite(rel).all():
        return None
    max_abs = float(np.max(np.abs(rel)))
    if max_abs == 0.0:
        return None
    _, exp = math.frexp(max_abs)
    q = np.ldexp(rel, -exp)
    lengths = np.linalg.norm(q, axis=1)
    if bool(np.any(lengths <= 1e-12)):
        return None
    a = q[local_tris[:, 0]]
    b = q[local_tris[:, 1]]
    c = q[local_tris[:, 2]]
    la = lengths[local_tris[:, 0]]
    lb = lengths[local_tris[:, 1]]
    lc = lengths[local_tris[:, 2]]
    num = np.einsum('ij,ij->i', a, np.cross(b, c))
    ab = np.einsum('ij,ij->i', a, b)
    bc = np.einsum('ij,ij->i', b, c)
    ca = np.einsum('ij,ij->i', c, a)
    den = la * lb * lc + ab * lc + bc * la + ca * lb
    scale3 = la * lb * lc
    if bool(np.any((np.abs(num) <= 1e-11 * scale3) & (den <= 1e-11 * scale3))):
        return None
    omega = 2.0 * np.arctan2(num, den)
    w = math.fsum(omega.tolist()) / (4.0 * math.pi)
    if abs(w) < 1e-4:
        return 0
    if abs(w - 1.0) < 1e-4:
        return 1
    if abs(w + 1.0) < 1e-4:
        return -1
    return None


_MAX_SHELL_WORK = 5_000_000
_VOLUME_RELATIVE_TOLERANCE = 1e-12


class _ShellBudgetExceeded(Exception):
    pass


def _shell_pairs(bmins, bmaxs, charge):
    """Sweep the axis with fewest overlapping intervals, including contact."""
    count = len(bmins)
    best = None
    for axis in range(3):
        order = np.argsort(bmins[:, axis], kind='mergesort')
        ends = np.searchsorted(bmins[order, axis], bmaxs[order, axis], side='right')
        pairs = int(ends.sum(dtype=np.int64)) - count*(count+1)//2
        if best is None or pairs < best[0]:
            best = pairs, order, ends
    pairs, order, ends = best
    # Charge the entire sweep before filtering pairs on the other axes.
    charge(pairs)
    for start, i in enumerate(order):
        ids = order[start+1:ends[start]]
        if len(ids):
            overlap = np.all((bmins[ids] <= bmaxs[i]) & (bmaxs[ids] >= bmins[i]), axis=1)
            for j in ids[overlap]:
                yield i, j


def _triangles_separated(first, second):
    """Prove strict separation using exact projections of float64 vertices."""
    # Float denominators are powers of two. A common integer scale makes
    # even a one-ulp gap distinguishable from contact on every test axis.
    ratios = [[x.as_integer_ratio() for x in p] for tri in (first, second) for p in tri]
    scale = max(d for row in ratios for _, d in row)
    points = [tuple(n*(scale//d) for n, d in row) for row in ratios]

    def edges(tri):
        return [tuple(a-b for a, b in zip(tri[i], tri[i-1])) for i in range(3)]

    def cross(a, b):
        return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])

    def separates(axis):
        x, y, z = axis
        dots = [x*a + y*b + z*c for a, b, c in points]
        return max(dots[:3]) < min(dots[3:]) or max(dots[3:]) < min(dots[:3])

    a, b = edges(points[:3]), edges(points[3:])
    na, nb = cross(a[0], a[1]), cross(b[0], b[1])
    # Face normals, edge cross products and in-plane axes for coplanar faces.
    return (separates(na) or separates(nb)
            or any(separates(cross(u, v)) for u in a for v in b)
            or any(separates(cross(na, u)) for u in a+b))


def _shells_separated(first, second, charge):
    def candidates(shell, other):
        positions, triangles, _, _ = shell
        charge(len(triangles))
        faces = positions[triangles]
        low, high = faces.min(axis=1), faces.max(axis=1)
        keep = np.all((low <= other[3]) & (high >= other[2]), axis=1)
        return faces[keep], low[keep], high[keep]

    a, amin, amax = candidates(first, second)
    if not len(a):
        return True
    b, bmin, bmax = candidates(second, first)
    charge(len(a)*len(b))
    # Vectorize over the larger set without allocating a Cartesian product.
    if len(a) > len(b):
        a, amin, amax, b, bmin, bmax = b, bmin, bmax, a, amin, amax
    for face, low, high in zip(a, amin, amax):
        overlap = np.all((bmin <= high) & (bmax >= low), axis=1)
        for j in np.flatnonzero(overlap):
            charge(256)  # Bound the more expensive exact projection tests too.
            if not _triangles_separated(face, b[j]):
                return False
    return True


def closed_mesh_volume(positions, triangles) -> dict:
    """Measure enclosed volume for a closed, manifold, consistently wound mesh.

    Checks edge incidence, orientation, and single-fan manifold vertex links.
    Translates each edge-connected shell to a local vertex origin and applies
    power-of-two scaling with compensated summation. Exact arithmetic recovers
    shell or cavity volumes when the rounding bound threatens relative accuracy.
    Checks shell surfaces for strict separation before using solid-angle winding
    numbers to classify cavities. Intersecting, touching, ambiguously wound or
    over-budget shell pairs return available=False. Open or non-manifold meshes return available=False.
    """
    pos = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64)
    nf = len(tris)
    if nf == 0:
        return dict(available=False, closed=False, volume_m3=None, reason='mesh has no triangles')
    if bool(np.any((tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 2] == tris[:, 0]))):
        return dict(available=False, closed=False, volume_m3=None,
                    reason='degenerate face with repeated vertex index')
    u = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    v = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    faces = np.tile(np.arange(nf, dtype=np.int64), 3)
    e0 = np.minimum(u, v)
    e1 = np.maximum(u, v)
    fwd = u < v
    nv = int(len(pos))
    keys = e0 * nv + e1
    order = np.argsort(keys, kind='mergesort')
    ks = keys[order]
    fw = fwd[order]
    closed_manifold = (
        len(ks) % 2 == 0
        and bool(np.all(ks[0::2] == ks[1::2]))
        and (len(ks) <= 2 or bool(np.all(ks[1:-1:2] != ks[2::2])))
    )
    if not (closed_manifold and bool(np.all(fw[0::2] != fw[1::2]))):
        _, counts = np.unique(ks, return_counts=True)
        reason = ('open mesh (has boundary edges)' if bool(np.any(counts == 1))
                  else 'non-manifold or inconsistently wound mesh')
        return dict(available=False, closed=False, volume_m3=None, reason=reason)
    # Verify manifold vertex links: every used vertex must have degree >= 3 and
    # a single cyclic fan (no pinched/disconnected fans or 2-face pillows).
    twin = np.empty(3 * nf, dtype=np.int64)
    o0 = order[0::2]
    o1 = order[1::2]
    twin[o0] = o1
    twin[o1] = o0
    prev_he = np.empty(3 * nf, dtype=np.int64)
    f_arange = np.arange(nf, dtype=np.int64)
    prev_he[0:nf] = 2 * nf + f_arange
    prev_he[nf:2 * nf] = f_arange
    prev_he[2 * nf:3 * nf] = nf + f_arange
    next_around_v = twin[prev_he]
    deg = np.bincount(u, minlength=nv)
    used_v = np.flatnonzero(deg > 0)
    if bool(np.any(deg[used_v] < 3)):
        return dict(available=False, closed=False, volume_m3=None,
                    reason='non-manifold or duplicate-face mesh')
    rep = np.empty(nv, dtype=np.int64)
    rep[u] = np.arange(3 * nf, dtype=np.int64)
    cur = rep[used_v].copy()
    start = cur.copy()
    steps = np.zeros(len(used_v), dtype=np.int64)
    idx = np.arange(len(used_v), dtype=np.int64)
    while len(idx) > 64:
        cur_a = next_around_v[cur[idx]]
        cur[idx] = cur_a
        steps[idx] += 1
        idx = idx[cur_a != start[idx]]
    if len(idx) > 0:
        nxt_list = next_around_v.tolist()
        for vi in idx.tolist():
            c = int(cur[vi])
            s = int(start[vi])
            d = int(deg[used_v[vi]])
            st = int(steps[vi])
            while st < d:
                c = nxt_list[c]
                st += 1
                if c == s:
                    break
            if c != s or st != d:
                return dict(available=False, closed=False, volume_m3=None,
                            reason='non-manifold mesh (pinched or disconnected vertex fan)')
            steps[vi] = st
    if not bool(np.array_equal(steps, deg[used_v])):
        return dict(available=False, closed=False, volume_m3=None,
                    reason='non-manifold mesh (pinched or disconnected vertex fan)')
    # Partition faces into edge-connected components so far-apart shells each use a local origin.
    f0 = faces[o0].tolist()
    f1 = faces[o1].tolist()
    parent = list(range(nf))
    for a, b in zip(f0, f1):
        ra = a
        while parent[ra] != ra:
            parent[ra] = parent[parent[ra]]
            ra = parent[ra]
        rb = b
        while parent[rb] != rb:
            parent[rb] = parent[parent[rb]]
            rb = parent[rb]
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    groups = {}
    for fi in range(nf):
        r = fi
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        groups.setdefault(r, []).append(fi)
    eps = np.finfo(np.float64).eps
    comp_vols = []
    comp_errors = []
    comp_data = []
    for root in sorted(groups):
        sub_tris = tris[groups[root]]
        v_ids, inv = np.unique(sub_tris, return_inverse=True)
        local_tris = inv.reshape(-1, 3)
        comp_pos = pos[v_ids]
        with np.errstate(over='ignore', invalid='ignore'):
            local = comp_pos - comp_pos[0]
        if not np.isfinite(local).all():
            return dict(available=False, closed=True, volume_m3=None,
                        reason='component coordinates exceed float64 range')
        max_abs = float(np.max(np.abs(local)))
        if max_abs == 0.0:
            vol_c = 0.0
            error_c = 0.0
        else:
            _, exp = math.frexp(max_abs)
            with np.errstate(under='ignore'):
                p = np.ldexp(local, -exp)
                a, b, c = p[local_tris[:, 0]], p[local_tris[:, 1]], p[local_tris[:, 2]]
                forward = a * (b[:, [1, 2, 0]] * c[:, [2, 0, 1]])
                reverse = a * (b[:, [2, 0, 1]] * c[:, [1, 2, 0]])
                diff = (forward - reverse).sum(axis=1)
            vol6 = math.fsum(diff.tolist())
            term_mag = float(np.sum(np.abs(forward)) + np.sum(np.abs(reverse)))
            # Bound translation, scaling, products and sums against the terms
            # before cancellation. Include an absolute floor for subnormals.
            error6 = 64 * (float(eps) * term_mag + forward.size * math.ulp(0.0))
            try:
                # A reliable sign alone is insufficient for a volume change.
                if error6 > _VOLUME_RELATIVE_TOLERANCE * (abs(vol6) - error6):
                    vol_c = float(_exact_closed_volume6(comp_pos, local_tris) / 6)
                    error_c = math.ulp(vol_c)
                else:
                    vol_c = math.ldexp(vol6 / 6.0, 3 * exp)
                    error_c = math.ldexp(error6 / 6.0, 3 * exp) + math.ulp(vol_c)
            except OverflowError:
                return dict(available=False, closed=True, volume_m3=None,
                            reason='enclosed volume exceeds float64 range')
            if not math.isfinite(vol_c):
                return dict(available=False, closed=True, volume_m3=None,
                            reason='enclosed volume exceeds float64 range')
        comp_vols.append(vol_c)
        comp_errors.append(error_c)
        if len(groups) > 1:
            bmin = comp_pos.min(axis=0)
            bmax = comp_pos.max(axis=0)
            comp_data.append((comp_pos, local_tris, bmin, bmax))
    k = len(comp_vols)
    if k == 1:
        volume = abs(comp_vols[0])
        if not math.isfinite(volume):
            return dict(available=False, closed=True, volume_m3=None,
                        reason='enclosed volume exceeds float64 range')
        return dict(available=True, closed=True, volume_m3=float(volume))
    if any(vc == 0.0 for vc in comp_vols):
        return dict(available=False, closed=True, volume_m3=None,
                    reason='degenerate zero-volume shell in multi-shell mesh')
    bmins = np.asarray([d[2] for d in comp_data])
    bmaxs = np.asarray([d[3] for d in comp_data])
    parents = [set() for _ in range(k)]
    remaining = _MAX_SHELL_WORK

    def charge(work):
        nonlocal remaining
        remaining -= work
        if remaining < 0:
            raise _ShellBudgetExceeded

    def inside(src, dst):
        # Once the connected surfaces are proven disjoint, winding is
        # constant on src. Only a strictly enclosing box can contain it.
        if np.any(bmins[src] <= bmins[dst]) or np.any(bmaxs[src] >= bmaxs[dst]):
            return False
        positions, faces, _, _ = comp_data[dst]
        charge(len(faces))
        winding = _shell_winding_number(comp_data[src][0][0], positions, faces)
        if winding is None or (winding and (winding > 0) != (comp_vols[dst] > 0)):
            return None
        return winding != 0

    try:
        for i, j in _shell_pairs(bmins, bmaxs, charge):
            if not _shells_separated(comp_data[i], comp_data[j], charge):
                return dict(available=False, closed=True, volume_m3=None,
                            reason='intersecting or touching closed shells')
            for child, parent in ((i, j), (j, i)):
                nested = inside(child, parent)
                if nested is None or (nested and abs(comp_vols[parent]) <= abs(comp_vols[child])):
                    return dict(available=False, closed=True, volume_m3=None,
                                reason='ambiguous nested closed shells')
                if nested:
                    parents[child].add(parent)
    except _ShellBudgetExceeded:
        return dict(available=False, closed=True, volume_m3=None,
                    reason='closed shell comparison work budget exceeded')

    depths = [len(p) for p in parents]
    child_vol_sum = [0.0] * k
    for i in range(k):
        d = depths[i]
        if d == 0:
            continue
        imm = [p for p in parents[i] if depths[p] == d - 1 and parents[p] == (parents[i] - {p})]
        if len(imm) != 1:
            return dict(available=False, closed=True, volume_m3=None,
                        reason='intersecting or ambiguous nested closed shells')
        par = imm[0]
        if (comp_vols[i] > 0.0) == (comp_vols[par] > 0.0):
            return dict(available=False, closed=True, volume_m3=None,
                        reason='ambiguous nested shell winding (inner shell matches enclosing shell orientation)')
        child_vol_sum[par] += abs(comp_vols[i])
    for i in range(k):
        if child_vol_sum[i] > abs(comp_vols[i]) * (1.0 + 1e-9):
            return dict(available=False, closed=True, volume_m3=None,
                        reason='intersecting or ambiguous nested closed shells')
    signed_terms = [
        abs(comp_vols[i]) if (depths[i] % 2 == 0) else -abs(comp_vols[i])
        for i in range(k)
    ]
    try:
        volume = math.fsum(signed_terms)
        if any(depths):
            error = math.fsum(comp_errors) + math.ulp(volume)
            if error > _VOLUME_RELATIVE_TOLERANCE * (abs(volume) - error):
                # Subtract cavities before rounding the individual shells.
                volume6 = sum((-1 if depth % 2 else 1) * abs(_exact_closed_volume6(p, t))
                              for depth, (p, t, _, _) in zip(depths, comp_data))
                volume = float(volume6 / 6)
    except OverflowError:
        return dict(available=False, closed=True, volume_m3=None,
                    reason='enclosed volume exceeds float64 range')
    if not math.isfinite(volume):
        return dict(available=False, closed=True, volume_m3=None,
                    reason='enclosed volume exceeds float64 range')
    if volume < 0.0:
        return dict(available=False, closed=True, volume_m3=None,
                    reason='ambiguous nested shell volumes')
    return dict(available=True, closed=True, volume_m3=float(volume))


def compare_mesh_volumes(source_vol: dict, target_vol: dict) -> dict:
    """Summarize before/after enclosed volume comparison between two meshes."""
    if source_vol['available'] and target_vol['available']:
        src = source_vol['volume_m3']
        tgt = target_vol['volume_m3']
        delta = tgt - src
        if not math.isfinite(delta):
            return dict(available=False, closed=True, unit='cubic_meter',
                        source_m3=src, target_m3=tgt, delta_m3=None,
                        relative_change=None, ratio=None,
                        reason='volume difference exceeds float64 range')
        ratio = (tgt / src) if src > 0.0 else None
        rel = (delta / src) if src > 0.0 else None
        return dict(available=True, closed=True, unit='cubic_meter',
                    source_m3=src, target_m3=tgt, delta_m3=float(delta),
                    relative_change=float(rel) if rel is not None else None,
                    ratio=float(ratio) if ratio is not None else None)
    reasons = []
    if not source_vol['available']:
        reasons.append(source_vol['reason'])
    if not target_vol['available']:
        reasons.append(target_vol['reason'])
    reason = reasons[0] if len(set(reasons)) == 1 else (
        f"source: {source_vol.get('reason', 'closed')}; target: {target_vol.get('reason', 'closed')}"
    )
    return dict(available=False, closed=source_vol['closed'] and target_vol['closed'], unit='cubic_meter',
                source_m3=source_vol['volume_m3'], target_m3=target_vol['volume_m3'],
                delta_m3=None, relative_change=None, ratio=None, reason=reason)

@dataclass(frozen=True)
class RemeshResult:
    mesh: Mesh
    report: dict
    source_bytes: bytes


def _edges(faces):
    edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    unique,inverse,counts=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    signs=np.where(edges[:,0]<edges[:,1],1,-1)
    sums=np.bincount(inverse,weights=signs,minlength=len(unique))
    require(np.all(counts<=2) and np.all(sums[counts==2]==0), 'MODEL3D_REMESH_TOPOLOGY',
            'Remeshing requires manifold consistently wound input/output.')
    return unique[counts==1]



def _bad_link_vertices(faces):
    links={}
    for a,b,c in faces:
        a,b,c=int(a),int(b),int(c)
        for vertex,left,right in ((a,b,c),(b,c,a),(c,a,b)):
            graph=links.setdefault(vertex,{})
            graph.setdefault(left,set()).add(right)
            graph.setdefault(right,set()).add(left)
    bad=[]
    for vertex,graph in links.items():
        degrees=[len(neighbors) for neighbors in graph.values()]
        if max(degrees)>2 or sum(d==1 for d in degrees) not in (0,2):
            bad.append((vertex,'Vertex links must be simple manifold cycles or boundary paths.'))
            continue
        pending=[next(iter(graph))];seen=set()
        while pending:
            current=pending.pop()
            if current not in seen:seen.add(current);pending.extend(graph[current]-seen)
        if len(seen)!=len(graph):
            bad.append((vertex,'Pinched/disconnected vertex fans are unsupported.'))
    return bad


def _vertex_links(faces):
    bad=_bad_link_vertices(faces)
    if bad:
        require(False,'MODEL3D_REMESH_TOPOLOGY',bad[0][1])


def _cluster_position(v, indices):
    if len(indices)==1:
        return v[indices[0]].copy()
    anchor=v[indices[0]]
    with np.errstate(over='ignore',invalid='ignore'):
        offsets=v[indices]-anchor
    require(np.isfinite(offsets).all(),'MODEL3D_REMESH_PARAMETER','Cluster extent exceeds finite precision.')
    # Divide before summing so a large finite cluster cannot overflow.
    center=anchor+np.sum(offsets/len(indices),axis=0)
    require(np.isfinite(center).all(),'MODEL3D_REMESH_PARAMETER','Cluster positions overflowed.')
    return center


def _vertex_neighbors(vertex_count, faces):
    neighbors=[set() for _ in range(vertex_count)]
    for a,b,c in faces:
        a,b,c=int(a),int(b),int(c)
        neighbors[a].add(b);neighbors[a].add(c)
        neighbors[b].add(a);neighbors[b].add(c)
        neighbors[c].add(a);neighbors[c].add(b)
    return neighbors


def _split_cluster(indices, v, neighbors):
    if len(indices)<=2:
        return [[i] for i in indices]
    # Separate disconnected surface patches inside the same cell first.
    member_set=set(indices)
    seen=set()
    groups=[]
    for start in indices:
        if start in seen:
            continue
        stack=[start];seen.add(start);group=[]
        while stack:
            current=stack.pop();group.append(current)
            for nb in neighbors[current]:
                if nb in member_set and nb not in seen:
                    seen.add(nb);stack.append(nb)
        group.sort()
        groups.append(group)
    if len(groups)>1:
        return groups
    # Bisect a connected cluster along its longest local bounding-box axis.
    points=v[indices]
    anchor=points[0]
    with np.errstate(over='ignore',invalid='ignore'):
        local=points-anchor
        lo=local.min(axis=0)
        hi=local.max(axis=0)
        span=hi-lo
    if not np.isfinite(span).all():
        local=local*0.5
        lo=local.min(axis=0)
        hi=local.max(axis=0)
        span=hi-lo
    if not np.any(span>0):
        half=len(indices)//2
        return [indices[:half],indices[half:]]
    axis=int(np.argmax(span))
    half=span[axis]*0.5
    mask=(local[:,axis]-lo[axis])>=half if half>0 else local[:,axis]>lo[axis]
    left=[idx for idx,flag in zip(indices,mask) if not flag]
    right=[idx for idx,flag in zip(indices,mask) if flag]
    if not left or not right:
        half_n=len(indices)//2
        return [indices[:half_n],indices[half_n:]]
    return [left,right]


def _flag_incident_clusters(triangles, edge_set, members, bad):
    mask=np.zeros(len(members),dtype=bool)
    for a,b in edge_set:
        mask[a]=True;mask[b]=True
    for idx in np.flatnonzero(mask[triangles].sum(axis=1)>=2):
        a,b,c=int(triangles[idx,0]),int(triangles[idx,1]),int(triangles[idx,2])
        if ((min(a,b),max(a,b)) in edge_set
                or (min(b,c),max(b,c)) in edge_set
                or (min(c,a),max(c,a)) in edge_set):
            for cluster in (a,b,c):
                if len(members[cluster])>1:
                    bad.add(cluster)


def vertex_cluster_remesh(mesh: Mesh, *, cell_size, source_version, limits=None, protected_vertices=()) -> RemeshResult:
    """Cluster vertices into explicit Cartesian cells within each source component.

    All open-boundary and explicitly protected vertices remain fixed and distinct.
    Local clustering defects (duplicate, degenerate or flipped faces, non-manifold
    edges or links, boundary changes or leftover isolated vertices) are repaired
    by splitting only the offending multi-vertex clusters. Global topology loss
    (component collapse or Euler characteristic change) is still rejected. Reports
    vertex correspondence displacement, not Hausdorff or silhouette certification.
    """
    budget=dict(DEFAULT_LIMITS)
    require(limits is None or isinstance(limits,dict),'MODEL3D_REMESH_LIMIT','Limits must be a mapping.')
    for key,value in (limits or {}).items():
        require(key in budget and type(value) in (int,float) and 0<value<=2**53-1
                and (isinstance(value,int) or math.isfinite(value)) and value==int(value),
                'MODEL3D_REMESH_LIMIT','Limits must be positive bounded whole JSON numbers.')
        budget[key]=int(value)
    require(type(cell_size) in (int,float) and 1e-100<=cell_size<=1e100 and math.isfinite(cell_size),
            'MODEL3D_REMESH_PARAMETER','cell_size must be finite within [1e-100,1e100].')
    require(isinstance(source_version,str) and 0<len(source_version)<=128 and source_version.strip()==source_version
            and all(ord(c)>=32 and not 0xD800<=ord(c)<=0xDFFF for c in source_version),'MODEL3D_REMESH_SOURCE','An explicit bounded source version label is required.')
    require(isinstance(mesh,Mesh),'MODEL3D_REMESH_INPUT','Expected native Mesh.')
    require(all(isinstance(value,str) for value in [mesh.id,mesh.name,mesh.region])
            and all(len(value)<=4096 and not any(0xD800<=ord(c)<=0xDFFF for c in value) for value in [mesh.id,mesh.name,mesh.region])
            and type(mesh.material) is int and 0<=mesh.material<4096 and type(mesh.source_node) is int and -1<=mesh.source_node<=2**53-1,
            'MODEL3D_REMESH_INPUT','Mesh identity and material/source indices must use native scalar types.')
    v,f=np.asarray(mesh.positions),np.asarray(mesh.triangles)
    require(v.ndim==2 and v.shape[1]==3 and len(v)>0 and v.dtype.kind in 'fiu' and np.isfinite(v).all(),
            'MODEL3D_REMESH_INPUT','Positions must be finite nonempty Nx3 numbers.')
    require(v.dtype.kind=='f' or (v.min()>=-2**53 and v.max()<=2**53),
            'MODEL3D_REMESH_INPUT','Integer positions must be exactly representable as float64.')
    require(f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.dtype.kind in 'iu'
            and f.min()>=0 and f.max()<len(v),'MODEL3D_REMESH_INPUT','Expected valid indexed triangles.')
    require(len(v)<=budget['vertices'] and len(f)<=budget['triangles'], 'MODEL3D_REMESH_LIMIT','Geometry exceeds vertex/triangle limits.')
    require((len(v)*2048+len(f)*4096)<=budget['memory_bytes'], 'RIG_LIMIT_MEMORY','Remeshing working estimate exceeds memory budget before allocation.')
    require(not mesh.attributes and not mesh.morphs and not mesh.morph_defaults,
            'MODEL3D_REMESH_ATTRIBUTE','Position-only smooth remeshing cannot preserve authored attributes or morphs.')
    # Normalize numerical geometry for stable degeneracy/face-direction checks.
    with np.errstate(over='ignore',under='ignore'):
        positions64=np.array(v,dtype=np.float64,copy=True)
    require(v.dtype.kind!='f' or v.dtype.itemsize<=8 or np.array_equal(v,positions64),
            'MODEL3D_REMESH_INPUT','Positions must be exactly representable as float64.')
    v=positions64
    f=np.array(f,dtype=np.int64,copy=True)
    source_mesh=Mesh(mesh.id,v,f)
    require(not _degenerate(source_mesh).any(), 'MODEL3D_REMESH_TOPOLOGY',
            'Degenerate input triangles must be repaired explicitly first.')
    face_cross,_=_face_vectors(source_mesh)
    face_scale=np.max(np.abs(face_cross),axis=1)
    require(np.all(face_scale>0),'MODEL3D_REMESH_TOPOLOGY','Input face directions exceed numerical precision.')
    face_cross/=face_scale[:,None]
    require(len(np.unique(np.sort(f,axis=1),axis=0))==len(f),'MODEL3D_REMESH_TOPOLOGY','Duplicate input triangles must be repaired explicitly first.')
    original_boundary=_edges(f)
    _vertex_links(f)
    components=connected_components(Mesh(mesh.id,v,f))
    component_id=np.empty(len(v),dtype=np.int64)
    for i,indices in enumerate(components):component_id[indices]=i
    # Isolated source vertices are intentionally preserved, never discarded.
    require(isinstance(protected_vertices,(list,tuple)) and len(protected_vertices)<=len(v)
            and all(type(i) is int and 0<=i<len(v) for i in protected_vertices),
            'MODEL3D_REMESH_POLICY','Protected vertices must be bounded native vertex indices.')
    protected=set(int(i) for i in original_boundary.ravel())
    protected.update(protected_vertices)
    isolated=set(range(len(v)))-set(int(i) for i in f.ravel());protected.update(isolated)
    coordinates=np.empty_like(v)
    for indices in components:
        origin=v[indices].min(axis=0)
        with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
            local=v[indices]-origin
            coordinates[indices]=local/float(cell_size)
    require(np.isfinite(coordinates).all() and np.max(coordinates)<=2**52,
            'MODEL3D_REMESH_PARAMETER','Grid coordinates exceed stable integer precision; choose a larger cell.')
    grid=np.floor(coordinates).astype(np.int64)
    buckets={};mapping=np.empty(len(v),dtype=np.int64);members=[]
    for i,cell in enumerate(grid):
        key=('protected',i) if i in protected else (int(component_id[i]),*map(int,cell))
        if key not in buckets:buckets[key]=len(members);members.append([])
        j=buckets[key];mapping[i]=j;members[j].append(i)
    # Singletons (including protected boundaries) are copied bit-for-bit. Other
    # centroids use local offsets, retaining precision far from the world origin.
    comp_has_faces=np.bincount(component_id[f[:,0]],minlength=len(components))>0
    pos_list=[_cluster_position(v,indices) for indices in members]
    neighbors=None
    orig_edges=None
    first_pass=True
    while True:
        positions=np.asarray(pos_list,dtype=np.float64)
        remapped=mapping[f]
        surviving=(remapped[:,0]!=remapped[:,1])&(remapped[:,1]!=remapped[:,2])&(remapped[:,2]!=remapped[:,0])
        triangles=remapped[surviving]
        require(len(triangles)>0,'MODEL3D_REMESH_TOPOLOGY','Grid would remove all triangles.')
        if first_pass:
            surv_comp=np.bincount(component_id[f[surviving,0]],minlength=len(components))>0
            require(np.array_equal(comp_has_faces,surv_comp),
                    'MODEL3D_REMESH_TOPOLOGY','Grid would remove all triangles in a component.')
            first_pass=False
        bad=set()
        _,inv_t,cnt_t=np.unique(np.sort(triangles,axis=1),axis=0,return_inverse=True,return_counts=True)
        dup_mask=cnt_t[inv_t]>1
        if dup_mask.any():
            for cluster in np.unique(triangles[dup_mask]):
                if len(members[int(cluster)])>1:
                    bad.add(int(cluster))
        candidate=Mesh(mesh.id,positions,triangles)
        new_cross,_=_face_vectors(candidate)
        new_scale=np.max(np.abs(new_cross),axis=1)
        bad_deg=_degenerate(candidate)|(new_scale<=0)
        if bad_deg.any():
            for cluster in np.unique(triangles[bad_deg]):
                if len(members[int(cluster)])>1:
                    bad.add(int(cluster))
        valid_scale=~bad_deg
        flipped=np.zeros(0,dtype=bool)
        if valid_scale.any():
            unit_cross=new_cross[valid_scale]/new_scale[valid_scale,None]
            flipped=np.sum(unit_cross*face_cross[surviving][valid_scale],axis=1)<=0
            if flipped.any():
                for cluster in np.unique(triangles[valid_scale][flipped]):
                    if len(members[int(cluster)])>1:
                        bad.add(int(cluster))
        edges=np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]]])
        unique_e,inv_e,cnt_e=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
        signs=np.where(edges[:,0]<edges[:,1],1,-1)
        sums=np.bincount(inv_e,weights=signs,minlength=len(unique_e))
        bad_e_mask=(cnt_e>2)|((cnt_e==2)&(sums!=0))
        if bad_e_mask.any():
            need_incident=set()
            for a,b in unique_e[bad_e_mask]:
                a,b=int(a),int(b)
                flagged=False
                if len(members[a])>1:bad.add(a);flagged=True
                if len(members[b])>1:bad.add(b);flagged=True
                if not flagged:need_incident.add((a,b))
            if need_incident:
                _flag_incident_clusters(triangles,need_incident,members,bad)
        expected={tuple(sorted(map(int,e))) for e in mapping[original_boundary]}
        actual_bdy={tuple(map(int,e)) for e in unique_e[cnt_e==1]}
        if actual_bdy!=expected:
            need_incident=set(expected-actual_bdy)
            for a,b in actual_bdy-expected:
                flagged=False
                if len(members[a])>1:bad.add(a);flagged=True
                if len(members[b])>1:bad.add(b);flagged=True
                if not flagged:need_incident.add((a,b))
            if need_incident:
                _flag_incident_clusters(triangles,need_incident,members,bad)
        used=np.zeros(len(members),dtype=bool)
        used[triangles.ravel()]=True
        expected_isolated={int(mapping[i]) for i in isolated}
        leftover=[j for j in range(len(members)) if not used[j] and j not in expected_isolated]
        if leftover:
            if neighbors is None:neighbors=_vertex_neighbors(len(v),f)
            for j in leftover:
                if len(members[j])>1:
                    bad.add(j)
                else:
                    for nb in neighbors[members[j][0]]:
                        cluster=int(mapping[nb])
                        if len(members[cluster])>1:bad.add(cluster)
        bad_links=[]
        if not bad:
            bad_links=_bad_link_vertices(triangles)
            if bad_links:
                for vertex,_ in bad_links:
                    if len(members[vertex])>1:
                        bad.add(vertex)
                    else:
                        if neighbors is None:neighbors=_vertex_neighbors(len(v),f)
                        for nb in neighbors[members[vertex][0]]:
                            cluster=int(mapping[nb])
                            if len(members[cluster])>1:bad.add(cluster)
        out_components=None
        if not bad:
            out_components=connected_components(candidate)
            if len(out_components)!=len(components):
                out_cid=np.empty(len(positions),dtype=np.int64)
                for idx_c,grp in enumerate(out_components):out_cid[grp]=idx_c
                if orig_edges is None:
                    orig_edges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
                edge_clusters=mapping[orig_edges]
                cross=out_cid[edge_clusters[:,0]]!=out_cid[edge_clusters[:,1]]
                for cluster in np.unique(edge_clusters[cross]):
                    if len(members[int(cluster)])>1:bad.add(int(cluster))
        if not bad:
            break
        if neighbors is None:neighbors=_vertex_neighbors(len(v),f)
        new_members=[];new_pos=[]
        for j,indices in enumerate(members):
            if j in bad:
                for sub in _split_cluster(indices,v,neighbors):
                    new_members.append(sub)
                    new_pos.append(_cluster_position(v,sub))
            else:
                new_members.append(indices)
                new_pos.append(pos_list[j])
        members=new_members;pos_list=new_pos
        for j,indices in enumerate(members):
            mapping[indices]=j
    require(not dup_mask.any(),'MODEL3D_REMESH_TOPOLOGY','Grid would create overlapping duplicate triangles.')
    require(not bad_deg.any(),'MODEL3D_REMESH_TOPOLOGY','Grid would create degenerate or numerically undefined triangles.')
    require(not flipped.any(),'MODEL3D_REMESH_TOPOLOGY','Grid would flip surviving triangles.')
    require(not bad_e_mask.any(),'MODEL3D_REMESH_TOPOLOGY','Remeshing requires manifold consistently wound input/output.')
    if bad_links:
        require(False,'MODEL3D_REMESH_TOPOLOGY',bad_links[0][1])
    require(actual_bdy==expected,'MODEL3D_REMESH_TOPOLOGY','Grid would change intentional open boundaries.')
    output=copy.deepcopy(mesh);output.positions=positions;output.triangles=triangles
    require(len(out_components)==len(components),'MODEL3D_REMESH_TOPOLOGY','Grid would change disconnected component count.')
    # For a triangulated manifold, 2*Euler = 2V - F - boundary edge count.
    # Boundary edges are unchanged and clusters never span source components.
    output_ids=np.empty(len(positions),dtype=np.int64)
    output_ids[mapping]=component_id
    def euler_terms(ids,faces):
        return 2*np.bincount(ids)-np.bincount(ids[faces[:,0]],minlength=len(components))
    require(np.array_equal(euler_terms(component_id,f),euler_terms(output_ids,triangles)),
            'MODEL3D_REMESH_TOPOLOGY','Grid would change a component Euler characteristic.')
    require(not leftover, 'MODEL3D_REMESH_TOPOLOGY', 'Grid would isolate a surface vertex.')
    # Recompute smooth normals on the surface. Retained isolated vertices have
    # no incident faces, so use a deterministic +Y unit normal for those only.
    if isolated:
        surface_indices = np.cumsum(used, dtype=np.int64) - 1
        surface = Mesh(mesh.id, positions[used], surface_indices[triangles])
        normals = np.empty_like(positions)
        normals[used] = _normals(surface)
        normals[~used] = (0., 1., 0.)
    else:
        normals = _normals(output)
    output.attributes = {'NORMAL': normals}
    source=dict(id=mesh.id,name=mesh.name,region=mesh.region,source_node=mesh.source_node,material=mesh.material,
                positions=v.tolist(),triangles=f.tolist(),source_version=source_version)
    payload=json.dumps(source,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    require(len(payload)<=min(budget['source_bytes'],budget['dependency_bytes']),
            'MODEL3D_REMESH_LIMIT','Immutable source evidence exceeds encoded byte limits.')
    with np.errstate(over='ignore',invalid='ignore'):
        delta=v-positions[mapping]
    distance=np.hypot.reduce(delta,axis=1)
    require(np.isfinite(distance).all(),'MODEL3D_REMESH_PARAMETER','Displacement measurement exceeds finite range.')
    volume=compare_mesh_volumes(closed_mesh_volume(v,f),closed_mesh_volume(positions,triangles))
    report=dict(schema_version=1,kind='hatch-model3d-grid-remesh',algorithm='component-local-vertex-clustering',
        source_version=source_version,source_sha256=hashlib.sha256(payload).hexdigest(),cell_size=float(cell_size),
        source_vertices=len(v),vertices=len(positions),source_triangles=len(f),triangles=len(triangles),
        source_bounds=[v.min(axis=0).tolist(),v.max(axis=0).tolist()],
        bounds=[positions.min(axis=0).tolist(),positions.max(axis=0).tolist()],
        components=len(components),protected_boundary_vertices=len(set(map(int,original_boundary.ravel()))),explicit_protected_vertices=len(set(protected_vertices)),
        max_vertex_displacement=float(distance.max()),rms_vertex_displacement=float(np.hypot.reduce(distance/math.sqrt(len(distance)))),
        volume=volume,
        boundary_policy='fixed vertices and identical boundary edges',
        limitations=['Position-only smooth profile; no UVs, authored normals, hard edges or morphs.',
                     'Correspondence displacement is not a surface Hausdorff bound or visual approval.',
                     'No robust self-intersection solver; independent geometric review remains required.',
                     'Source version is caller-declared; source bytes/hash retained, registry publication remains external.'])
    return RemeshResult(output,report,payload)
