"""Bounded self-intersection diagnostics for native indexed triangle meshes.

Use :func:`analyze_self_intersections` with a ``rig_models.Mesh``. The check
reads native positions and triangle indices and never changes the mesh. It
uses conservative triangle AABBs to prune face pairs before narrow-phase
tests. A ``clean`` status means all candidates were checked; ``incomplete``
means an unresolved coplanar/degenerate case or exhausted budget prevents a
clean certification.
"""
from __future__ import annotations

import itertools
import math
import numpy as np
from rig_models import Mesh


def _validate(mesh, max_candidate_pairs, tolerance):
    if not isinstance(mesh, Mesh):
        raise ValueError('Expected a native Mesh.')
    p, t = mesh.positions, mesh.triangles
    if (not isinstance(p, np.ndarray) or not isinstance(t, np.ndarray)
            or p.ndim != 2 or p.shape[1:] != (3,) or p.dtype.kind not in 'fiu'
            or t.ndim != 2 or t.shape[1:] != (3,) or t.dtype.kind not in 'iu'):
        raise ValueError('Expected numeric positions and integer triangle indices.')
    if not np.isfinite(p).all() or np.any(t < 0) or np.any(t >= len(p)):
        raise ValueError('Positions must be finite and triangle indices valid.')
    if type(max_candidate_pairs) is not int or max_candidate_pairs < 0:
        raise ValueError('max_candidate_pairs must be a nonnegative integer.')
    if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
            or not math.isfinite(tolerance) or not 0 <= tolerance <= 1e-3):
        raise ValueError('tolerance must be finite and in [0, 0.001].')


def _barycentric(point, triangle, epsilon):
    a, b, c = triangle
    v0, v1, v2 = b-a, c-a, point-a
    d00, d01, d11 = np.dot(v0,v0), np.dot(v0,v1), np.dot(v1,v1)
    d20, d21 = np.dot(v2,v0), np.dot(v2,v1)
    denominator = d00*d11-d01*d01
    if denominator <= epsilon*epsilon:
        return None
    v, w = (d11*d20-d01*d21)/denominator, (d00*d21-d01*d20)/denominator
    return np.array([1-v-w, v, w])


def _segment_hits_triangle(start, end, triangle, normal, epsilon):
    direction = end-start
    denominator = np.dot(normal, direction)
    if abs(denominator) <= epsilon:
        return []
    amount = np.dot(normal, triangle[0]-start)/denominator
    if amount < -epsilon or amount > 1+epsilon:
        return []
    point = start + np.clip(amount, 0, 1)*direction
    bary = _barycentric(point, triangle, epsilon)
    return [point] if bary is not None and np.min(bary) >= -epsilon else []


def _unique(points, epsilon):
    result = []
    for point in points:
        if not any(np.linalg.norm(point-other) <= 4*epsilon for other in result):
            result.append(point)
    return result


def _coplanar_beyond_shared(a_ids, b_ids, a, b, epsilon):
    common_points = []
    for point in a:
        if any(np.linalg.norm(point-other) <= epsilon*4 for other in b):
            common_points.append(point)
    common = len(common_points)
    for point in a:
        bary = _barycentric(point, b, epsilon)
        if bary is not None and np.min(bary) > epsilon:
            return True
    for point in b:
        bary = _barycentric(point, a, epsilon)
        if bary is not None and np.min(bary) > epsilon:
            return True
    axis = int(np.argmax(np.abs(np.cross(a[1]-a[0], a[2]-a[0]))))
    keep = [i for i in range(3) if i != axis]
    aa, bb = a[:, keep], b[:, keep]
    common_2d = [point[keep] for point in common_points]
    def orient(x, y, z):
        return (y[0]-x[0])*(z[1]-x[1])-(y[1]-x[1])*(z[0]-x[0])
    for i in range(3):
        for j in range(3):
            shared_edge = (any(np.linalg.norm(aa[i]-x)<=epsilon*4 for x in common_2d)
                           and any(np.linalg.norm(aa[(i+1)%3]-x)<=epsilon*4 for x in common_2d)
                           and any(np.linalg.norm(bb[j]-x)<=epsilon*4 for x in common_2d)
                           and any(np.linalg.norm(bb[(j+1)%3]-x)<=epsilon*4 for x in common_2d))
            if shared_edge:
                continue
            p, q, r, s = aa[i], aa[(i+1)%3], bb[j], bb[(j+1)%3]
            o1, o2, o3, o4 = orient(p,q,r), orient(p,q,s), orient(r,s,p), orient(r,s,q)
            if o1*o2 < -epsilon*epsilon and o3*o4 < -epsilon*epsilon:
                return True
    # A boundary-only overlap with no common indexed positions is unresolved;
    # otherwise distinguish disjoint coplanar AABBs from an actual contact.
    touching = any((_barycentric(point,b,epsilon) is not None and
                    np.min(_barycentric(point,b,epsilon))>=-epsilon) for point in a)
    touching |= any((_barycentric(point,a,epsilon) is not None and
                     np.min(_barycentric(point,a,epsilon))>=-epsilon) for point in b)
    if touching and not common:
        return True
    return 'contact' if touching else 'none'


def _triangle_pair(a_ids, b_ids, points, epsilon):
    a, b = points[a_ids], points[b_ids]
    na, nb = np.cross(a[1]-a[0],a[2]-a[0]), np.cross(b[1]-b[0],b[2]-b[0])
    na, nb = na/np.linalg.norm(na), nb/np.linalg.norm(nb)
    da, db = (b-a[0])@na, (a-b[0])@nb
    if min(da)>epsilon or max(da)<-epsilon or min(db)>epsilon or max(db)<-epsilon:
        return 'none', []
    if np.linalg.norm(np.cross(na,nb)) <= epsilon*8:
        if np.max(np.abs(da)) > epsilon*8:
            if np.min(np.abs(da)) <= epsilon*64:
                return 'ambiguous', []
            return 'none', []
        result = _coplanar_beyond_shared(a_ids,b_ids,a,b,epsilon)
        return ('coplanar' if result is True else result), []
    contacts = []
    for tri, other, normal in ((a,b,nb),(b,a,na)):
        for i in range(3):
            contacts.extend(_segment_hits_triangle(tri[i],tri[(i+1)%3],other,normal,epsilon))
        for point in tri:
            bary = _barycentric(point,other,epsilon)
            if bary is not None and np.min(bary)>=-epsilon and abs(np.dot(normal,point-other[0]))<=epsilon*8:
                contacts.append(point)
    contacts = _unique(contacts, epsilon)
    if not contacts:
        return 'none', []
    common_points = [point for point in points[a_ids]
                     if any(np.linalg.norm(point-other)<=epsilon*4 for other in points[b_ids])]
    common_points = np.asarray(common_points).reshape(-1,3)
    beyond = any(not len(common_points) or np.min(np.linalg.norm(common_points-p,axis=1))>epsilon*8
                 for p in contacts)
    if len(contacts)>1 and max(np.linalg.norm(x-y) for x,y in itertools.combinations(contacts,2))>epsilon*8:
        if len(common_points)==2:
            x,y = common_points
            beyond |= any(np.linalg.norm(np.cross(y-x,p-x))>epsilon*8 for p in contacts)
        else:
            beyond = True
    return ('crossing' if beyond else 'contact'), contacts


def _candidate_pairs(face_points, epsilon, prune):
    n = len(face_points)
    if not prune:
        return list(itertools.combinations(range(n),2)), n*(n-1)//2
    low, high = face_points.min(axis=1)-epsilon, face_points.max(axis=1)+epsilon
    order = sorted(range(n), key=lambda i:(low[i,0],i))
    active, pairs = [], []
    for face in order:
        active = [other for other in active if high[other,0]>=low[face,0]]
        for other in active:
            if np.all(high[other,1:]>=low[face,1:]) and np.all(high[face,1:]>=low[other,1:]):
                pairs.append((min(face,other),max(face,other)))
        active.append(face)
    pairs.sort()
    return pairs, n*(n-1)//2-len(pairs)


def analyze_self_intersections(mesh: Mesh, *, max_candidate_pairs: int = 100_000,
                               tolerance: float | None = None, use_aabb_pruning: bool = True) -> dict:
    """Return deterministic crossing pairs and local evidence for a native mesh.

    ``max_candidate_pairs`` bounds narrow-phase work after AABB pruning;
    ``tolerance`` is relative to the mesh's largest coordinate span. Set
    ``use_aabb_pruning=False`` for small brute-force comparisons. Report status
    is ``clean``, ``intersections`` or ``incomplete``. Only ``clean`` certifies
    that all tested pairs were resolved without a crossing.
    """
    if tolerance is None:
        tolerance = 1e-12
    if not isinstance(use_aabb_pruning,bool):
        raise ValueError('use_aabb_pruning must be a boolean.')
    _validate(mesh,max_candidate_pairs,tolerance)
    tri = mesh.triangles
    nfaces = len(tri)
    if not nfaces:
        return dict(status='clean',intersections=[],unresolved=[],statistics=dict(
            candidate_pairs=0,tested_pairs=0,pruned_pairs=0,budget_exhausted=False))
    origin = mesh.positions[0].astype(np.longdouble)
    local = mesh.positions.astype(np.longdouble)-origin
    span = np.max(np.abs(local))
    if span:
        local /= span
    points = np.asarray(local,dtype=np.float64)
    epsilon = max(float(tolerance),np.finfo(float).eps*16)
    face_points = points[tri]
    area = np.linalg.norm(np.cross(face_points[:,1]-face_points[:,0],face_points[:,2]-face_points[:,0]),axis=1)
    degenerate = set(np.flatnonzero(area<=epsilon*epsilon).tolist())
    unresolved = [dict(faces=[int(i)],reason='degenerate_face') for i in sorted(degenerate)]
    candidates, pruned = _candidate_pairs(face_points,epsilon,use_aabb_pruning)
    hits=[]; tested=0; exhausted=False
    for left,right in candidates:
        if tested>=max_candidate_pairs:
            exhausted=True
            break
        tested+=1
        if left in degenerate or right in degenerate:
            continue
        kind,evidence = _triangle_pair(tri[left],tri[right],points,epsilon)
        if kind=='coplanar':
            unresolved.append(dict(faces=[left,right],reason='coplanar_ambiguous'))
        elif kind=='ambiguous':
            unresolved.append(dict(faces=[left,right],reason='numerically_ambiguous'))
        elif kind=='crossing':
            world=[]
            for point in evidence:
                value=np.asarray(point,dtype=np.longdouble)*span+origin
                world.append([float(x) for x in value])
            hits.append(dict(faces=[left,right],evidence=dict(points=world,kind='crossing')))
    if exhausted:
        unresolved.append(dict(faces=[],reason='budget_exhausted'))
    status='incomplete' if unresolved else ('intersections' if hits else 'clean')
    return dict(status=status,intersections=hits,unresolved=unresolved,statistics=dict(
        candidate_pairs=len(candidates),tested_pairs=tested,pruned_pairs=pruned,budget_exhausted=exhausted))
