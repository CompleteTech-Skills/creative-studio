"""Mean-value cage coordinates for existing triangular rig meshes.

Bindings retain the target topology and are independent of subsequent mesh edits.
Cage positions supplied for evaluation must use the original vertex ordering.
"""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

MAX_WEIGHT_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class CageBinding:
    weights: np.ndarray
    target_triangles: np.ndarray


def _positions(value):
    try:
        p = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('positions must be finite N by 3 arrays') from exc
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError('positions must be finite N by 3 arrays')
    return p


def _triangles(value, count):
    t = np.asarray(value)
    if t.size == 0:
        return np.empty((0, 3), dtype=np.int64)
    if t.ndim != 2 or t.shape[1] != 3 or t.dtype.kind not in 'iu':
        raise ValueError('triangles must be an integer M by 3 array')
    if np.any(t < 0) or np.any(t >= count):
        raise ValueError('triangle index out of range')
    return t.astype(np.int64, copy=False)


def _cage(cage):
    p = _positions(cage.positions)
    t = _triangles(cage.triangles, len(p))
    if len(p) < 4 or len(t) < 4 or len(np.unique(t)) != len(p):
        raise ValueError('cage must be a closed triangular surface')
    edges = np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]))
    undirected = np.sort(edges, axis=1)
    _, inverse, counts = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
    direction = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    if np.any(counts != 2) or np.any(np.bincount(inverse, weights=direction) != 0):
        raise ValueError('cage must be closed and consistently wound')
    scale = np.max(np.ptp(p, axis=0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('singular cage')
    # Work in a local, dimensionless frame to limit scale sensitivity.
    q = (p - p[0]) / scale
    a, b, c = q[t[:, 0]], q[t[:, 1]], q[t[:, 2]]
    cross = np.cross(b-a, c-a)
    if np.any(np.linalg.norm(cross, axis=1) < 1e-14):
        raise ValueError('degenerate cage face')
    volume = np.einsum('ij,ij->', a, np.cross(b, c)) / 6
    if not np.isfinite(volume) or abs(volume) < 1e-14:
        raise ValueError('singular cage volume')
    return p, q, t, scale


def _coordinates(x, q, t):
    delta = q - x
    d = np.linalg.norm(delta, axis=1)
    nearest = np.argmin(d)
    separation = np.linalg.norm(q - q[nearest], axis=1)
    separation[nearest] = np.inf
    # A tolerance must not swallow another control or the edge between them.
    tolerance = min(1e-12, separation.min() * .25)
    if d[nearest] == 0:
        w = np.zeros(len(q)); w[nearest] = 1
        return w
    # Surface points are handled directly with triangle barycentric coordinates,
    # including edges shared by two faces.
    a, b, c = q[t[:, 0]], q[t[:, 1]], q[t[:, 2]]
    e0, e1, v = b-a, c-a, x-a
    normal = np.cross(e0, e1)
    n2 = np.einsum('ij,ij->i', normal, normal)
    plane = np.abs(np.einsum('ij,ij->i', v, normal)) / np.sqrt(n2)
    beta = np.einsum('ij,ij->i', np.cross(v, e1), normal) / n2
    gamma = np.einsum('ij,ij->i', np.cross(e0, v), normal) / n2
    bary = np.column_stack((1-beta-gamma, beta, gamma))
    reconstructed = np.einsum('ij,ijk->ik', bary, q[t])
    error = np.linalg.norm(reconstructed - x, axis=1)
    # Compare projections before snapping to a nearby control. Even a point
    # within the snap radius can lie exactly on a short edge.
    on = np.flatnonzero((plane < tolerance) & (error < tolerance) &
                        np.all(bary >= -1e-12, axis=1))
    if len(on):
        # Use control indices to break geometric ties independently of face order.
        best = min(on, key=lambda i: (error[i], plane[i], *sorted(t[i])))
        w = np.zeros(len(q))
        w[t[best]] = bary[best]
        return w / w.sum()
    if d[nearest] < tolerance:
        w = np.zeros(len(q))
        w[nearest] = 1
        return w
    u = delta / d[:, None]
    u0, u1, u2 = u[t[:, 0]], u[t[:, 1]], u[t[:, 2]]
    cross = (np.cross(u1, u2), np.cross(u2, u0), np.cross(u0, u1))
    sin = np.column_stack([np.linalg.norm(v, axis=1) for v in cross])
    dots = np.column_stack((np.einsum('ij,ij->i', u1, u2),
                            np.einsum('ij,ij->i', u2, u0),
                            np.einsum('ij,ij->i', u0, u1)))
    theta = np.arctan2(sin, dots)
    denom = np.column_stack((sin[:, 1]*sin[:, 2], sin[:, 2]*sin[:, 0], sin[:, 0]*sin[:, 1]))
    # Coplanar extensions subtend no solid angle and have a zero contribution.
    valid = np.all(denom > 0, axis=1)
    cos = np.zeros_like(theta)
    for i in range(3):
        j, k = (i+1)%3, (i+2)%3
        cos[valid, i] = -np.einsum('ij,ij->i', cross[j][valid], cross[k][valid]) / denom[valid, i]
    cos = np.clip(cos, -1, 1)
    determinant = np.einsum('ij,ij->i', u0, cross[0])
    s = np.zeros_like(theta)
    s[valid] = determinant[valid, None] / denom[valid]
    valid &= np.all(np.abs(s) > 1e-12, axis=1)
    w = np.zeros(len(q))
    for i in range(3):
        j, k = (i+1)%3, (i+2)%3
        contrib = (theta[valid, i]-cos[valid, j]*theta[valid, k]-cos[valid, k]*theta[valid, j]) / (d[t[valid, i]]*sin[valid, j]*s[valid, k])
        np.add.at(w, t[valid, i], contrib)
    total = w.sum()
    if not np.isfinite(w).all() or not np.isfinite(total) or abs(total) < 1e-14:
        raise ValueError('singular mean-value coordinates')
    w /= total
    if not np.allclose(w @ q, x, rtol=1e-7, atol=1e-9):
        raise ValueError('unstable mean-value coordinates')
    return w


def bind_cage(target_mesh, cage_mesh):
    """Bind target vertices to a closed triangular cage; return a CageBinding."""
    target = _positions(target_mesh.positions)
    triangles = _triangles(target_mesh.triangles, len(target)).copy()
    p, q, faces, scale = _cage(cage_mesh)
    if len(target)*len(p)*8 > MAX_WEIGHT_BYTES:
        raise ValueError('cage weight storage limit exceeded')
    weights = np.empty((len(target), len(p)), dtype=np.float64)
    # One target at a time bounds temporary storage by cage topology size.
    for i, x in enumerate(target):
        weights[i] = _coordinates((x-p[0])/scale, q, faces)
    return CageBinding(weights, triangles)


def _deformed_normals(positions, triangles):
    # Keep edge powers of two separate so even tiny faces have a representable
    # cross product. Restore relative areas at a common scale per vertex.
    a, b, c = positions[triangles].transpose(1, 0, 2)
    edges = np.stack((b - a, c - a))
    powers = np.frexp(np.max(np.abs(edges), axis=2))[1]
    first, second = np.ldexp(edges, -powers[..., None])
    faces = np.cross(first, second)
    active = faces.any(axis=1)
    triangles, faces = triangles[active], faces[active]
    area_power = powers.sum(axis=0)[active]
    local_power = np.full(len(positions), area_power.min(initial=0))
    for indices in triangles.T:
        np.maximum.at(local_power, indices, area_power)

    normals = np.zeros_like(positions)
    for indices in triangles.T:
        relative = area_power - local_power[indices]
        np.add.at(normals, indices, np.ldexp(faces, relative[:, None]))
    length = np.hypot.reduce(normals, axis=1)
    valid = length > 0
    normals[valid] /= length[valid, None]
    normals[~valid] = [0, 1, 0]
    return normals


def deform_with_cage(target_mesh, weights, deformed_cage_positions):
    """Return a copy with new normals; invalidate stale tangent and morph directions."""
    target = _positions(target_mesh.positions)
    t = _triangles(target_mesh.triangles, len(target))
    cage = _positions(deformed_cage_positions)
    if not isinstance(weights, CageBinding) or weights.weights.shape != (len(target), len(cage)) or not np.array_equal(t, weights.target_triangles) or not np.isfinite(weights.weights).all():
        raise ValueError('binding does not match target or cage topology')
    positions = weights.weights @ cage
    if not np.isfinite(positions).all():
        raise ValueError('nonfinite deformed positions')
    result = deepcopy(target_mesh)
    result.positions = positions
    result.attributes['NORMAL'] = _deformed_normals(positions, t)
    result.attributes.pop('TANGENT', None)
    for morph in result.morphs.values():
        morph.pop('TANGENT', None)
        morph.pop('NORMAL', None)
    return result
