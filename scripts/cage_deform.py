"""Mean-value cage coordinates for existing triangular rig meshes.

Bindings retain the target topology and are independent of subsequent mesh edits.
Cage positions supplied for evaluation must use the original vertex ordering.
"""
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from rig_mesh_precision import face_vectors

MAX_WEIGHT_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class CageBinding:
    weights: np.ndarray
    target_triangles: np.ndarray
    rest_target: np.ndarray
    rest_cage: np.ndarray
    cage_faces: np.ndarray
    cage_scale: float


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
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    cross = np.cross((b-a)/scale, (c-a)/scale)
    if np.any(np.linalg.norm(cross, axis=1) < 1e-14):
        raise ValueError('degenerate cage face')
    volume = np.einsum('ij,ij->', (a-p[0])/scale, cross) / 6
    if not np.isfinite(volume) or abs(volume) < 1e-14:
        raise ValueError('singular cage volume')
    return p, t, scale


def _exact_offsets(points, origin):
    # Preserve the binary input values even when subtracting a remote vertex
    # would round away part of a short edge.
    return np.array([[Fraction(float(v)) for v in row] for row in points]) - [
        Fraction(float(v)) for v in origin]


def _cross(a, b):
    return np.array([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
                     a[0]*b[1] - a[1]*b[0]])


def _tetra_weights(x, p):
    # Signed subvolumes give the unique affine coordinates, including on
    # the boundary. Do not classify points by distance to a face.
    a, b, c, v = _exact_offsets([*p[1:], x], p[0])
    bc = _cross(b, c)
    volume = a @ bc
    if not volume:
        raise ValueError('singular cage volume')
    u = v @ bc / volume
    w = v @ _cross(c, a) / volume
    z = v @ _cross(a, b) / volume
    try:
        return np.array([1-u-w-z, u, w, z], dtype=float)
    except OverflowError as exc:
        raise ValueError("unrepresentable tetrahedral weights") from exc


def _coordinates(x, p, t, scale):
    if len(p) == 4:
        return _tetra_weights(x, p)
    delta = (p - x) / scale
    d = np.hypot.reduce(delta, axis=1)
    nearest = np.argmin(d)
    if d[nearest] == 0:
        w = np.zeros(len(p))
        w[nearest] = 1
        return w

    # Use floating point to find possible surface hits, then distinguish
    # coplanarity from a small but significant signed distance exactly.
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    normal = np.cross((b-a)/scale, (c-a)/scale)
    volume = np.einsum('ij,ij->i', delta[t[:, 0]], normal)
    near = np.flatnonzero(np.abs(volume) <= 1e-12)
    for i in near:
        e, f, v = _exact_offsets([b[i], c[i], x], a[i])
        n = _cross(e, f)
        signed = -v @ n
        if signed:
            volume[i] = float(signed / Fraction(float(scale))**3)
            continue
        volume[i] = 0
        area = n @ n
        if not area:
            raise ValueError('degenerate cage face')
        beta = _cross(v, f) @ n / area
        gamma = _cross(e, v) @ n / area
        if beta >= 0 and gamma >= 0 and beta + gamma <= 1:
            w = np.zeros(len(p))
            w[t[i]] = [1-beta-gamma, beta, gamma]
            return w

    u = delta / d[:, None]
    u0, u1, u2 = u[t[:, 0]], u[t[:, 1]], u[t[:, 2]]
    cross = (np.cross(u1, u2), np.cross(u2, u0), np.cross(u0, u1))
    sin = np.column_stack([np.hypot.reduce(v, axis=1) for v in cross])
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
    determinant[near] = volume[near] / np.prod(d[t[near]], axis=1)
    s = np.zeros_like(theta)
    s[valid] = determinant[valid, None] / denom[valid]
    valid &= np.all(s != 0, axis=1)
    # A subnormal sine can produce an overflowing reciprocal. Leave
    # exponent headroom for division and accumulation. Normalization
    # cancels this common power of two.
    factor = 2.0**-128
    w = np.zeros(len(p))
    for i in range(3):
        j, k = (i+1)%3, (i+2)%3
        angle = (theta[valid, i] - cos[valid, j]*theta[valid, k]
                 - cos[valid, k]*theta[valid, j])
        contrib = factor * angle / (d[t[valid, i]]*sin[valid, j]*s[valid, k])
        np.add.at(w, t[valid, i], contrib)
    total = w.sum()
    if not np.isfinite(w).all() or not np.isfinite(total) or abs(total) < factor * 1e-14:
        raise ValueError('singular mean-value coordinates')
    w /= total
    if not np.allclose(w @ delta, 0, atol=1e-9):
        raise ValueError('unstable mean-value coordinates')
    return w


def bind_cage(target_mesh, cage_mesh):
    """Bind target vertices to a closed triangular cage; return a CageBinding."""
    target = _positions(target_mesh.positions)
    triangles = _triangles(target_mesh.triangles, len(target)).copy()
    p, faces, scale = _cage(cage_mesh)
    if len(target)*len(p)*8 > MAX_WEIGHT_BYTES:
        raise ValueError('cage weight storage limit exceeded')
    weights = np.empty((len(target), len(p)), dtype=np.float64)
    # One target at a time bounds temporary storage by cage topology size.
    for i, x in enumerate(target):
        weights[i] = _coordinates(x, p, faces, scale)
    return CageBinding(weights, triangles, target.copy(), p.copy(), faces.copy(), scale)


def _deformed_normals(positions, triangles):
    faces, log_area = face_vectors(positions, triangles)
    active = np.isfinite(log_area)
    triangles, faces, log_area = triangles[active], faces[active], log_area[active]

    # Scale by the largest incident face at each vertex so relative areas
    # survive even when the unscaled cross products would overflow.
    local_max = np.full(len(positions), -np.inf)
    for indices in triangles.T:
        np.maximum.at(local_max, indices, log_area)

    normals = np.zeros_like(positions)
    for indices in triangles.T:
        relative = np.exp(log_area - local_max[indices])
        np.add.at(normals, indices, faces * relative[:, None])
    length = np.hypot.reduce(normals, axis=1)
    valid = length > 0
    normals[valid] /= length[valid, None]
    normals[~valid] = [0, 1, 0]
    return normals


def _evaluate(rest, w, cage, delta):
    # Rounded weights can erase small details at cage scale. Apply the
    # change to the saved target, using uniform translations directly.
    with np.errstate(over='ignore', invalid='ignore'):
        uniform = np.all(delta == delta[0], axis=0)
        change = w @ delta
        change[:, uniform] = delta[0, uniform]
        positions = rest + change

        # A large contraction can cancel the rest position completely.
        # Prefer direct evaluation where its weighted terms are smaller,
        # or where subtracting opposite finite endpoints overflowed.
        magnitude = np.abs(w)
        direct = magnitude @ np.abs(cage) < magnitude @ np.abs(delta)
        direct |= ~np.isfinite(positions)
        if direct.any():
            np.copyto(positions, w @ cage, where=direct)
    if not np.isfinite(positions).all():
        raise ValueError('nonfinite deformed positions')
    return positions


def _morph_offsets(offsets, binding, cage, delta, positions):
    offsets = _positions(offsets)
    if offsets.shape != positions.shape:
        raise ValueError('morph positions must match target topology')
    if np.array_equal(cage, binding.rest_cage):
        return offsets.copy()

    # A nonlinear cage needs distinct coordinates for each displaced point.
    # Stream them so morphs do not multiply the binding's weight storage.
    result = np.zeros_like(offsets)
    for i in np.flatnonzero(np.any(offsets, axis=1)):
        with np.errstate(over='ignore'):
            point = binding.rest_target[i] + offsets[i]
        if not np.isfinite(point).all():
            raise ValueError('nonfinite morph positions')
        w = _coordinates(point, binding.rest_cage, binding.cage_faces, binding.cage_scale)
        moved = _evaluate(point[None], w[None], cage, delta)
        with np.errstate(over='ignore'):
            result[i] = moved[0] - positions[i]
    return _positions(result)


def deform_with_cage(target_mesh, weights, deformed_cage_positions):
    """Deform the base and each full morph target, then recompute base normals."""
    target = _positions(target_mesh.positions)
    t = _triangles(target_mesh.triangles, len(target))
    cage = _positions(deformed_cage_positions)
    if not isinstance(weights, CageBinding) or weights.weights.shape != (len(target), len(cage)) or not np.array_equal(t, weights.target_triangles) or not np.isfinite(weights.weights).all():
        raise ValueError('binding does not match target or cage topology')
    with np.errstate(over='ignore'):
        delta = cage - weights.rest_cage
    positions = _evaluate(weights.rest_target, weights.weights, cage, delta)
    result = deepcopy(target_mesh)
    result.positions = positions
    result.attributes['NORMAL'] = _deformed_normals(positions, t)
    result.attributes.pop('TANGENT', None)
    for morph in result.morphs.values():
        if 'POSITION' in morph:
            morph['POSITION'] = _morph_offsets(morph['POSITION'], weights, cage, delta, positions)
        morph.pop('TANGENT', None)
        morph.pop('NORMAL', None)
    return result
