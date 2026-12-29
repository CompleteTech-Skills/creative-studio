"""Mean-value cage coordinates for existing triangular rig meshes.

Bindings retain the target topology and are independent of subsequent mesh edits.
Cage positions supplied for evaluation must use the original vertex ordering.
Positions and morph offsets must be exactly representable as finite float64 values.
"""
from copy import deepcopy
from dataclasses import dataclass
from decimal import Context, Decimal, getcontext, localcontext
from fractions import Fraction
from itertools import chain
from math import ceil, log10

import numpy as np

from rig_mesh_precision import exact_coordinates, face_vectors, weighted_normal_sums

MAX_WEIGHT_BYTES = 128 * 1024 * 1024

# Negative surface_faces entries identify dense rows. A retried row may
# contain weights too small to store, so also retry it on non-affine edits.
_DENSE = -1
_PRECISE = -2


@dataclass(frozen=True)
class CageBinding:
    weights: np.ndarray
    target_triangles: np.ndarray
    rest_target: np.ndarray
    rest_cage: np.ndarray
    cage_faces: np.ndarray
    cage_scale: float
    surface_faces: np.ndarray


def _positions(value):
    try:
        # Inferring a common dtype for a mixed sequence can already round integers.
        source = np.asarray(value, dtype=None if isinstance(value, np.ndarray) else object)
        if source.dtype.kind not in 'biufO':
            raise ValueError('expected real coordinates')
        with np.errstate(over='ignore', under='ignore'):
            p = source.astype(np.float64, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('positions must be finite N by 3 arrays') from exc
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError('positions must be finite N by 3 arrays')
    if source is p or (source.dtype.kind != 'O' and source.itemsize <= 4):
        return p

    # Comparing int64 with float64 directly promotes both to float64.
    # Reject floats at or above the integer type's exclusive upper bound before
    # casting back, since out-of-range casts saturate on ARM64 and are UB in C.
    if source.dtype.kind == 'O':
        exact = all((int(x) if isinstance(x, np.integer) else x) == float(y)
                    for x, y in zip(source.flat, p.flat))
    elif source.dtype.kind in 'iu':
        limit = 2.0 ** (8 * source.itemsize - (source.dtype.kind == 'i'))
        exact = bool(np.all(p < limit)) and np.array_equal(source, p.astype(source.dtype, copy=False))
    else:
        exact = np.array_equal(source, p.astype(source.dtype, copy=False))
    if not exact:
        raise ValueError('positions must be exactly representable as float64')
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


def _face_coordinates(x, triangle, tail=0):
    a, b, c = triangle
    e, f, v = _exact_offsets([b, c, x], a)
    v += tail
    n = _cross(e, f)
    signed = -v @ n
    if signed:
        return signed, None
    area = n @ n
    if not area:
        raise ValueError('degenerate cage face')
    beta = _cross(v, f) @ n / area
    gamma = _cross(e, v) @ n / area
    alpha = 1 - beta - gamma
    if min(alpha, beta, gamma) < 0:
        return 0, None
    return 0, np.array([alpha, beta, gamma])


def _decimal(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def _angle(sine, cosine):
    """atan2 for a positive sine, with both arguments scaled equally."""
    # Halve the angle until the tangent series converges quickly. Use
    # cot(theta/2) = (1 + cos(theta))/sin(theta) only in the acute case.
    factor = 1
    while cosine < 8*sine:
        radius = (cosine*cosine + sine*sine).sqrt()
        if cosine < 0:
            sine, cosine = radius - cosine, sine
        else:
            cosine += radius
        factor *= 2
    tangent = sine / cosine
    ratio = -tangent*tangent
    angle = power = tangent
    denominator = 1
    while True:
        power *= ratio
        denominator += 2
        updated = angle + power / denominator
        if updated == angle:
            return factor * angle
        angle = updated


def _log10_abs(value):
    if isinstance(value, Fraction):
        return log10(abs(value.numerator)) - log10(value.denominator)
    return log10(abs(float(value)))


def _weight_context(p, scale, x, step):
    # Resolve small coordinates and morph steps relative to the cage, with
    # guard digits for the spherical area. Either endpoint of a tiny gap
    # can be near zero, so include the controls as well as the target.
    sizes = chain(p.flat, x, np.atleast_1d(step))
    smallest = min((_log10_abs(v) for v in sizes if v), default=0.0)
    lost = max(0, int(log10(scale) - smallest))
    return localcontext(Context(prec=40 + lost))


def _precise_weights(x, p, t, step=0):
    """Recover one dense row for binding or non-affine evaluation."""
    delta = _exact_offsets(p, x) - step
    faces = []
    max_log_amp = -np.inf
    for face in t:
        a, b, c = delta[face]
        crosses = (_cross(b, c), _cross(c, a), _cross(a, b))
        volume = a @ crosses[0]
        if not volume:
            _, barycentric = _face_coordinates(x, p[face], step)
            if barycentric is not None:
                result = np.full(len(p), Fraction(0))
                result[face] = barycentric
                return result
            continue
        cross_max = max(abs(v) for cross in crosses for v in cross)
        max_log_amp = max(max_log_amp, _log10_abs(cross_max) - _log10_abs(volume))
        faces.append((face, crosses, (b @ c, c @ a, a @ b), volume))
    if not faces:
        raise ValueError('singular mean-value coordinates')

    # Size Decimal precision so dividing spherical area rounding noise by a
    # tiny face volume cannot corrupt the normalized weights.
    target_prec = getcontext().prec
    log_amp = max_log_amp + log10(len(faces))
    d_scale = max((abs(v) for row in delta for v in row), default=Fraction(0))
    base_extra = max(0, ceil(_log10_abs(d_scale) + log_amp)) if d_scale else 0
    prec = target_prec + 12

    for _ in range(5):
        with localcontext(Context(prec=prec)):
            weights = np.full(len(p), Decimal(0))
            for face, crosses, dots, volume in faces:
                # Twice the spherical triangle's vector area is the sum of its
                # edge angles times their unit normals. Resolve it in the basis
                # (a,b,c) by signed volumes to get the same weights as _coordinates.
                area = np.full(3, Decimal(0))
                normals = np.array([[_decimal(v) for v in cross] for cross in crosses])
                for normal, dot in zip(normals, dots):
                    length = (normal @ normal).sqrt()
                    area += normal * (_angle(length, _decimal(dot)) / length)
                weights[face] += (normals @ area) / _decimal(volume)
            total = weights.sum()
            if total and total.is_finite():
                log_total = total.adjusted()
                max_w = max(abs(w) for w in weights)
                log_cancel = max(0, max_w.adjusted() - log_total) if max_w else 0
                needed = target_prec + max(0, ceil(log_amp - log_total) + log_cancel) + 12
                if needed <= prec:
                    weights = np.array([Fraction(w) for w in weights])
                    return weights / weights.sum()
                prec = max(needed, target_prec + base_extra + 12)
            else:
                prec = max(prec + target_prec, target_prec + base_extra + 12)
    raise ValueError('singular mean-value coordinates')


def _coordinates(x, p, t, scale, offset=None):
    """Return exact weights and a face index, or a dense row and its precision flag."""
    if len(p) == 4:
        return _tetra_weights(x, p), _DENSE
    # Keep the low part of a morph point when the base is far from zero.
    # Subtract it after moving the controls into the point's local frame.
    if offset is None:
        tail = 0
        delta = (p - x) / scale
    else:
        base, step = np.array(exact_coordinates(np.stack((x, offset))))
        point = base + step
        try:
            x = point.astype(float)
        except OverflowError as exc:
            raise ValueError('nonfinite morph positions') from exc
        tail = point - exact_coordinates(x[None])[0]
        delta = ((p - x) - tail.astype(float)) / scale
    d = np.hypot.reduce(delta, axis=1)

    # Use floating point to find possible surface hits, then distinguish
    # coplanarity from a small but significant signed distance exactly.
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    normal = np.cross((b-a)/scale, (c-a)/scale)
    volume = np.einsum('ij,ij->i', delta[t[:, 0]], normal)
    near = np.flatnonzero(np.abs(volume) <= 1e-12)
    retry = False
    for i in near:
        signed, barycentric = _face_coordinates(x, p[t[i]], tail)
        if barycentric is not None:
            return barycentric, i
        volume[i] = float(signed / Fraction(float(scale))**3)
        # Finish checking for exact surface hits before retrying.
        if signed and abs(volume[i]) < np.finfo(float).tiny:
            retry = True

    if not retry and np.all(d > 0):
        with np.errstate(over='ignore', divide='ignore', invalid='ignore', under='ignore'):
            w = _spherical_weights(delta, d, t, near, volume)
        if w is not None:
            return w, _DENSE

    with _weight_context(p, scale, x, tail):
        weights = _precise_weights(x, p, t, tail)
    try:
        w = weights.astype(float)
    except OverflowError as exc:
        raise ValueError('unrepresentable mean-value coordinates') from exc
    if not np.isfinite(w).all() or not np.allclose(w @ delta, 0, atol=1e-9):
        raise ValueError('unstable mean-value coordinates')
    return w, _PRECISE


def _spherical_weights(delta, d, t, near, volume):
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
    if np.any(~valid & (volume != 0)):
        return None
    # A subnormal sine can produce an overflowing reciprocal. Leave
    # exponent headroom for division and accumulation. Normalization
    # cancels this common power of two.
    factor = 2.0**-128
    eps = np.finfo(float).eps
    exact_det = np.zeros(len(t), dtype=bool)
    exact_det[near] = True
    det_rel = np.where(exact_det[valid], 0.0, eps / np.abs(determinant[valid]))
    w = np.zeros(len(delta))
    error = 0.0
    for i in range(3):
        j, k = (i+1)%3, (i+2)%3
        angle = (theta[valid, i] - cos[valid, j]*theta[valid, k]
                 - cos[valid, k]*theta[valid, j])
        scale_i = d[t[valid, i]]*sin[valid, j]*s[valid, k]
        contrib = factor * angle / scale_i
        angle_err = eps * (theta[valid, i]
                           + theta[valid, k] * (1/sin[valid, k] + 1/sin[valid, i])
                           + theta[valid, j] * (1/sin[valid, j] + 1/sin[valid, i]))
        error += np.sum(factor * angle_err / np.abs(scale_i)
                        + np.abs(contrib) * (det_rel + eps))
        np.add.at(w, t[valid, i], contrib)
    total = w.sum()
    if (not np.isfinite(w).all() or not np.isfinite(total)
            or not np.isfinite(error) or abs(total) < factor * 1e-14):
        return None
    # Reject rows where cancellation or a tiny determinant can corrupt
    # normalized weights, since face-plane errors still pass w @ delta.
    if error / abs(total) * (1 + np.max(np.abs(w)) / abs(total)) > 1e-11:
        return None
    w /= total
    return w if np.allclose(w @ delta, 0, atol=1e-9) else None


def bind_cage(target_mesh, cage_mesh):
    """Bind target vertices to a closed triangular cage; return a CageBinding."""
    target = _positions(target_mesh.positions)
    triangles = _triangles(target_mesh.triangles, len(target)).copy()
    p, faces, scale = _cage(cage_mesh)
    if len(target)*len(p)*8 > MAX_WEIGHT_BYTES:
        raise ValueError('cage weight storage limit exceeded')
    weights = np.zeros((len(target), len(p)), dtype=np.float64)
    # Keep only a face index per vertex. Its exact weights can be recovered
    # from the saved geometry without storing a second weight matrix.
    surface_faces = np.empty(len(target), dtype=np.intp)
    # One target at a time bounds temporary storage by cage topology size.
    for i, x in enumerate(target):
        w, face = _coordinates(x, p, faces, scale)
        surface_faces[i] = face
        if face >= 0:
            weights[i, faces[face]] = w
        else:
            weights[i] = w
    return CageBinding(weights, triangles, target.copy(), p.copy(), faces.copy(), scale,
                       surface_faces)


def _deformed_normals(positions, triangles, offsets=None):
    face_data = face_vectors(positions, triangles, with_errors=True, offsets=offsets)
    normals = weighted_normal_sums(positions, triangles, face_data, offsets=offsets)
    length = np.hypot.reduce(normals, axis=1)
    valid = length > 0
    normals[valid] /= length[valid, None]
    normals[~valid] = [0, 1, 0]
    return normals


def _affine_split(binding, cage):
    # Choose four widely separated controls by distance from the first
    # point, then the line, then the plane. Solve in exact arithmetic so
    # even a tiny translation or residual survives at large cage scales.
    rest = binding.rest_cage
    d = (rest - rest[0]) / binding.cage_scale
    i = np.argmax(np.linalg.norm(d, axis=1))
    normals = np.cross(d[i], d)
    j = np.argmax(np.linalg.norm(normals, axis=1))
    k = np.argmax(np.abs(d @ normals[j]))
    indices = [i, j, k]
    source = np.array(exact_coordinates(rest))
    moved = np.array(exact_coordinates(cage))
    a, b, c = source[indices] - source[0]
    cofactors = np.array([_cross(b, c), _cross(c, a), _cross(a, b)])
    volume = a @ cofactors[0]
    if not volume:
        raise ValueError('singular cage volume')
    linear = cofactors.T @ (moved[indices] - moved[0]) / volume
    shift = moved[0] - source[0] @ linear
    residual = moved - source @ linear - shift
    return linear, shift, residual


class _Deformation:
    def __init__(self, binding, cage):
        self.binding = binding
        self.exact = _affine_split(binding, cage)
        linear, _, residual = self.exact
        self.affine = not np.any(residual)
        self.translation = self.affine and np.array_equal(linear, np.eye(3))
        # A scale, shift or residual can underflow even when the output is representable.
        if any(v and abs(v) < float(np.finfo(float).tiny)
               for part in self.exact for v in part.flat):
            self.coefficients = None
            return
        try:
            self.coefficients = tuple(part.astype(float) for part in self.exact)
        except OverflowError:
            # Finite controls can span more than the float64 range.
            self.coefficients = None

    def _needs_exact_affine(self, *, vectors=False):
        # Rounded coefficients or intermediate sums can merge points a float64
        # step apart even when there is no cancellation. Include any nonzero
        # residual term so a single float64 rounding per axis is required.
        linear, shift, _ = self.coefficients
        exact_linear, exact_shift, exact_residual = self.exact
        rounded = np.any(exact_linear != linear, axis=0)
        k = np.count_nonzero(linear, axis=0)
        unit = (k == 1) & np.any(np.abs(linear) == 1, axis=0)
        terms = k.copy()
        if not vectors:
            rounded |= exact_shift != shift
            terms += shift != 0
        if not self.affine:
            terms += np.any(exact_residual != 0, axis=0)
        multi = (k > 1) | (terms > 2) | ((terms == 2) & (k == 1) & ~unit)
        return bool(np.any(rounded | multi))

    def _precise_residual(self, i, step=None):
        binding = self.binding
        x = binding.rest_target[i]
        p, t = binding.rest_cage, binding.cage_faces
        # Use the same precision for both rows and subtract before rounding.
        with _weight_context(p, binding.cage_scale, x, 0 if step is None else step):
            start = _precise_weights(x, p, t)
            if step is None:
                return start @ self.exact[2]
            end = _precise_weights(x, p, t, step)
            return (end - start) @ self.exact[2]

    def _bound_residual(self, i):
        binding = self.binding
        residual = self.exact[2]
        face = binding.surface_faces[i]
        if face < 0:
            return self._precise_residual(i)
        indices = binding.cage_faces[face]
        _, barycentric = _face_coordinates(binding.rest_target[i], binding.rest_cage[indices])
        return barycentric @ residual[indices]

    def morph_vector(self, i, offset):
        binding = self.binding
        change = None
        # A tiny step can disappear in the local coordinates themselves.
        # For larger steps also test for cancellation between the *original*
        # rows, before accepting the float difference.
        if (binding.surface_faces[i] != _PRECISE and
                np.min(np.abs(offset[offset != 0])) >= 1e-4 * binding.cage_scale):
            w, face = _coordinates(binding.rest_target[i], binding.rest_cage,
                                   binding.cage_faces, binding.cage_scale, offset)
            if face >= 0 and binding.surface_faces[i] >= 0:
                change = w @ self.exact[2][binding.cage_faces[face]] - self._bound_residual(i)
            elif face == binding.surface_faces[i] == _DENSE and self.coefficients is not None:
                linear, _, residual = self.coefficients
                start = binding.weights[i]
                with np.errstate(over='ignore', invalid='ignore'):
                    residual_change = (w - start) @ residual
                    residual_bound = (np.abs(w) + np.abs(start)) @ np.abs(residual)
                    value = offset @ linear + residual_change
                    magnitude = np.abs(offset) @ np.abs(linear) + residual_bound
                    accurate = (
                        np.isfinite(value).all()
                        and np.all(np.abs(value) >= 1e-5 * magnitude)
                        and np.all(np.abs(residual_change) >= 1e-5 * residual_bound)
                        and np.all(residual_bound <= 4 * np.abs(value))
                    )
                if accurate:
                    if not self._needs_exact_affine(vectors=True):
                        return value
                    change = np.array(exact_coordinates(residual_change[None])[0])

        step = np.array(exact_coordinates(offset[None])[0])
        if change is None:
            change = self._precise_residual(i, step)
        value = step @ self.exact[0] + change
        try:
            return value.astype(float)
        except OverflowError as exc:
            raise ValueError('nonfinite deformed positions') from exc

    def evaluate(self, points, *, vectors=False):
        # Mean-value coordinates reproduce affine maps. Apply that part
        # directly, since distinct points may have identical rounded weights.
        # Only affine morphs can be evaluated as a batch of vectors.
        retry_affine = False
        if self.coefficients is None:
            result = np.empty_like(points)
            uncertain = np.ones_like(points, dtype=bool)
        else:
            linear, shift, residual = self.coefficients
            with np.errstate(over='ignore', invalid='ignore'):
                result = points @ linear
                magnitude = np.abs(points) @ np.abs(linear)
                if not vectors:
                    result += shift
                    magnitude += np.abs(shift)
                if not self.affine:
                    weights = self.binding.weights
                    residual_motion = weights @ residual
                    residual_bound = np.abs(weights) @ np.abs(residual)
                    result += residual_motion
                    magnitude += residual_bound
                # Losing five decimal digits leaves about eleven in float64.
                uncertain = ~np.isfinite(result) | (np.abs(result) < 1e-5*magnitude)
                if not self.affine:
                    # A shift or shear can mask cancellation inside the residual
                    # term or leave float64 weight rounding visible in the output.
                    uncertain |= (
                        (np.abs(residual_motion) < 1e-5 * residual_bound)
                        | (residual_bound > 4 * np.abs(result))
                    )

            retry_affine = self._needs_exact_affine(vectors=vectors)

        # A weight can round to zero and hide its contribution entirely
        # from the cancellation check on surface and high-precision rows.
        if not self.affine:
            uncertain[self.binding.surface_faces != _DENSE] = True
        retry_row = uncertain.any(axis=1)
        linear, shift, _ = self.exact
        for i in np.flatnonzero(retry_row | retry_affine):
            value = exact_coordinates(points[i:i+1])[0] @ linear
            if not vectors:
                value += shift
            if not self.affine:
                if retry_row[i]:
                    value += self._bound_residual(i)
                else:
                    # Keep the dense weight calculation when only the affine
                    # sum needs more precision, and round after combining them.
                    value += exact_coordinates(residual_motion[i:i+1])[0]
            try:
                result[i] = value.astype(float)
            except OverflowError as exc:
                raise ValueError('nonfinite deformed positions') from exc
        return result


def _morph_offsets(offsets, binding, deformation):
    offsets = _positions(offsets)
    if offsets.shape != binding.rest_target.shape:
        raise ValueError('morph positions must match target topology')
    if deformation.translation:
        return offsets.copy()
    if deformation.affine:
        return deformation.evaluate(offsets, vectors=True)

    # Stream displaced coordinates so morphs do not multiply weight storage.
    result = np.zeros_like(offsets)
    for i in np.flatnonzero(np.any(offsets, axis=1)):
        result[i] = deformation.morph_vector(i, offsets[i])
    return result


def deform_with_cage(target_mesh, weights, deformed_cage_positions):
    """Deform the base and each full morph target, rebuilding normals and their deltas."""
    target = _positions(target_mesh.positions)
    t = _triangles(target_mesh.triangles, len(target))
    cage = _positions(deformed_cage_positions)
    if not isinstance(weights, CageBinding) or weights.weights.shape != (len(target), len(cage)) or not np.array_equal(t, weights.target_triangles) or not np.isfinite(weights.weights).all():
        raise ValueError('binding does not match target or cage topology')
    deformation = _Deformation(weights, cage)
    positions = deformation.evaluate(weights.rest_target)
    result = deepcopy(target_mesh)
    result.positions = positions
    base_normals = _deformed_normals(positions, t)
    result.attributes['NORMAL'] = base_normals
    result.attributes.pop('TANGENT', None)
    for name, morph in result.morphs.items():
        # deepcopy preserves aliases between names. Always read the source.
        source = target_mesh.morphs[name]
        if 'POSITION' not in source:
            raise ValueError('morph targets require position deltas')
        offsets = _morph_offsets(source['POSITION'], weights, deformation)
        morph['POSITION'] = offsets
        morph['NORMAL'] = _deformed_normals(positions, t, offsets) - base_normals
        morph.pop('TANGENT', None)
    return result
