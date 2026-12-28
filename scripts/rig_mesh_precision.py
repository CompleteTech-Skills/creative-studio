"""Precision checks for indexed triangle geometry."""
import math
from fractions import Fraction
from itertools import groupby

import numpy as np


def exact_coordinates(points):
    # Integer ratios preserve both the original integers and all mantissa bits
    # of NumPy floating types, including long double.
    if points.dtype.kind in 'iu':
        return [[int(x) for x in row] for row in points]
    return [[Fraction(*x.as_integer_ratio()) for x in row] for row in points]


def exact_cross(points, offsets=None):
    p = exact_coordinates(points)
    if offsets is not None:
        p = [[x + dx for x, dx in zip(row, step)]
             for row, step in zip(p, exact_coordinates(offsets))]
    a = [p[1][i] - p[0][i] for i in range(3)]
    b = [p[2][i] - p[0][i] for i in range(3)]
    return [a[i] * b[j] - a[j] * b[i] for i, j in ((1, 2), (2, 0), (0, 1))]


def face_vectors(positions, triangles, *, with_errors=False, offsets=None):
    """Return scaled crosses and log scales for positions plus optional vertex offsets."""
    p = positions[triangles]
    wide = p.astype(np.longdouble)
    eps = np.finfo(wide.dtype).eps
    eps64 = np.finfo(np.float64).eps
    with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
        a, b = wide[:, 1] - wide[:, 0], wide[:, 2] - wide[:, 0]
        sa, sb = np.max(np.abs(a), axis=1), np.max(np.abs(b), axis=1)
        if offsets is not None:
            # Small morphs can vanish if added to distant world positions.
            # Form the two edge differences separately and account for
            # cancellation when a morph shortens either edge.
            delta = offsets[triangles].astype(np.longdouble)
            a += delta[:, 1] - delta[:, 0]
            b += delta[:, 2] - delta[:, 0]
            base_a, base_b = sa, sb
            sa, sb = np.max(np.abs(a), axis=1), np.max(np.abs(b), axis=1)
            amplification = np.maximum(1, np.maximum(base_a / sa, base_b / sb))
            eps = eps * amplification
        a /= np.where(sa, sa, 1)[:, None]
        b /= np.where(sb, sb, 1)[:, None]
        cross = np.cross(a, b)
        magnitude = np.max(np.abs(cross), axis=1)
        log_a, log_b, log_cross = np.log(sa), np.log(sb), np.log(magnitude)
        logs = np.asarray(log_a + log_b + log_cross, dtype=np.float64)
        if with_errors:
            # The scaled edges have components bounded by one, so subtraction,
            # division and cross-product rounding contribute O(eps) absolute
            # error. Normalizing by the cross magnitude amplifies it on slivers.
            # Log-area rounding depends on the operands even if their sum is small.
            errors = np.asarray(32 * eps / magnitude + 8 * eps64 * (
                1 + np.abs(log_a) + np.abs(log_b) + np.abs(log_cross)), dtype=np.float64)
        cross /= np.where(magnitude, magnitude, 1)[:, None]
    uncertain = ~np.isfinite(logs) | (magnitude <= eps * 64)
    if offsets is not None:
        # Recover edges that lost more than five digits in the sum.
        uncertain |= amplification > 1e5
    if positions.dtype.kind in 'iu' or (offsets is not None and offsets.dtype.kind in 'iu'):
        uncertain[:] = True
    for face in np.flatnonzero(uncertain):
        exact = exact_cross(p[face], None if offsets is None else offsets[triangles[face]])
        scale = max(map(abs, exact))
        if scale:
            ratio = Fraction(scale)
            log_num, log_den = math.log(ratio.numerator), math.log(ratio.denominator)
            logs[face] = log_num - log_den
            cross[face] = [float(Fraction(x) / ratio) for x in exact]
            if with_errors:
                errors[face] = 8 * eps64 * (1 + log_num + log_den)
        else:
            cross[face], logs[face] = 0, -np.inf
            if with_errors:
                errors[face] = 0
    vectors = np.asarray(cross, dtype=np.float64)
    return (vectors, logs, errors) if with_errors else (vectors, logs)


def weighted_normal_sums(positions, triangles, face_data, *, offsets=None, groups=None,
                         count=None, contacts=None):
    """Return scaled area sums per vertex, or per smooth fan given groups and count.

    Pass face_vectors(..., with_errors=True) for the same positions and offsets.
    Exactly cancelling sums stay zero so callers can handle undefined normals.
    """
    cross, logs, face_error = face_data
    if groups is None:
        groups, count = triangles, len(positions)
    maximum = np.full(count, -np.inf)
    for i in range(3):
        np.maximum.at(maximum, groups[:, i], logs)
    normals = np.zeros((count, 3), dtype=np.float64)
    total_weight = np.zeros(count, dtype=np.float64)
    total_error = np.zeros(count, dtype=np.float64)
    incident_count = np.zeros(count, dtype=np.intp)
    valid = np.isfinite(logs)
    eps = np.finfo(np.float64).eps
    with np.errstate(under='ignore'):
        for i in range(3):
            vertices = groups[valid, i]
            log_weight = logs[valid] - maximum[vertices]
            weight = np.exp(log_weight)
            np.add.at(normals, vertices, cross[valid] * weight[:, None])
            np.add.at(total_weight, vertices, weight)
            np.add.at(total_error, vertices, (face_error[valid] + eps * np.abs(log_weight)) * weight)
            np.add.at(incident_count, vertices, 1)
    # Recompute a direction when accumulated face and summation errors could
    # change it appreciably. The exact sum recovers underflowed weights.
    # Crease fans use a tighter angular bound than ordinary shading.
    tolerance = 1e-7 if contacts is None else 5e-9
    scale = np.max(np.abs(normals), axis=1)
    rounding = eps * (incident_count + 4) * total_weight
    with np.errstate(under='ignore'):
        uncertain = (total_weight > 0) & (scale * tolerance <= total_error + rounding)
    if contacts is not None:
        # Equal directions at vertex-only contacts must compare identically
        # even when the fans have different areas and accumulation orders.
        uncertain[contacts] = True
    if uncertain.any():
        faces, corners = np.nonzero(valid[:, None] & uncertain[groups])
        vertices = groups[faces, corners]
        # Keep only one vertex's exact sum in memory. Each face is visited at
        # most three times, once per uncertain corner.
        order = np.argsort(vertices, kind='stable')
        for vertex, group in groupby(order, key=vertices.__getitem__):
            exact = [0, 0, 0]
            for incidence in group:
                face = triangles[faces[incidence]]
                step = None if offsets is None else offsets[face]
                cross_exact = exact_cross(positions[face], step)
                exact = [a + b for a, b in zip(exact, cross_exact)]
            magnitude = max(map(abs, exact))
            if magnitude:
                normals[vertex] = [float(Fraction(x) / Fraction(magnitude)) for x in exact]
            else:
                normals[vertex] = 0
    return normals


def preserves_face_winding(source_positions, source_triangles, target_positions, target_triangles,
                           *, faces_per_source=1):
    """Check each consecutive group of target faces against its nondegenerate source face."""
    batch_size = 4096
    for start in range(0, len(source_triangles), batch_size):
        stop = start + batch_size
        source = source_triangles[start:stop]
        target = target_triangles[faces_per_source * start:faces_per_source * stop]
        source_cross, source_logs, source_error = face_vectors(source_positions, source, with_errors=True)
        target_cross, target_logs, target_error = face_vectors(target_positions, target, with_errors=True)
        valid = np.isfinite(source_logs)[:, None]
        if np.any(valid & ~np.isfinite(target_logs.reshape(-1, faces_per_source))):
            return False

        dot = np.einsum('ij,ikj->ik', source_cross, target_cross.reshape(-1, faces_per_source, 3))
        # All cross components are at most one in magnitude. Check near-zero
        # dot products exactly to distinguish a small positive dot from a flip.
        error = 3 * (source_error[:, None] + target_error.reshape(-1, faces_per_source))
        if np.any(valid & (dot < -error)):
            return False
        for face, offset in np.argwhere(valid & (dot <= error)):
            a = exact_cross(source_positions[source[face]])
            b = exact_cross(target_positions[target[face * faces_per_source + offset]])
            if sum(x * y for x, y in zip(a, b)) <= 0:
                return False
    return True
