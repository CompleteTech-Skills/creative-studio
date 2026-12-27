"""Transfer skin influences to fitted vertices already in body coordinates.

Closest usable triangles win; exact distance ties use the first triangle in
input order. If no triangle is usable, the nearest body vertex wins, with the
lowest vertex index breaking ties. Both triangle and vertex searches are
chunked. This module does not fit geometry or smooth the transferred weights.
"""
from fractions import Fraction
from numbers import Integral
import numpy as np

from rig_mesh_precision import exact_coordinates


def _screen_coordinates(points):
    """Use float64 bounds only when every coordinate survives a round trip."""
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        narrowed = points.astype(np.float64, copy=False)
        if not np.array_equal(points, narrowed.astype(points.dtype, copy=False)):
            return None
        return narrowed


def _exact_projection(p, vertices, *, screened):
    """Return exact squared distance and barycentrics, or None for unusable faces."""
    def sub(a, b):
        return tuple(x-y for x, y in zip(a, b))

    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))

    a, b, c = exact_coordinates(vertices)
    ab, ac, ap = sub(b, a), sub(c, a), sub(p, a)
    aa, bb, cross = dot(ab, ab), dot(ac, ac), dot(ab, ac)
    det = aa*bb-cross*cross
    if not screened:
        longest = max(aa, bb, aa + bb - 2*cross)
        if det * 10**14 <= longest * longest:
            return None
    # Integer coordinates also need rational division for exact tie breaking.
    det = Fraction(det)
    d1, d2 = dot(ap, ab), dot(ap, ac)
    u, v = (d1*bb-d2*cross)/det, (d2*aa-d1*cross)/det
    candidates = []
    if u >= 0 and v >= 0 and u+v <= 1:
        candidates.append((1-u-v, u, v))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        edge = sub((a, b, c)[j], (a, b, c)[i])
        t = max(Fraction(0), min(Fraction(1), dot(sub(p, (a, b, c)[i]), edge)/Fraction(dot(edge, edge))))
        bary = [Fraction(0)] * 3
        bary[i], bary[j] = 1-t, t
        candidates.append(tuple(bary))
    def distance(bary):
        delta = tuple(sum(bary[i]*(a, b, c)[i][k] for i in range(3))-p[k] for k in range(3))
        return dot(delta, delta)
    bary = min(candidates, key=distance)
    return distance(bary), bary


def _usable_faces(vertices):
    """Apply the relative area cutoff without raising lengths to extreme powers."""
    with np.errstate(over='ignore', under='ignore'):
        edges = np.roll(vertices, -1, axis=1) - vertices
        # Opposite finite coordinates can have an unrepresentable difference.
        overflow = ~np.isfinite(edges).all(axis=(1, 2))
        if overflow.any():
            half = vertices[overflow] * .5
            edges[overflow] = np.roll(half, -1, axis=1) - half
        scale = np.max(np.abs(edges), axis=(1, 2), keepdims=True)
        edges = np.ldexp(edges, -np.frexp(scale)[1])
        normal = np.cross(edges[:, 0], -edges[:, 2])
        det = np.einsum('ij,ij->i', normal, normal)
        longest = np.einsum('ijk,ijk->ij', edges, edges).max(axis=1)
        return det > 1e-14 * longest * longest


def _box_distance_lower_bound(point, vertices):
    """Round each operation down so even a thin face cannot lose a tie."""
    nearest = np.clip(point, vertices.min(axis=1), vertices.max(axis=1))
    with np.errstate(over='ignore', under='ignore'):
        gap = np.nextafter(np.abs(nearest - point), 0.)
        x, y, z = np.nextafter(gap * gap, 0.).T
        return np.nextafter(np.nextafter(x + y, 0.) + z, 0.)


def transfer_weights(garment_positions, body_positions, triangles, joint_indices,
                     joint_weights, *, chunk_size=1024):
    """Return (indices, weights), each shaped (garment vertex count, 4).

    Source rows must be normalized finite nonnegative weights; joint indices are
    nonnegative integers. Repeated joints are summed before the four largest
    influences are selected, with smaller joint indices winning weight ties.
    """
    if not isinstance(chunk_size, Integral) or isinstance(chunk_size, (bool, np.bool_)) or chunk_size < 1:
        raise ValueError('chunk_size must be a positive integer')
    chunk_size = int(chunk_size)
    garment = np.asarray(garment_positions)
    body = np.asarray(body_positions)
    faces = np.asarray(triangles)
    indices = np.asarray(joint_indices)
    # Match validate_skin by summing floating-point rows in their source precision.
    weights = np.asarray(joint_weights)
    if weights.dtype.kind not in 'biuf':
        raise ValueError('source weights must be real numbers')
    if weights.dtype.kind != 'f':
        weights = weights.astype(float)
    if (garment.dtype.kind not in 'iuf' or body.dtype.kind not in 'iuf'
            or garment.ndim != 2 or garment.shape[1] != 3 or not np.isfinite(garment).all()
            or body.ndim != 2 or body.shape[1] != 3 or not len(body) or not np.isfinite(body).all()):
        raise ValueError('positions must be finite N by 3 arrays and body cannot be empty')
    if faces.size == 0:
        faces = np.empty((0, 3), dtype=np.int64)
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu'
            or (faces.size and (faces.min() < 0 or faces.max() >= len(body)))):
        raise ValueError('triangles must contain valid body vertex indices')
    if (indices.ndim != 2 or indices.shape != weights.shape or len(indices) != len(body)
            or indices.shape[1] == 0 or indices.dtype.kind not in 'iu'
            or (indices.size and indices.min() < 0)):
        raise ValueError('source influences must be matching arrays of nonnegative joint indices')
    if (not np.isfinite(weights).all() or np.any(weights < 0)
            or float(np.max(np.abs(weights.sum(axis=1) - 1))) > 1e-4):
        raise ValueError('source weights must be finite, nonnegative, and normalized')

    result_i = np.zeros((len(garment), 4), dtype=indices.dtype)
    result_w = np.zeros((len(garment), 4), dtype=float)
    screen_body = _screen_coordinates(body)
    screen_garment = _screen_coordinates(garment)
    screened = screen_body is not None and screen_garment is not None
    for row in range(len(garment)):
        point, = exact_coordinates(garment[row:row+1])
        best_face = None
        best_vertices = None
        best_bary = None
        best_exact = None
        for start in range(0, len(faces), chunk_size):
            # Canonical corner order also makes floating-point classification
            # and projection independent of the input winding.
            face = np.sort(faces[start:start + chunk_size], axis=1)
            if screened:
                vertices = screen_body[face]
                usable = np.flatnonzero(_usable_faces(vertices))
                lower = _box_distance_lower_bound(screen_garment[row], vertices[usable])
                candidates = ((usable[k], float(lower[k])) for k in np.argsort(lower))
            else:
                # Rounding can collapse a face or overstate its distance.
                candidates = ((f, 0) for f in range(len(face)))
            for f, bound in candidates:
                if best_exact is not None and bound > best_exact:
                    break
                projection = _exact_projection(point, body[face[f]], screened=screened)
                if projection is None:
                    continue
                exact_distance, exact_bary = projection
                if (best_exact is None or exact_distance < best_exact
                        or (exact_distance == best_exact and start + f < best_face)):
                    best_exact = exact_distance
                    best_face = start + f
                    best_vertices, best_bary = face[f], exact_bary
        if best_vertices is None:
            # No usable triangles: scan all body vertices, ties favoring the first.
            for start in range(0, len(body), chunk_size):
                vertices = exact_coordinates(body[start:start+chunk_size])
                for offset, vertex in enumerate(vertices):
                    distance = sum((x - p)**2 for x, p in zip(vertex, point))
                    if best_exact is None or distance < best_exact:
                        best_exact = distance
                        best_vertices = np.array([start+offset])
                        best_bary = np.array([1.])
        combined = {}
        for vertex, factor in zip(best_vertices, best_bary):
            for joint, weight in zip(indices[vertex], weights[vertex]):
                value = Fraction(factor) * Fraction(*weight.as_integer_ratio())
                if value > 0:
                    key = int(joint)
                    combined[key] = combined.get(key, Fraction(0)) + value
        selected = sorted(combined.items(), key=lambda item: (-item[1], item[0]))[:4]
        total = sum(value for _, value in selected)
        if not total:
            raise ValueError('unable to transfer effective weights')
        for col, (joint, value) in enumerate(selected):
            result_i[row, col] = joint
            result_w[row, col] = value / total
    return result_i, result_w
