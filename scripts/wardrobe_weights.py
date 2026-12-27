"""Transfer skin influences to fitted vertices already in body coordinates.

Closest usable triangles win; exact distance ties use the first triangle in
input order. If no triangle is usable, the nearest body vertex wins, with the
lowest vertex index breaking ties. Both triangle and vertex searches are
chunked. This module does not fit geometry or smooth the transferred weights.
"""
from numbers import Integral
import numpy as np


def transfer_weights(garment_positions, body_positions, triangles, joint_indices,
                     joint_weights, *, chunk_size=1024):
    """Return (indices, weights), each shaped (garment vertex count, 4).

    Source rows must be normalized finite nonnegative weights; joint indices are
    nonnegative integers. Repeated joints are summed before the four largest
    influences are selected, with smaller joint indices winning weight ties.
    """
    if not isinstance(chunk_size, Integral) or isinstance(chunk_size, (bool, np.bool_)) or chunk_size < 1:
        raise ValueError('chunk_size must be a positive integer')
    garment = np.asarray(garment_positions, dtype=float)
    body = np.asarray(body_positions, dtype=float)
    faces = np.asarray(triangles)
    indices = np.asarray(joint_indices)
    weights = np.asarray(joint_weights, dtype=float)
    if (garment.ndim != 2 or garment.shape[1] != 3 or not np.isfinite(garment).all()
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
            or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError('source weights must be finite, nonnegative, and normalized')

    result_i = np.zeros((len(garment), 4), dtype=indices.dtype)
    result_w = np.zeros((len(garment), 4), dtype=float)
    for row, point in enumerate(garment):
        best_distance = np.inf
        best_vertices = None
        best_bary = None
        for start in range(0, len(faces), chunk_size):
            face = faces[start:start + chunk_size]
            a, b, c = (body[face[:, k]] for k in range(3))
            ab, ac = b-a, c-a
            aa = np.einsum('ij,ij->i', ab, ab)
            bb = np.einsum('ij,ij->i', ac, ac)
            abac = np.einsum('ij,ij->i', ab, ac)
            det = aa*bb-abac*abac
            usable = det > 1e-14 * aa * bb
            if not usable.any():
                continue
            # Minimize over each edge and, when inside, the projected plane.
            candidates = []
            for p, q, ip, iq in ((a, b, 0, 1), (b, c, 1, 2), (c, a, 2, 0)):
                edge = q-p
                length = np.einsum('ij,ij->i', edge, edge)
                t = np.divide(np.einsum('ij,ij->i', point-p, edge), length,
                              out=np.zeros_like(length), where=length > 0).clip(0, 1)
                bary = np.zeros((len(face), 3))
                bary[:, ip], bary[:, iq] = 1-t, t
                candidates.append(bary)
            ap = point-a
            d1 = np.einsum('ij,ij->i', ap, ab)
            d2 = np.einsum('ij,ij->i', ap, ac)
            u = np.divide(d1*bb-d2*abac, det, out=np.zeros_like(det), where=usable)
            v = np.divide(d2*aa-d1*abac, det, out=np.zeros_like(det), where=usable)
            inside = usable & (u >= 0) & (v >= 0) & (u+v <= 1)
            candidates.append(np.column_stack((1-u-v, u, v)))
            bary = np.stack(candidates, axis=1)
            projected = np.einsum('nki,nij->nkj', bary, body[face])
            distance = np.sum((projected-point)**2, axis=2)
            distance[~usable, :] = np.inf
            distance[~inside, 3] = np.inf
            flat = int(np.argmin(distance))
            f, candidate = np.unravel_index(flat, distance.shape)
            if distance[f, candidate] < best_distance:
                best_distance = distance[f, candidate]
                best_vertices, best_bary = face[f], bary[f, candidate]
        if best_vertices is None:
            # No usable triangles: scan all body vertices, ties favoring the first.
            for start in range(0, len(body), chunk_size):
                distance = np.sum((body[start:start+chunk_size]-point)**2, axis=1)
                nearest = int(np.argmin(distance))
                if distance[nearest] < best_distance:
                    best_distance = distance[nearest]
                    best_vertices = np.array([start+nearest])
                    best_bary = np.array([1.])
        combined = {}
        for vertex, factor in zip(best_vertices, best_bary):
            for joint, weight in zip(indices[vertex], weights[vertex]):
                value = float(factor * weight)
                if value > 0:
                    key = int(joint)
                    combined[key] = combined.get(key, 0.) + value
        selected = sorted(combined.items(), key=lambda item: (-item[1], item[0]))[:4]
        total = sum(value for _, value in selected)
        if not total or not np.isfinite(total):
            raise ValueError('unable to transfer effective weights')
        for col, (joint, value) in enumerate(selected):
            result_i[row, col] = joint
            result_w[row, col] = value / total
    return result_i, result_w
