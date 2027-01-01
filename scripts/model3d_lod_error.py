"""Deterministic sampled bidirectional triangle-surface error measurements.

Coordinates and ``sample_spacing_m`` are in meters. Each triangle is sampled
on a uniform barycentric lattice, including its vertices. If its longest edge
is L, the lattice uses ceil(L / spacing) divisions. Every point in a lattice
cell is within L / divisions of one of that cell's sampled vertices. Distance
to a fixed surface is 1-Lipschitz, so the largest sampled directed distance
plus the maximum such coverage radius bounds the continuous directed distance.
The returned bound uses the larger of the two directions. It guarantees a
bound for the represented flat triangles, not for an unsampled smooth source.

Nearest points are computed on triangle interiors and edges. A bounding-box
hierarchy prunes target triangles, and queries use bounded point batches and
small hierarchy leaves rather than allocating all point/triangle pairs.
"""

import numpy as np

MAX_TRIANGLES = 1_000_000
MAX_SAMPLES = 2_000_000
POINT_BATCH = 128
LEAF_TRIANGLES = 8


def _mesh(vertices, faces, name):
    try:
        v = np.asarray(vertices)
        f = np.asarray(faces)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must contain numeric vertices and faces') from exc
    if v.dtype.kind not in 'fiu' or v.ndim != 2 or v.shape[1] != 3 or not len(v):
        raise ValueError(f'{name} vertices must be a nonempty numeric Nx3 array')
    if v.dtype.kind in 'iu' and (np.any(np.abs(v.astype(object)) > 2**53)):
        raise ValueError(f'{name} integer coordinates exceed float64 precision')
    v = v.astype(np.float64)
    if not np.all(np.isfinite(v)) or np.any(np.abs(v) > 1e100):
        raise ValueError(f'{name} vertices must be bounded finite values')
    if f.ndim != 2 or f.shape[1] != 3 or not len(f) or len(f) > MAX_TRIANGLES:
        raise ValueError(f'{name} faces must be a nonempty Nx3 triangle array')
    if f.dtype.kind not in 'iu' or np.any(f < 0) or np.any(f >= len(v)):
        raise ValueError(f'{name} faces must contain valid integer vertex indices')
    f = f.astype(np.int64, copy=False)
    return v, f, v[f]


def _sample(triangles, spacing):
    lengths = np.stack((np.linalg.norm(triangles[:, 1] - triangles[:, 0], axis=1),
                        np.linalg.norm(triangles[:, 2] - triangles[:, 1], axis=1),
                        np.linalg.norm(triangles[:, 0] - triangles[:, 2], axis=1)), axis=1)
    longest = np.max(lengths, axis=1)
    ratios = longest / spacing
    if not np.all(np.isfinite(ratios)) or np.any(ratios > MAX_SAMPLES):
        raise ValueError('surface sample limit exceeded; increase sample_spacing_m')
    divisions = np.maximum(1, np.ceil(ratios).astype(np.int64))
    total = sum((int(n) + 1) * (int(n) + 2) // 2 for n in divisions)
    if total > MAX_SAMPLES:
        raise ValueError('surface sample limit exceeded; increase sample_spacing_m')
    samples = []
    for tri, n_value in zip(triangles, divisions):
        n = int(n_value)
        ab, ac = tri[1] - tri[0], tri[2] - tri[0]
        for i in range(n + 1):
            for j in range(n + 1 - i):
                samples.append(tri[0] + (i / n) * ab + (j / n) * ac)
    radius = float(np.max(longest / divisions))
    return np.asarray(samples, dtype=np.float64), radius


def _segment_distance_squared(points, start, end):
    edge = end - start
    den = np.sum(edge * edge, axis=-1)
    offset = points - start
    t = np.divide(np.sum(offset * edge, axis=-1), den,
                  out=np.zeros(np.broadcast_shapes(offset.shape[:-1], den.shape)), where=den != 0)
    t = np.clip(t, 0., 1.)
    delta = offset - t[..., None] * edge
    return np.sum(delta * delta, axis=-1)


def _point_triangle_squared(points, triangles):
    """Return P x T squared distances, with P and T caller-bounded."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    norm2 = np.einsum('ti,ti->t', normal, normal)
    # Every point's closest boundary point is on one of these three segments.
    best = np.minimum(_segment_distance_squared(points[:, None, :], a[None, :, :], b[None, :, :]),
                      np.minimum(_segment_distance_squared(points[:, None, :], b[None, :, :], c[None, :, :]),
                                 _segment_distance_squared(points[:, None, :], c[None, :, :], a[None, :, :])))
    nondegenerate = norm2 > 0
    if np.any(nondegenerate):
        idx = np.flatnonzero(nondegenerate)
        n = normal[idx]
        rel = points[:, None, :] - a[None, idx, :]
        height = np.einsum('pti,ti->pt', rel, n) / norm2[idx][None, :]
        projected = rel - height[:, :, None] * n[None, :, :]
        v0, v1, v2 = ab[idx], ac[idx], projected
        d00 = np.einsum('ti,ti->t', v0, v0)
        d01 = np.einsum('ti,ti->t', v0, v1)
        d11 = np.einsum('ti,ti->t', v1, v1)
        d20 = np.einsum('pti,ti->pt', v2, v0)
        d21 = np.einsum('pti,ti->pt', v2, v1)
        den = d00 * d11 - d01 * d01
        u = (d11[None, :] * d20 - d01[None, :] * d21) / den[None, :]
        v = (d00[None, :] * d21 - d01[None, :] * d20) / den[None, :]
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        plane2 = height * height * norm2[idx][None, :]
        best[:, idx] = np.where(inside, plane2, best[:, idx])
    return best


class _BVH:
    def __init__(self, triangles):
        self.triangles = triangles
        self.nodes = []
        self._build(np.arange(len(triangles), dtype=np.int64))

    def _build(self, indices):
        tri = self.triangles[indices]
        low, high = tri.min(axis=(0, 1)), tri.max(axis=(0, 1))
        node_index = len(self.nodes)
        self.nodes.append(None)
        if len(indices) <= LEAF_TRIANGLES:
            self.nodes[node_index] = (low, high, indices, -1, -1)
        else:
            centers = tri.mean(axis=1)
            axis = int(np.argmax(np.ptp(centers, axis=0)))
            order = np.argsort(centers[:, axis], kind='mergesort')
            mid = len(order) // 2
            left = self._build(indices[order[:mid]])
            right = self._build(indices[order[mid:]])
            self.nodes[node_index] = (low, high, None, left, right)
        return node_index

    @staticmethod
    def _box_distance2(points, low, high):
        delta = np.maximum(np.maximum(low - points, points - high), 0.)
        return np.einsum('pi,pi->p', delta, delta)

    def distances(self, points):
        out = np.full(len(points), np.inf)
        # Iterate roots per batch. Each leaf evaluates at most 128 x 8 pairs.
        for start in range(0, len(points), POINT_BATCH):
            batch = points[start:start + POINT_BATCH]
            best = np.full(len(batch), np.inf)
            stack = [0]
            while stack:
                idx = stack.pop()
                low, high, faces, left, right = self.nodes[idx]
                mask = self._box_distance2(batch, low, high) < best
                if not np.any(mask):
                    continue
                if faces is None:
                    # Nearer child first improves pruning; stable left tie.
                    dl = self._box_distance2(batch, *self.nodes[left][:2])
                    dr = self._box_distance2(batch, *self.nodes[right][:2])
                    if float(np.min(dl)) <= float(np.min(dr)):
                        stack.extend((right, left))
                    else:
                        stack.extend((left, right))
                    continue
                active = np.flatnonzero(mask)
                d2 = _point_triangle_squared(batch[active], self.triangles[faces])
                best[active] = np.minimum(best[active], np.min(d2, axis=1))
            out[start:start + len(batch)] = np.sqrt(best)
        return out


def compare_surfaces(vertices_a, faces_a, vertices_b, faces_b, *, sample_spacing_m=0.01):
    """Compare two triangle surfaces in meters with deterministic samples.

    Returns sampled maximum distances in each direction, their overall maximum,
    the sample coverage radius, and the conservative continuous-surface bound.
    Input face order does not affect these scalar measurements.
    """
    if isinstance(sample_spacing_m, (bool, np.bool_)) or not isinstance(sample_spacing_m, (int, float, np.number)):
        raise ValueError('sample_spacing_m must be a positive finite number')
    spacing = float(sample_spacing_m)
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('sample_spacing_m must be a positive finite number')
    _, _, tri_a = _mesh(vertices_a, faces_a, 'surface_a')
    _, _, tri_b = _mesh(vertices_b, faces_b, 'surface_b')
    points_a, radius_a = _sample(tri_a, spacing)
    points_b, radius_b = _sample(tri_b, spacing)
    dist_a = _BVH(tri_b).distances(points_a)
    dist_b = _BVH(tri_a).distances(points_b)
    a_max, b_max = float(np.max(dist_a)), float(np.max(dist_b))
    radius = max(radius_a, radius_b)
    maximum = max(a_max, b_max)
    return {'a_to_b_sample_max_m': a_max, 'b_to_a_sample_max_m': b_max,
            'max_error_m': maximum, 'coverage_radius_m': radius,
            'conservative_bound_m': maximum + radius}
