"""Static vertex clearance for fitted geometry in the body's coordinate space.

Bodies must be closed, consistently outward-oriented triangle meshes. Clearance
is measured to triangle surfaces and inside is determined by solid-angle winding.
The operation preserves topology; it does not prove face/face nonintersection,
update normals or account for deformation, animation, or morph targets.
"""
from collections import defaultdict
from copy import deepcopy
import math

import numpy as np


def _face_components(faces):
    """Group faces by shared edges, preserving input order for distance ties."""
    edges = defaultdict(list)
    for index, face in enumerate(faces):
        for a, b in zip(face, np.roll(face, -1)):
            edges[tuple(sorted((int(a), int(b))))].append((index, a < b))

    neighbors = [[] for _ in faces]
    for uses in edges.values():
        if len(uses) != 2 or uses[0][1] == uses[1][1]:
            raise ValueError('Body must be closed and consistently oriented')
        (i, _), (j, _) = uses
        neighbors[i].append(j)
        neighbors[j].append(i)

    seen = set()
    for start in range(len(faces)):
        if start in seen:
            continue
        component = [start]
        seen.add(start)
        for i in component:
            for j in neighbors[i]:
                if j not in seen:
                    seen.add(j)
                    component.append(j)
        yield sorted(component)


def _body_triangles(body):
    chunks = []
    for mesh in body.meshes:
        v = np.asarray(mesh.positions, dtype=float)
        f = np.asarray(mesh.triangles)
        if (v.ndim != 2 or v.shape[1:] != (3,) or not np.isfinite(v).all()
                or f.ndim != 2 or f.shape[1:] != (3,) or not len(f)
                or not np.issubdtype(f.dtype, np.integer) or (f < 0).any()
                or (f >= len(v)).any()):
            raise ValueError('Invalid body mesh')
        for component in _face_components(f):
            tri = v[f[component]]
            cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            if np.any(np.linalg.norm(cross, axis=1) == 0):
                raise ValueError('Degenerate body triangle')
            # Translation to a local origin makes the volume test less cancellation-prone.
            local = tri - tri[0, 0]
            volume6 = np.einsum('ij,ij->i', local[:, 0], np.cross(local[:, 1], local[:, 2])).sum()
            if not np.isfinite(volume6) or volume6 <= 0:
                raise ValueError('Body must have outward orientation and positive volume')
            chunks.append(tri)
    if not chunks:
        raise ValueError('Body is empty')
    return chunks


def _query(point, triangles):
    """Return unsigned distance, closest point, outward face normal and winding."""
    best = math.inf
    closest = normal = None
    angle = 0.0
    # Bound intermediate arrays independently of mesh size.
    for start in range(0, len(triangles), 2048):
        tri = triangles[start:start + 2048]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, ac = b - a, c - a
        n = np.cross(ab, ac)
        n2 = np.einsum('ij,ij->i', n, n)
        proj = point - n * (np.einsum('ij,ij->i', point - a, n) / n2)[:, None]
        ap = proj - a
        # Cross products avoid cancellation in the Gram determinant for thin faces.
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            u = np.einsum('ij,ij->i', np.cross(ap, ac), n) / n2
            v = np.einsum('ij,ij->i', np.cross(ab, ap), n) / n2
        candidates = [proj]
        for x, y in ((a, b), (b, c), (c, a)):
            edge = y - x
            t = np.clip(np.einsum('ij,ij->i', point - x, edge) /
                        np.einsum('ij,ij->i', edge, edge), 0, 1)
            candidates.append(x + t[:, None] * edge)
        distances = np.stack([np.sum((p - point)**2, axis=1) for p in candidates])
        distances[0, (~np.isfinite(u)) | (~np.isfinite(v)) |
                  (u < 0) | (v < 0) | (u + v > 1)] = np.inf
        choice, idx = np.unravel_index(np.argmin(distances), distances.shape)
        if distances[choice, idx] < best:
            best = float(distances[choice, idx])
            closest = candidates[choice][idx].copy()
            normal = n[idx] / math.sqrt(n2[idx])
        x, y, z = a-point, b-point, c-point
        lx, ly, lz = (np.linalg.norm(w, axis=1) for w in (x, y, z))
        numer = np.einsum('ij,ij->i', x, np.cross(y, z))
        denom_angle = (lx*ly*lz + np.einsum('ij,ij->i', x, y)*lz +
                       np.einsum('ij,ij->i', y, z)*lx + np.einsum('ij,ij->i', z, x)*ly)
        angle += float(np.sum(2 * np.arctan2(numer, denom_angle)))
    distance = math.sqrt(best)
    inside = abs(angle) > 2 * math.pi and distance > 1e-12
    return distance, closest, normal, inside


def _query_bodies(point, bodies):
    """Return the most restrictive signed clearance among all closed body components."""
    queries = (_query(point, triangles) for triangles in bodies)
    return min(queries, key=lambda q: -q[0] if q[3] else q[0])


def correct_clearance(fitted, body, fit_padding_m, *, max_iterations=8):
    """Return (copied Geometry, report) with per-vertex clearance corrections.

    A one-ring, distance-weighted falloff softens the transition around corrected
    vertices. A final recheck reports mesh IDs, vertex indices and signed distances
    that remain below padding (tolerance 1e-4 m). Inputs are never modified.
    """
    if (isinstance(fit_padding_m, bool) or not isinstance(fit_padding_m, (int, float))
            or not math.isfinite(fit_padding_m) or fit_padding_m < 0):
        raise ValueError('Padding must be a nonnegative finite number')
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 0:
        raise ValueError('max_iterations must be a nonnegative integer')
    triangles = _body_triangles(body)
    result = deepcopy(fitted)
    unresolved = []
    for mesh in result.meshes:
        points = np.asarray(mesh.positions, dtype=float).copy()
        faces = np.asarray(mesh.triangles)
        if (points.ndim != 2 or points.shape[1:] != (3,) or not np.isfinite(points).all()
                or faces.ndim != 2 or faces.shape[1:] != (3,)
                or not np.issubdtype(faces.dtype, np.integer)
                or (faces < 0).any() or (faces >= len(points)).any()):
            raise ValueError('Invalid fitted mesh')
        neighbors = [set() for _ in points]
        for face in faces:
            for i in face:
                neighbors[int(i)].update(int(j) for j in face if j != i)
        for iteration in range(max_iterations):
            queries = [_query_bodies(p, triangles) for p in points]
            offsets = np.zeros_like(points)
            offenders = []
            for i, (distance, closest, normal, inside) in enumerate(queries):
                signed = -distance if inside else distance
                if signed < fit_padding_m - 1e-9:
                    direction = ((closest - points[i]) if inside else (points[i] - closest))
                    direction = direction / distance if distance > 1e-12 else normal
                    offsets[i] = direction * (fit_padding_m - signed + 1e-9)
                    offenders.append(i)
            if not offenders:
                break
            if iteration == 0 and fit_padding_m > 0:
                for i in offenders:
                    for j in neighbors[i]:
                        distance, _, _, inside = queries[j]
                        if inside or distance <= fit_padding_m:
                            continue
                        t = max(0., 1. - (distance - fit_padding_m) / (2 * fit_padding_m))
                        weight = t*t*(3 - 2*t) * .5
                        candidate = offsets[i] * weight
                        if np.linalg.norm(candidate) > np.linalg.norm(offsets[j]):
                            offsets[j] = candidate
            points += offsets
        mesh.positions = points
        for i, p in enumerate(points):
            distance, _, _, inside = _query_bodies(p, triangles)
            signed = -distance if inside else distance
            if inside or signed < fit_padding_m - 1e-4:
                unresolved.append({'mesh': mesh.id, 'vertex': i, 'clearance_m': signed})
    return result, {'unresolved': unresolved}
