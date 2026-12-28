"""Bounded Voronoi fracture of closed, outward-oriented convex triangle meshes.

Only positions and topology are carried into the shards; source mesh attributes
and materials are not transferred. Coordinates and velocity use the caller's
units. This module does not simulate the returned initial velocities.
"""
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Number

import numpy as np

from rig_models import Mesh

MAX_SEEDS = 64
MAX_INPUT_FACES = 4096
MAX_INTERMEDIATE_FACES = 8192
MAX_INPUT_VERTICES = 4096
CLIP_TOL = 1e-12


@dataclass(frozen=True)
class DebrisPiece:
    mesh: Mesh
    velocity: np.ndarray


def _impulse_directions(vertices, seeds):
    # Sum seed-minus-vertex offsets exactly as n * seed - sum(vertices).
    # Even one rounding error at the centroid can become a full-speed impulse.
    totals = [sum(map(Fraction, axis)) for axis in vertices.T]
    for seed in seeds:
        offsets = [len(vertices) * Fraction(x) - total for x, total in zip(seed, totals)]
        scale = max(map(abs, offsets))
        if not scale:
            yield np.zeros(3)
            continue
        # Scale before conversion to keep extreme offsets in float range.
        direction = np.array([float(x / scale) for x in offsets])
        yield direction / math.hypot(*direction)


def _check_triples(values, minimum, maximum, *, indices=False):
    # A single string can set the item width for every index in a sequence.
    # Boxing a broadcast string array as coordinates can also copy each item.
    kinds = 'iu' if indices else 'iuf'

    def valid_scalar(value):
        if isinstance(value, np.generic):
            return value.dtype.kind in kinds
        return isinstance(value, int if indices else Number) and not isinstance(value, (bool, complex))

    if isinstance(values, (np.ndarray, memoryview)):
        if values.ndim != 2 or values.shape[1] != 3 or not minimum <= len(values) <= maximum:
            raise ValueError('Invalid or oversized array.')
        if isinstance(values, memoryview):
            # Inspect the scalar buffer format without materializing the view.
            code = values.format.lstrip('@=<>!')
            formats = 'bBhHiIlLqQnN' if indices else 'bBhHiIlLqQnNefdg'
            if len(code) != 1 or code not in formats:
                raise ValueError('Invalid buffer format.')
        elif not indices and values.dtype.kind == 'O':
            if not all(map(valid_scalar, values.flat)):
                raise ValueError('Expected numeric coordinates.')
        elif values.dtype.kind not in kinds:
            raise ValueError('Invalid array dtype.')
        return
    if not isinstance(values, Sequence) or not minimum <= len(values) <= maximum:
        raise ValueError('Invalid or oversized sequence.')
    for row in values:
        if (not isinstance(row, (Sequence, np.ndarray)) or len(row) != 3
                or not all(map(valid_scalar, row))):
            raise ValueError('Expected rows of three numeric scalars.')


def _coordinates(values):
    # Preserve the original scalars even in mixed lists, where dtype
    # inference could round them before we can check the conversion.
    original = np.asarray(values, dtype=object)
    result = original.astype(float)
    for value, converted in zip(original.flat, result.flat):
        # NumPy can promote both sides of an integer comparison to float.
        if isinstance(value, np.integer):
            value = int(value)
        if value != float(converted):
            raise ValueError('Coordinate loses precision.')
    return result


def _check_interior(vertices, triangles, seeds):
    # All binary float denominators are powers of two. In units of the
    # smallest fraction we can test the sign of each plane distance exactly,
    # even when a seed is one float away from a sloping face.
    ratios = [x.as_integer_ratio() for x in np.vstack((vertices, seeds)).flat]
    scale = max(d for _, d in ratios)
    points = np.array([n * (scale // d) for n, d in ratios], dtype=object).reshape(-1, 3)
    sites = points[len(vertices):]
    a, b, c = points[triangles].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    for point, normal in zip(a, normals):
        if np.any((sites - point) @ normal >= 0):
            raise ValueError('Seeds must be strictly inside the mesh.')
    # Paired edges can still wind around the seed more than once.
    if _winding(points[:len(vertices)], triangles, sites[0]) != 1:
        raise ValueError('Mesh must wind exactly once around an interior seed.')


def _winding(vertices, triangles, seed):
    # The seed is behind every outward face. A +X ray therefore exits
    # through exactly the counterclockwise YZ triangles covering the seed.
    projected = vertices[:, 1:] - seed[1:]

    def left(a, b):
        ay, az = projected[a]
        by, bz = projected[b]
        cross = ay * bz - az * by
        if cross:
            return cross > 0
        # Break exact edge and vertex ties as if the ray were offset by
        # (epsilon, epsilon**2) in YZ. Opposite edges get opposite signs.
        return az > bz or (az == bz and ay < by)

    return sum(left(a, b) and left(b, c) and left(c, a) for a, b, c in triangles)


def _validated(mesh, seeds, impulse):
    if not isinstance(mesh, Mesh):
        raise ValueError('Expected a Mesh.')
    try:
        _check_triples(mesh.positions, 4, MAX_INPUT_VERTICES)
        _check_triples(mesh.triangles, 4, MAX_INPUT_FACES, indices=True)
        _check_triples(seeds, 1, MAX_SEEDS)
        p = _coordinates(mesh.positions)
        # Keep mixed signed and unsigned integers exact until bounds are checked.
        raw = np.asarray(mesh.triangles, dtype=object)
        s = _coordinates(seeds)
        speed = float(impulse)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Invalid mesh, seeds or impulse.') from exc
    if (p.ndim != 2 or p.shape[1:] != (3,) or not 4 <= len(p) <= MAX_INPUT_VERTICES
            or not np.isfinite(p).all() or raw.ndim != 2 or raw.shape[1:] != (3,)
            or not 4 <= len(raw) <= MAX_INPUT_FACES
            or np.any(raw < 0) or np.any(raw >= len(p))):
        raise ValueError('Invalid or oversized mesh.')
    raw = raw.astype(np.intp)
    if (s.ndim != 2 or s.shape[1:] != (3,) or not 1 <= len(s) <= MAX_SEEDS
            or not np.isfinite(s).all() or isinstance(impulse, bool)
            or not math.isfinite(speed) or speed < 0):
        raise ValueError('Invalid seeds or impulse.')
    span = float(np.max(np.ptp(p, axis=0)))
    if not math.isfinite(span) or span <= 0:
        raise ValueError('Mesh has no finite extent.')
    # Work relative to a nearby origin to keep plane tests stable after translation.
    try:
        origin = np.array([math.fsum(axis) / len(p) for axis in p.T])
    except OverflowError as exc:
        raise ValueError('Centroid sum exceeds numerical range.') from exc
    world_vertices = p
    p = (p - origin) / span
    world_seeds = s
    s = (world_seeds - origin) / span
    if not np.isfinite(p).all() or not np.isfinite(s).all():
        raise ValueError('Coordinates exceed numerical range.')
    tol = 1e-9
    if len(np.unique(p, axis=0)) != len(p):
        raise ValueError('Mesh must use welded vertices.')
    if len(np.unique(raw)) != len(p):
        raise ValueError('Mesh contains unused vertices.')
    owners = {(a, b): i for i, tri in enumerate(raw) for a, b in zip(tri, np.roll(tri, -1))}
    if len(owners) != 3 * len(raw) or any((b, a) not in owners for a, b in owners):
        raise ValueError('Mesh must be closed and consistently oriented.')
    seen = {0}
    pending = [0]
    while pending:
        tri = raw[pending.pop()]
        for a, b in zip(tri, np.roll(tri, -1)):
            neighbor = owners[b, a]
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    if len(seen) != len(raw):
        raise ValueError('Mesh must be a single connected shell.')
    faces = p[raw]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= tol * tol):
        raise ValueError('Mesh contains degenerate faces.')
    normals /= lengths[:, None]
    for point, normal in zip(faces[:, 0], normals):
        if np.max((p - point) @ normal) > tol:
            raise ValueError('Mesh must be outward and convex.')
    _check_interior(world_vertices, raw, world_seeds)
    # Normalize the world-space difference by its own scale. Dividing by
    # the mesh span first can erase a nonzero separation by underflow.
    planes = [[] for _ in s]
    for i, seed in enumerate(s):
        for j in range(i + 1, len(s)):
            delta = world_seeds[j] - world_seeds[i]
            scale = np.max(np.abs(delta))
            if scale == 0:
                raise ValueError('Seeds must be distinct.')
            delta /= scale
            normal = delta / math.hypot(*delta)
            midpoint = (seed + s[j]) / 2
            planes[i].append((normal, midpoint))
            planes[j].append((-normal, midpoint))
    directions = _impulse_directions(world_vertices, world_seeds)
    return p, raw, directions, speed, origin, span, normals, planes


def _clip(vertices, faces, normal, midpoint, extent):
    # Bound roundoff from earlier intersections and the signed distance
    # along the cut normal. A long perpendicular axis contributes nothing.
    roundoff = 16 * np.finfo(float).eps * (extent @ np.abs(normal))
    distances = [float(np.dot(v - midpoint, normal)) for v in vertices]
    distances = [0.0 if abs(d) <= roundoff else d for d in distances]
    if max(distances[v] for face in faces for v in face) <= 0:
        return vertices, faces
    intersections = {}
    out = []

    def intersection(a, b):
        if distances[a] == 0: return a
        if distances[b] == 0: return b
        key = tuple(sorted((a, b)))
        if key not in intersections:
            t = distances[a] / (distances[a] - distances[b])
            intersections[key] = len(vertices)
            vertices.append(vertices[a] + t * (vertices[b] - vertices[a]))
            distances.append(0.0)
        return intersections[key]

    for face in faces:
        poly = []
        for a, b in zip(face, face[1:] + face[:1]):
            if distances[a] <= 0:
                poly.append(a)
            if (distances[a] < 0 < distances[b]) or (distances[b] < 0 < distances[a]):
                poly.append(intersection(a, b))
        poly = [v for i, v in enumerate(poly) if v != poly[i-1]]
        if len(poly) >= 3:
            out.append(poly)
    edges = Counter((a, b) for face in out for a, b in zip(face, face[1:] + face[:1]))
    boundary = [(b, a) for (a, b), count in edges.items() if edges[(b, a)] == 0 for _ in range(count)]
    if not boundary:
        raise ValueError('Clip produced an invalid or empty shard.')
    successors = dict(boundary)
    if len(successors) != len(boundary):
        raise ValueError('Clip produced a non-manifold cap.')
    start = min(successors)
    cap = [start]
    while True:
        nxt = successors.get(cap[-1])
        if nxt == start:
            break
        if nxt is None or nxt in cap:
            raise ValueError('Clip produced an open cap.')
        cap.append(nxt)
    if len(cap) != len(boundary) or len(cap) < 3:
        raise ValueError('Clip produced multiple or degenerate caps.')
    out.append(cap)
    if len(out) > MAX_INTERMEDIATE_FACES or sum(map(len, out)) > MAX_INTERMEDIATE_FACES * 4:
        raise ValueError('Intermediate face limit exceeded.')
    return vertices, out


def _triangulate(face, points):
    # A fixed fan can collapse along a subdivided cap edge. Clip convex
    # ears, favoring cuts with substantial area on both sides of the chord
    # so the remaining polygon cannot be just a chain of collinear points.
    while len(face) > 3:
        polygon = points[face]
        edges = np.roll(polygon, -1, axis=0) - polygon
        turns = np.cross(np.roll(edges, 1, axis=0), edges)
        normal = np.cross(polygon - polygon[0], edges).sum(axis=0)
        areas = turns @ normal
        i = int(np.argmax(np.minimum(areas, normal @ normal - areas)))
        yield [face[i-1], face[i], face[(i+1) % len(face)]]
        face.pop(i)
    yield face


def _check_plane(points, restored, point, normal, extent, boundary):
    # A vertex on the boundary must stay there. A one-sided containment
    # check alone would allow rounding to dent the shard inward.
    tol = CLIP_TOL * min(1.0, extent @ np.abs(normal))
    distance = (restored - point) @ normal
    on_plane = np.abs((points - point) @ normal) <= tol
    if np.any(distance > tol) or np.any(distance[on_plane] < -tol):
        raise ValueError(f'Shard cannot be represented on its {boundary} boundary.')


def fracture_convex(mesh, seeds, *, impulse=1.0):
    """Return one deterministic DebrisPiece per distinct strictly interior seed.

    Input must be one welded, closed, consistently outward convex triangle mesh.
    Triangle indices must be integers. Positions and seeds must be real
    numbers exactly representable as floats.
    Seed count, input size and intermediate polygon growth are bounded. Velocity
    points from the input vertex centroid toward the seed, scaled by impulse;
    a seed at that centroid receives zero velocity. Invalid input or shards that
    cannot be represented inside their cells without collapsed faces raise ValueError.
    """
    p, triangles, directions, speed, origin, span, normals, planes = _validated(mesh, seeds, impulse)
    extent = np.ptp(p, axis=0)
    pieces = []
    for i, direction in enumerate(directions):
        vertices = [v.copy() for v in p]
        faces = [list(tri) for tri in triangles]
        for normal, midpoint in planes[i]:
            vertices, faces = _clip(vertices, faces, normal, midpoint, extent)
        used = sorted({v for face in faces for v in face})
        remap = {old: new for new, old in enumerate(used)}
        result = np.asarray([vertices[k] for k in used])
        tris = []
        for face in faces:
            tris.extend(_triangulate([remap[k] for k in face], result))
        velocity = direction * speed
        positions = result * span + origin
        indices = np.asarray(tris, dtype=int)
        # Check the actual float coordinates, not just the pre-restoration mesh.
        # A large world-space origin can move a cap into a neighboring cell.
        restored = (positions - origin) / span
        for normal, midpoint in planes[i]:
            _check_plane(result, restored, midpoint, normal, extent, 'Voronoi cell')
        for point, normal in zip(p[triangles[:, 0]], normals):
            _check_plane(result, restored, point, normal, extent, 'source mesh')
        # Test the actual returned coordinates in a local, scaled frame. Large
        # translations can round distinct vertices to the same float.
        local = (positions - positions[0]) / span
        triangles_local = local[indices]
        cross = np.cross(triangles_local[:, 1] - triangles_local[:, 0],
                         triangles_local[:, 2] - triangles_local[:, 0])
        volume6 = np.einsum('ij,ij->i', triangles_local[:, 0], cross).sum()
        if (not np.isfinite(local).all() or np.any(np.all(cross == 0, axis=1))
                or not np.isfinite(volume6) or volume6 <= 0):
            raise ValueError('Shard cannot be represented without collapsed faces or volume.')
        shard = Mesh(f'debris-{i}', positions, indices)
        pieces.append(DebrisPiece(shard, velocity))
    return pieces
