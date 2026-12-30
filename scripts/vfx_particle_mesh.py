"""Bounded Voronoi fracture of closed, outward-oriented convex triangle meshes.

Only positions and topology are carried into the shards; source mesh attributes
and materials are not transferred. Coordinates and velocity use the caller's
units. This module does not simulate the returned initial velocities.
"""
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import math
from numbers import Number, Real

import numpy as np

from rig_models import Mesh

MAX_SEEDS = 64
MAX_INPUT_FACES = 4096
MAX_INTERMEDIATE_FACES = 8192
MAX_INPUT_VERTICES = 4096
CLIP_TOL = 1e-12
CELL_VOLUME_RTOL = 1e-9


@dataclass(frozen=True)
class DebrisPiece:
    mesh: Mesh
    velocity: np.ndarray


def _impulse_velocities(centroid, seeds, speed):
    for seed in seeds:
        offsets = [Fraction(x) - center for x, center in zip(seed, centroid)]
        scale = max(map(abs, offsets))
        if not scale:
            yield np.zeros(3)
            continue
        # Only the norm needs float ratios. A ratio too small for a float
        # can still give a representable component after applying speed.
        ratios = [x / scale for x in offsets]
        factor = Fraction(speed) / Fraction(math.hypot(*ratios))
        yield np.array([float(x * factor) for x in ratios])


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
        if isinstance(row, memoryview):
            code = row.format.lstrip('@=<>!')
            formats = 'bBhHiIlLqQnN' if indices else 'bBhHiIlLqQnNefdg'
            if row.ndim != 1 or len(code) != 1 or code not in formats:
                raise ValueError('Invalid buffer row.')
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


def _integer_grid(values):
    # Every float denominator is a power of two, so the largest one
    # converts every coordinate to integer units without rounding.
    ratios = [x.as_integer_ratio() for x in values.flat]
    scale = max(d for _, d in ratios)
    points = np.array([n * (scale // d) for n, d in ratios], dtype=object)
    return points.reshape(-1, 3), scale


def _exact_geometry(vertices, triangles, seeds, origin):
    points, scale = _integer_grid(np.vstack((vertices, seeds, origin)))
    offset = points[-1].copy()
    points = points[:-1] - offset
    sites = points[len(vertices):]
    a, b, c = points[triangles].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    for point, normal in zip(a, normals):
        if not any(normal):
            raise ValueError('Mesh contains degenerate faces.')
        if np.any((sites - point) @ normal >= 0):
            raise ValueError('Seeds must be strictly inside the mesh.')
    source = points[:len(vertices)]
    # Paired edges can still wind around the seed more than once.
    if _winding(source, triangles, sites[0]) != 1:
        raise ValueError('Mesh must wind exactly once around an interior seed.')
    # Even a tiny positive distance can span the thickness of a sloping
    # shell. Test the supporting planes with their exact integer normals.
    for point, normal in zip(a, normals):
        if np.any(source @ normal > point @ normal):
            raise ValueError('Mesh must be outward and convex.')
    return source, sites, normals, offset, scale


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
        # A float conversion can discard an imaginary part or round a
        # negative value to zero. Check the original scalar first.
        if (not isinstance(impulse, (Real, Decimal))
                or isinstance(impulse, (bool, np.bool_, np.timedelta64))
                or (isinstance(impulse, Decimal) and not impulse.is_finite())
                or impulse < 0):
            raise ValueError('Expected a nonnegative real impulse.')
        speed = float(impulse)
        _check_triples(mesh.positions, 4, MAX_INPUT_VERTICES)
        _check_triples(mesh.triangles, 4, MAX_INPUT_FACES, indices=True)
        _check_triples(seeds, 1, MAX_SEEDS)
        p = _coordinates(mesh.positions)
        # Keep mixed signed and unsigned integers exact until bounds are checked.
        raw = np.asarray(mesh.triangles, dtype=object)
        s = _coordinates(seeds)
    except (TypeError, ValueError, OverflowError, NotImplementedError) as exc:
        raise ValueError('Invalid mesh, seeds or impulse.') from exc
    if (p.ndim != 2 or p.shape[1:] != (3,) or not 4 <= len(p) <= MAX_INPUT_VERTICES
            or not np.isfinite(p).all() or raw.ndim != 2 or raw.shape[1:] != (3,)
            or not 4 <= len(raw) <= MAX_INPUT_FACES
            or np.any(raw < 0) or np.any(raw >= len(p))):
        raise ValueError('Invalid or oversized mesh.')
    raw = raw.astype(np.intp)
    if (s.ndim != 2 or s.shape[1:] != (3,) or not 1 <= len(s) <= MAX_SEEDS
            or not np.isfinite(s).all() or not math.isfinite(speed)):
        raise ValueError('Invalid seeds or impulse.')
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
    return p, raw, s, speed


def _bisectors(sites, extent):
    planes = [[] for _ in sites]
    for i, seed in enumerate(sites):
        for j in range(i + 1, len(sites)):
            delta = sites[j] - seed
            if not any(delta):
                raise ValueError('Seeds must be distinct.')
            # In integer grid units the nearer half-space is
            # 2 * dot(delta, x) <= dot(delta, site_i + site_j).
            total = seed + sites[j]
            plane = (*(2 * delta), -(delta @ total))
            midpoint = np.asarray(total / (2 * extent), dtype=float)
            planes[i].append((plane, delta, midpoint))
            planes[j].append((tuple(-x for x in plane), -delta, midpoint))
    return planes


def _clip(vertices, faces, plane):
    # Each vertex (x, y, z, w) represents (x, y, z) / w in integer grid units.
    # Exact signs distinguish a redundant cut from a very thin cell, even
    # when its endpoints were created by earlier cuts.
    nx, ny, nz, c = plane
    distances = [nx * x + ny * y + nz * z + c * w for x, y, z, w in vertices]
    if max(distances[v] for face, _ in faces for v in face) <= 0:
        return vertices, faces
    intersections = {}
    out = []

    def intersection(a, b):
        key = tuple(sorted((a, b)))
        if key not in intersections:
            # Opposite signs give positive weights. Reduce the common
            # factor so successive cuts do not multiply denominators.
            da, db = abs(distances[a]), abs(distances[b])
            point = [db * x + da * y for x, y in zip(vertices[a], vertices[b])]
            divisor = math.gcd(*point)
            intersections[key] = len(vertices)
            vertices.append(tuple(x // divisor for x in point))
        return intersections[key]

    for face, normal in faces:
        # Skip faces with no strictly kept vertex; a cut grazing a subdivided
        # edge otherwise leaves collinear zero-distance vertices as a face.
        if not any(distances[v] < 0 for v in face):
            continue
        poly = []
        for a, b in zip(face, face[1:] + face[:1]):
            if distances[a] <= 0:
                poly.append(a)
            if (distances[a] < 0 < distances[b]) or (distances[b] < 0 < distances[a]):
                poly.append(intersection(a, b))
        poly = [v for i, v in enumerate(poly) if v != poly[i-1]]
        if len(poly) >= 3:
            out.append((poly, normal))
    edges = Counter((a, b) for face, _ in out for a, b in zip(face, face[1:] + face[:1]))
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
    out.append((cap, (int(nx), int(ny), int(nz))))
    if len(out) > MAX_INTERMEDIATE_FACES or sum(len(face) for face, _ in out) > MAX_INTERMEDIATE_FACES * 4:
        raise ValueError('Intermediate face limit exceeded.')
    return vertices, out


def _triangulate(face, points, normal, site):
    # Use the common exact integer grid and exact outward face normal
    # throughout so float64 rounding cannot flip a face inward or move
    # a rounded triangle plane across the shard's seed.
    nx, ny, nz = normal
    sx, sy, sz = (int(x) for x in site)
    coords = {v: tuple(int(x) for x in points[v]) for v in face}

    def triangle_area(u, v, w):
        ax, ay, az = coords[u]
        bx, by, bz = coords[v]
        cx, cy, cz = coords[w]
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        crx = uy * vz - uz * vy
        cry = uz * vx - ux * vz
        crz = ux * vy - uy * vx
        area = crx * nx + cry * ny + crz * nz
        if area <= 0 or (sx - ax) * crx + (sy - ay) * cry + (sz - az) * crz >= 0:
            return 0
        return area

    if len(face) == 3:
        if triangle_area(face[0], face[1], face[2]) <= 0:
            raise ValueError('Shard face has no nondegenerate triangulation.')
        return [face]

    # Sum of oriented triangle areas equals the polygon's projected area.
    p0x, p0y, p0z = coords[face[0]]
    total = 0
    for u, v in zip(face, face[1:] + face[:1]):
        ax, ay, az = coords[u]
        bx, by, bz = coords[v]
        ux, uy, uz = ax - p0x, ay - p0y, az - p0z
        vx, vy, vz = bx - ax, by - ay, bz - az
        total += ((uy * vz - uz * vy) * nx + (uz * vx - ux * vz) * ny
                  + (ux * vy - uy * vx) * nz)
    if total <= 0:
        raise ValueError('Shard face has no nondegenerate triangulation.')

    # Fast greedy ear clipping; both the ear and remaining polygon must keep
    # positive area along the exact face normal, with the seed strictly behind.
    work = list(face)
    rem_total = total
    tris = []
    while len(work) > 3:
        best = None
        best_area = 0
        best_score = 0
        n = len(work)
        for idx in range(n):
            u, v, w = work[idx - 1], work[idx], work[(idx + 1) % n]
            area = triangle_area(u, v, w)
            score = min(area, rem_total - area)
            if score <= best_score:
                continue
            if n == 4:
                other = work[(idx + 2) % 4]
                if triangle_area(w, other, u) <= 0:
                    continue
            best = idx
            best_area = area
            best_score = score
        if best is None:
            break
        tris.append([work[best - 1], work[best], work[(best + 1) % n]])
        rem_total -= best_area
        work.pop(best)
    else:
        if triangle_area(work[0], work[1], work[2]) > 0:
            tris.append(work)
            return tris

    # Fallback: try deterministic vertex fans so tiny near-boundary edges can
    # pair with an apex that keeps the seed strictly behind every triangle.
    m = len(face)
    best_fan = None
    best_min = 0
    for pivot in range(m):
        fan = []
        fan_min = None
        u = face[pivot]
        for step in range(1, m - 1):
            v = face[(pivot + step) % m]
            w = face[(pivot + step + 1) % m]
            area = triangle_area(u, v, w)
            if area <= 0:
                fan = None
                break
            fan_min = area if fan_min is None else min(fan_min, area)
            fan.append([u, v, w])
        if fan is not None and fan_min > best_min:
            best_fan = fan
            best_min = fan_min
    if best_fan is not None:
        return best_fan

    # Exact interval DP fallback for polygons with multiple constrained edges.
    if m <= 64:
        area_cache = {}

        def cached_area(i, k, j):
            key = (i, k, j)
            if key not in area_cache:
                area_cache[key] = triangle_area(face[i], face[k], face[j])
            return area_cache[key]

        memo = {}

        def solve(i, j):
            if j - i < 2:
                return 0, None
            state = (i, j)
            if state not in memo:
                best_dp = (0, None)
                for k in range(i + 1, j):
                    area = cached_area(i, k, j)
                    if area <= best_dp[0]:
                        continue
                    score = area
                    if k - i >= 2:
                        left_score, _ = solve(i, k)
                        if left_score <= best_dp[0]:
                            continue
                        score = min(score, left_score)
                    if j - k >= 2:
                        right_score, _ = solve(k, j)
                        if right_score <= best_dp[0]:
                            continue
                        score = min(score, right_score)
                    if score > best_dp[0]:
                        best_dp = (score, k)
                memo[state] = best_dp
            return memo[state]

        if solve(0, m - 1)[0] > 0:
            dp_tris = []

            def emit(i, j):
                if j - i < 2:
                    return
                _, k = memo[(i, j)]
                dp_tris.append([face[i], face[k], face[j]])
                emit(i, k)
                emit(k, j)

            emit(0, m - 1)
            return dp_tris

    raise ValueError('Shard face has no nondegenerate triangulation.')


def _check_plane(points, restored, point, normal, extent, boundary):
    # Coordinates are divided by each axis extent. Transform the normal
    # inversely and measure distances in units of the projected box width.
    projected = normal * extent
    width = sum(abs(projected))
    # Cap the tolerance at CLIP_TOL times the longest world-space span.
    # Bound the ratio before converting either squared length to float.
    width2 = width**2
    limit2 = max(extent)**2 * (normal @ normal)
    tol = CLIP_TOL * math.sqrt(min(width2, limit2) / width2)
    normal = np.asarray(projected / width, dtype=float)
    # A vertex on the boundary must stay there. A one-sided containment
    # check alone would allow rounding to dent the shard inward.
    distance = (restored - point) @ normal
    on_plane = np.abs((points - point) @ normal) <= tol
    if np.any(distance > tol) or np.any(distance[on_plane] < -tol):
        raise ValueError(f'Shard cannot be represented on its {boundary} boundary.')


def _check_volume(points, grid, indices, tri_normals, rounded_grid, site_grid,
                  numerators, denominators):
    # Check the rounded output itself. Dividing every axis by the longest
    # span can underflow both the area and the volume of a slender shard.
    a, b, c = points[indices].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    volume6 = ((a - points[0]) * cross).sum()
    if np.any((cross * tri_normals).sum(axis=1) <= 0) or volume6 <= 0:
        raise ValueError('Shard cannot be represented without collapsed or inverted faces.')
    # Every rounded triangle must keep the shard's seed strictly behind it
    # and the rounded shell must wind once around the seed without self-touching.
    if (np.any(((site_grid - rounded_grid[indices[:, 0]]) * cross).sum(axis=1) >= 0)
            or _winding(rounded_grid, indices, site_grid) != 1):
        raise ValueError('Shard cannot be represented as an outward shell around its seed.')

    # Move the exact vertices to the rounded grid in the same index order
    # on every face. Each move sweeps a tetrahedron from the current triangle
    # to the new vertex. Sum absolute volumes so opposite caps cannot cancel.
    order = np.sort(indices, axis=1)
    coords = numerators[order] * grid
    weights = denominators[order]
    swept = 0.0
    for i in range(3):
        target = points[order[:, i]]
        offsets = coords - target[:, None, :] * weights[:, :, None]
        a, b, c = offsets.transpose(1, 0, 2)
        changes = abs((a * np.cross(b, c)).sum(axis=1))
        totals = volume6 * weights.prod(axis=1)
        # Cap each ratio at one before float conversion to avoid overflow.
        # A single change that large already exceeds the tolerance.
        swept += math.fsum(np.minimum(changes, totals) / totals)
        if swept > CELL_VOLUME_RTOL:
            raise ValueError('Rounding would distort the Voronoi cell volume.')
        coords[:, i] = target
        weights[:, i] = 1


def fracture_convex(mesh, seeds, *, impulse=1.0):
    """Return one deterministic DebrisPiece per distinct strictly interior seed.

    Input must be one welded, closed, consistently outward convex triangle mesh.
    Triangle indices must be integers. Positions and seeds must be real
    numbers exactly representable as floats.
    Seed count, input size and intermediate polygon growth are bounded.
    Velocity points from the input vertex centroid toward the seed and is
    scaled by a nonnegative real impulse that converts to a finite float.
    Boolean impulses are invalid. A seed at the centroid receives zero velocity.
    Invalid input, collapsed faces and shards outside their cells raise
    ValueError. Rounding may sweep out at most CELL_VOLUME_RTOL times the
    volume of each returned shard.
    """
    source, triangles, seeds, speed = _validated(mesh, seeds, impulse)
    # Divide before rounding so even a sum outside float range is safe.
    # Keep the exact centroid for impulses near the clipping origin.
    centroid = [sum(map(Fraction, axis)) / len(source) for axis in source.T]
    origin = np.asarray(centroid, dtype=float)
    points, sites, normals, offset, scale = _exact_geometry(source, triangles, seeds, origin)
    # A span or centroid offset can exceed float range. Take differences
    # on the integer grid and divide there, keeping even the short axes.
    extent = np.ptp(points, axis=0)
    p = np.asarray(points / extent, dtype=float)
    planes = _bisectors(sites, extent)
    velocities = _impulse_velocities(centroid, seeds, speed)
    pieces = []
    for i, velocity in enumerate(velocities):
        vertices = [(*v, 1) for v in points]
        faces = [(list(tri), tuple(int(x) for x in normal))
                 for tri, normal in zip(triangles, normals)]
        for plane, _, _ in planes[i]:
            vertices, faces = _clip(vertices, faces, plane)
        used = sorted({v for face, _ in faces for v in face})
        remap = {old: new for new, old in enumerate(used)}
        # Convert directly from the grid in both frames. Restoring world
        # positions from rounded local coordinates can erase a narrow cut.
        clipped = np.array([vertices[k] for k in used], dtype=object)
        denominators = clipped[:, 3] * scale
        numerators = clipped[:, :3] + clipped[:, 3:] * offset
        result = np.asarray(clipped[:, :3] / (clipped[:, 3:] * extent), dtype=float)
        positions = np.asarray(numerators / denominators[:, None], dtype=float)
        if len(np.unique(positions, axis=0)) != len(positions):
            raise ValueError('Shard cannot be represented with welded vertices.')
        rounded, grid = _integer_grid(positions)
        common = math.lcm(scale, grid)
        rounded_grid = rounded * (common // grid)
        site_grid = (sites[i] + offset) * (common // scale)
        tris = []
        tri_normals = []
        for face, normal in faces:
            face_tris = _triangulate([remap[k] for k in face], rounded_grid, normal, site_grid)
            tris.extend(face_tris)
            tri_normals.extend([normal] * len(face_tris))
        indices = np.asarray(tris, dtype=int)
        tri_normals = np.asarray(tri_normals, dtype=object)
        # Check the actual float coordinates, not just the pre-restoration mesh.
        # A large world-space origin can move a cap into a neighboring cell.
        restored = np.asarray((rounded * scale - offset * grid) / (extent * grid), dtype=float)
        for _, normal, midpoint in planes[i]:
            _check_plane(result, restored, midpoint, normal, extent, 'Voronoi cell')
        for point, normal in zip(p[triangles[:, 0]], normals):
            _check_plane(result, restored, point, normal, extent, 'source mesh')
        _check_volume(rounded, grid, indices, tri_normals, rounded_grid, site_grid,
                      numerators, denominators)
        shard = Mesh(f'debris-{i}', positions, indices)
        pieces.append(DebrisPiece(shard, velocity))
    return pieces
