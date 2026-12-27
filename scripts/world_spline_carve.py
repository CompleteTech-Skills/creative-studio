"""Carve a sampled Catmull-Rom corridor into a copy of a Scene3D heightfield.

Coordinates, widths and elevations are in meters. The returned ribbon has
three vertices per cross-section (left, center, right), sampled on the edited
triangular heightfield. Its UV U spans the width and V is distance in meters.
The bank is a smoothstep at grid vertices; the resulting terrain is piecewise
linear, as with all Heightfield meshes.
"""
import copy
from fractions import Fraction
import math

import numpy as np

from scene3d_geometry import Mesh, numeric_array, positive
from scene3d_graph import require
from scene3d_terrain import Heightfield


def _span(points, i):
    """Evaluate the same Catmull-Rom span with floats or exact fractions."""
    a, b = points[i], points[i+1]
    prev, nxt = points[max(0, i-1)], points[min(len(points)-1, i+2)]
    # Evaluate relative to a so a constant axis stays exact at the bed edge.
    delta = b - a
    start_tangent = (b - prev) / 2
    end_tangent = (nxt - a) / 2
    quadratic = 3*delta - 2*start_tangent - end_tangent
    cubic = start_tangent + end_tangent - 2*delta

    def sample(t):
        return a + t*(start_tangent + t*(quadratic + t*cubic))

    return sample


def _edge_gap(x, z, a, b, half):
    """Resolve an ambiguous projection before rounding the gap to meters."""
    offset = np.array([Fraction(x), Fraction(z)]) - a
    d = b - a
    t = min(1, max(0, (offset @ d) / (d @ d)))
    residual = offset - t*d
    squared = residual @ residual
    # Rationalize distance - half so even a sub-ulp bank gap keeps its sign.
    difference = squared - Fraction(half)**2
    if difference <= 0:
        return 0.
    return float(difference / Fraction(math.hypot(*residual) + half))


def carve(terrain, points, *, width, falloff, elevation=0):
    """Return (edited heightfield, UV ribbon); leave the input unmodified.

    The centerline is a uniform Catmull-Rom spline through XZ control points,
    approximated at half the smaller grid spacing. Each grid vertex blends to
    the constant bed elevation using physical distance to that polyline.
    At least one grid vertex must lie within the bed, including its edge.
    Reject out-of-bounds, collapsed, inverted or over-budget results.
    """
    require(isinstance(terrain, Heightfield), 'Expected a heightfield.')
    width = positive(width, 'path width')
    falloff = positive(falloff, 'bank falloff')
    require(type(elevation) in (int, float) and abs(elevation) <= terrain.elevation_limit
            and math.isfinite(elevation), 'Path elevation exceeds terrain bounds.')
    p = numeric_array(points, 'path')
    require(p.ndim == 2 and p.shape[1] == 2 and 2 <= len(p) <= 256, 'Invalid path.')
    require((np.abs(p[:, 0]) <= terrain.width/2).all()
            and (np.abs(p[:, 1]) <= terrain.depth/2).all(), 'Path exceeds terrain bounds.')
    require((np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9).all(), 'Path has empty spans.')
    step = min(terrain.width, terrain.depth) / (terrain.resolution - 1) / 2
    require(step > 0, 'Path sampling budget exceeded.')
    samples = []
    intervals = []
    for i in range(len(p)-1):
        a, b = p[i], p[i+1]
        prev, nxt = p[max(0, i-1)], p[min(len(p)-1, i+2)]
        # Adjacent control spans also bound the endpoint tangents.
        length_bound = np.linalg.norm(b-a) + (np.linalg.norm(b-prev) + np.linalg.norm(nxt-a))/2
        require(length_bound <= step * (10000 - len(samples)), 'Path sampling budget exceeded.')
        subdivisions = max(1, math.ceil(length_bound / step))
        require(len(samples) + subdivisions <= 10000, 'Path sampling budget exceeded.')
        sample = _span(p, i)
        for j in range(subdivisions):
            samples.append(sample(j/subdivisions))
            intervals.append((i, j, subdivisions))
    samples.append(p[-1])
    path = np.asarray(samples)
    segments = np.diff(path, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    require((lengths > 1e-9).all(), 'Path collapses at a sampled span.')
    half = width/2
    require(half > 0, 'Ribbon half-width collapses to zero.')
    require((np.abs(path[:, 0]) + half <= terrain.width/2).all()
            and (np.abs(path[:, 1]) + half <= terrain.depth/2).all(), 'Path exceeds terrain bounds.')

    # Match Heightfield.mesh() rounding for vertices exactly on the bed edge.
    n = terrain.resolution
    indices = np.arange(n, dtype=float)
    xs = indices * terrain.width / (n - 1) - terrain.width / 2
    zs = indices * terrain.depth / (n - 1) - terrain.depth / 2
    gx, gz = np.meshgrid(xs, zs)
    gap = np.full(gx.shape, np.inf)
    exact_points = np.array([[Fraction(v) for v in point] for point in p])
    # Coordinate scale only selects projections to recheck. It must never
    # extend the bed across a narrow bank perpendicular to a long span.
    uncertainty = 32 * math.ulp(max(half, np.abs(p).max()))
    for (i, j, count), a, d, length in zip(intervals, path[:-1], segments, lengths):
        t = np.clip(((gx-a[0])*d[0] + (gz-a[1])*d[1]) / length**2, 0, 1)
        candidate = np.hypot(gx-a[0]-t*d[0], gz-a[1]-t*d[1]) - half
        rows, cols = np.nonzero(np.abs(candidate) <= uncertainty)
        if rows.size:
            # Recompute both samples too, since the cubic itself can round outward.
            sample = _span(exact_points, i)
            start, end = sample(Fraction(j, count)), sample(Fraction(j+1, count))
            for row, col in zip(rows, cols):
                candidate[row, col] = _edge_gap(xs[col], zs[row], start, end, half)
        gap = np.minimum(gap, candidate)
    require((gap <= 0).any(),
            'Path bed misses all grid vertices. Increase terrain resolution or path width.')
    blend = np.clip(gap/falloff, 0, 1)
    blend = blend*blend*(3-2*blend)
    result = copy.copy(terrain)
    blended = elevation*(1-blend) + terrain.heights*blend
    # Rounding can push the weighted sum past either endpoint, even on flat ground.
    result.heights = np.clip(blended, np.minimum(terrain.heights, elevation),
                            np.maximum(terrain.heights, elevation))
    result.mesh()  # Check triangle slopes.

    tangents = np.empty_like(path)
    tangents[0], tangents[-1] = segments[0], segments[-1]
    tangents[1:-1] = path[2:] - path[:-2]
    norms = np.linalg.norm(tangents, axis=1)
    require((norms > 1e-9).all(), 'Path has a collapsed tangent.')
    side = np.column_stack((-tangents[:, 1], tangents[:, 0])) / norms[:, None]
    vertices, uv, faces = [], [], []
    distances = np.concatenate(([0.], np.cumsum(lengths)))
    for point, normal, distance_along in zip(path, side, distances):
        for across in (1, 0, -1):
            x, z = point + across*half*normal
            require(-terrain.width/2 <= x <= terrain.width/2 and -terrain.depth/2 <= z <= terrain.depth/2,
                    'Ribbon exceeds terrain bounds.')
            vertices.append([float(x), result.sample(float(x), float(z))['height'], float(z)])
            uv.append([(1-across)/2, float(distance_along)])
    for i in range(len(path)-1):
        for j in range(2):
            a = 3*i+j
            faces.extend([[a, a+3, a+1], [a+1, a+3, a+4]])
    v = np.asarray(vertices)
    f = np.asarray(faces)
    normals = np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]])
    require((normals[:, 1] > 0).all(), 'Ribbon folds or has inverted triangles.')
    return result, Mesh(vertices, faces, uv).validate()
