"""Carve a sampled Catmull-Rom corridor into a copy of a Scene3D heightfield.

Coordinates, widths and elevations are in meters. The returned ribbon has
three vertices per cross-section (left, center, right), sampled on the edited
triangular heightfield. Its UV U spans the width and V is distance in meters.
The bank is a smoothstep at grid vertices; the resulting terrain is piecewise
linear, as with all Heightfield meshes.
"""
import copy
import math

import numpy as np

from scene3d_geometry import Mesh, numeric_array, positive
from scene3d_graph import require
from scene3d_terrain import Heightfield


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
    for i in range(len(p)-1):
        a, b = p[i], p[i+1]
        prev, nxt = p[max(0, i-1)], p[min(len(p)-1, i+2)]
        # Adjacent control spans also bound the endpoint tangents.
        length_bound = np.linalg.norm(b-a) + (np.linalg.norm(b-prev) + np.linalg.norm(nxt-a))/2
        require(length_bound <= step * (10000 - len(samples)), 'Path sampling budget exceeded.')
        subdivisions = max(1, math.ceil(length_bound / step))
        require(len(samples) + subdivisions <= 10000, 'Path sampling budget exceeded.')
        # Evaluate relative to a so a constant axis stays exact at the bed edge.
        delta = b - a
        start_tangent = (b - prev) / 2
        end_tangent = (nxt - a) / 2
        quadratic = 3*delta - 2*start_tangent - end_tangent
        cubic = start_tangent + end_tangent - 2*delta
        for j in range(subdivisions):
            t = j/subdivisions
            samples.append(a + t*(start_tangent + t*(quadratic + t*cubic)))
    samples.append(p[-1])
    path = np.asarray(samples)
    segments = np.diff(path, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    require((lengths > 1e-9).all(), 'Path collapses at a sampled span.')
    half = width/2
    require((np.abs(path[:, 0]) + half <= terrain.width/2).all()
            and (np.abs(path[:, 1]) + half <= terrain.depth/2).all(), 'Path exceeds terrain bounds.')

    # Match Heightfield.mesh() rounding for vertices exactly on the bed edge.
    n = terrain.resolution
    indices = np.arange(n, dtype=float)
    xs = indices * terrain.width / (n - 1) - terrain.width / 2
    zs = indices * terrain.depth / (n - 1) - terrain.depth / 2
    gx, gz = np.meshgrid(xs, zs)
    distance = np.full(gx.shape, np.inf)
    for a, d, length in zip(path[:-1], segments, lengths):
        t = np.clip(((gx-a[0])*d[0] + (gz-a[1])*d[1]) / length**2, 0, 1)
        distance = np.minimum(distance, np.hypot(gx-a[0]-t*d[0], gz-a[1]-t*d[1]))
    # Spline sampling and projection can shift an exact edge by a few ulps.
    # Use the same boundary for coverage and the start of the bank blend.
    edge_tol = 8 * math.ulp(max(half, np.abs(p).max()))
    distance[np.abs(distance - half) <= edge_tol] = half
    require((distance <= half).any(),
            'Path bed misses all grid vertices. Increase terrain resolution or path width.')
    blend = np.clip((distance-half)/falloff, 0, 1)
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
