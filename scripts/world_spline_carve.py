"""Carve a smooth road, footpath or stream bed into a Scene3D heightfield.

One centripetal Catmull-Rom centerline drives both results: a new heightfield whose
ground blends onto the path elevation, and a UV-mapped ribbon mesh lying on that bed.
The ribbon is cut along the terrain's own triangles, so its clearance is the same
everywhere and it can neither float nor clip. Meters, right-handed Y-up.
"""
from bisect import bisect_right
from copy import copy
from dataclasses import dataclass
import math

import numpy as np

from animation3d_math import hermite
from scene3d_geometry import MAX_TRIANGLES, Mesh, numeric_array, positive
from scene3d_graph import require
from scene3d_terrain import Heightfield

MAX_POINTS = 256
MAX_SECTIONS = 4096
SAMPLES_PER_SECTION = 4  # The banks follow the curve more finely than the ribbon's outline.
MAX_LIFT = 0.001


@dataclass
class Carving:
    """Carved copy of the terrain, its ribbon, and the centerline they share."""
    terrain: Heightfield
    ribbon: Mesh
    centerline: list          # [x, y, z] samples of the designed spline
    length_m: float           # horizontal centerline length
    profile_error_m: float    # largest gap between carved ground and designed spline


def _centerline(controls, step):
    """Sample position and horizontal direction; every control point starts a ribbon section."""
    ends = [2*controls[0]-controls[1], 2*controls[-1]-controls[-2]]
    p = np.vstack([ends[0], controls, ends[1]])
    # Centripetal knots: uneven control spacing makes no loops or cusps inside a span.
    knots = np.sqrt(np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1))
    slopes = np.diff(p, axis=0)/knots[:, None]
    tangents = (slopes[:-1]*knots[1:, None]+slopes[1:]*knots[:-1, None])/(knots[:-1]+knots[1:])[:, None]
    samples, directions = [controls[0]], [tangents[0]]
    for a, b, out, into, duration in zip(controls, controls[1:], tangents, tangents[1:], knots[1:-1]):
        # The control polygon of the span is an upper bound on its length.
        bound = sum(np.linalg.norm(v[[0, 2]]) for v in
                    (out*duration/3, b-a-(out+into)*duration/3, into*duration/3))
        pieces = SAMPLES_PER_SECTION*math.ceil(bound/step)
        require(len(samples)+pieces <= SAMPLES_PER_SECTION*MAX_SECTIONS+1,
                'Path is too long for its width; carve it in shorter parts.', 'SCENE3D_LAYOUT')
        for t in np.arange(1, pieces)/pieces:
            samples.append(hermite(a, b, out, into, t, duration))
            directions.append((6*t*t-6*t)*(a-b)/duration+(3*t*t-4*t+1)*out+(3*t*t-2*t)*into)
        samples.append(b)
        directions.append(into)
    direction = np.array(directions)[:, [0, 2]]
    speed = np.linalg.norm(direction, axis=1)
    require((speed > 1e-9).all(), 'Path reverses on itself.', 'SCENE3D_LAYOUT')
    return np.array(samples), direction/speed[:, None]


def _reach(plan, direction):
    """Largest corridor radius at which every nearest path point is still unique.

    Federer's reach covers tight bends and distant stretches that come close at once:
    the least |q-p|^2 / (2 * distance of q from the tangent at p) over all pairs p, q.
    """
    last, reach = len(plan)-1, math.inf
    for start in range(0, last+1, 256):
        rows = np.arange(start, min(start+256, last+1))
        delta = plan[None]-plan[rows, None]
        squared = np.einsum('ijk,ijk->ij', delta, delta)
        along = np.einsum('ijk,ik->ij', delta, direction[rows])
        distance = np.abs(delta[..., 0]*direction[rows, 1, None]-delta[..., 1]*direction[rows, 0, None])
        # The path has only one side at each of its two ends.
        beyond = ((rows[:, None] == 0) & (along < 0)) | ((rows[:, None] == last) & (along > 0))
        distance = np.where(beyond, np.sqrt(squared), distance)
        squared[np.arange(len(rows)), rows] = np.inf
        reach = min(reach, float((squared/(2*np.maximum(distance, 1e-300))).min()))
    return reach


def _carved_heights(terrain, axis_x, axis_z, samples, half_width, falloff):
    """Blend each grid sample by its distance to the nearest centerline point."""
    reach = half_width+falloff
    nearest = np.full(terrain.heights.shape, np.inf)
    target = np.zeros_like(nearest)
    last = len(samples)-2
    for i, (a, b) in enumerate(zip(samples, samples[1:])):
        x0, x1 = np.searchsorted(axis_x, [min(a[0], b[0])-reach, max(a[0], b[0])+reach])
        z0, z1 = np.searchsorted(axis_z, [min(a[2], b[2])-reach, max(a[2], b[2])+reach])
        window = np.s_[z0:z1, x0:x1]
        grid_x, grid_z = np.meshgrid(axis_x[x0:x1], axis_z[z0:z1])
        dx, dz = b[0]-a[0], b[2]-a[2]
        t = ((grid_x-a[0])*dx+(grid_z-a[2])*dz)/(dx*dx+dz*dz)
        clipped = np.clip(t, 0, 1)
        distance = np.hypot(grid_x-a[0]-clipped*dx, grid_z-a[2]-clipped*dz)
        # Past either end the grade carries on, or the bank would crease there.
        t = np.clip(t, -np.inf if i == 0 else 0, np.inf if i == last else 1)
        closer = distance < nearest[window]
        nearest[window][closer] = distance[closer]
        target[window][closer] = (a[1]+(b[1]-a[1])*t)[closer]
    inside = nearest < reach
    s = np.clip((nearest[inside]-half_width)/falloff, 0, 1)
    heights = terrain.heights.copy()
    heights[inside] = target[inside]+(heights[inside]-target[inside])*s*s*(3-2*s)
    return heights


def _cut(polygon, sides, tolerance):
    """Split a convex polygon by signed distances to a line; both halves share the cut."""
    below, above = [], []
    for i, (p, s) in enumerate(zip(polygon, sides)):
        q, r = polygon[(i+1) % len(polygon)], sides[(i+1) % len(polygon)]
        if s <= tolerance:
            below.append(p)
        if s >= -tolerance:
            above.append(p)
        if min(s, r) < -tolerance and max(s, r) > tolerance:
            # Always interpolate from the lower side, so neighbors get identical points.
            a, b, start, end = (p, q, s, r) if s < r else (q, p, r, s)
            shared = tuple(u+(v-u)*start/(start-end) for u, v in zip(a, b))
            below.append(shared)
            above.append(shared)
    return below, above


def _bands(polygon, axis, lines, tolerance):
    """Yield (band, piece) between consecutive grid lines; pieces off the grid are dropped."""
    band = bisect_right(lines, min(p[axis] for p in polygon)+tolerance)-1
    while band+1 < len(lines) and max(p[axis] for p in polygon) > lines[band+1]+tolerance:
        line = lines[band+1]
        piece, polygon = _cut(polygon, [p[axis]-line for p in polygon], tolerance)
        if band >= 0:
            yield band, piece
        band += 1
    if 0 <= band < len(lines)-1:
        yield band, polygon


def _ribbon(terrain, axis_x, axis_z, samples, direction, half_width, lift):
    """Overlay the flat strip on the terrain triangles and drape every resulting corner."""
    lines_x, lines_z = axis_x.tolist(), axis_z.tolist()
    dx, dz = terrain.width/(terrain.resolution-1), terrain.depth/(terrain.resolution-1)
    tolerance, diagonal = 1e-7*min(dx, dz), math.hypot(dx, dz)
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(samples[:, [0, 2]], axis=0), axis=1))]
    right = np.column_stack([-direction[:, 1], direction[:, 0]])
    # Three columns, so that the centerline itself is an edge of the ribbon.
    strip = [[(float(x+side*half_width*rx), float(z+side*half_width*rz), (side+1)/2, float(s/(2*half_width)))
              for side in (-1, 0, 1)] for (x, _, z), (rx, rz), s in zip(samples, right, lengths)]
    vertices, texcoords, triangles, index = [], [], [], {}

    def corner(point):
        key = point[:2]
        if key not in index:
            x, z = min(max(key[0], lines_x[0]), lines_x[-1]), min(max(key[1], lines_z[0]), lines_z[-1])
            index[key] = len(vertices)
            vertices.append([x, terrain.sample(x, z)['height']+lift, z])
            texcoords.append(list(point[2:]))
        return index[key]

    for near, far in zip(strip, strip[1:]):
        for left in (0, 1):
            a, b, c, d = near[left], near[left+1], far[left+1], far[left]
            for face in ([a, b, c], [a, c, d]):
                for ix, column in _bands(face, 0, lines_x, tolerance):
                    for iz, cell in _bands(column, 1, lines_z, tolerance):
                        sides = [((p[0]-lines_x[ix+1])*dz+(p[1]-lines_z[iz])*dx)/diagonal for p in cell]
                        halves = _cut(cell, sides, tolerance) if min(sides) < -tolerance and max(sides) > tolerance else (cell,)
                        for piece in halves:
                            for p, q in zip(piece[1:], piece[2:]):
                                o = piece[0]
                                area = (p[1]-o[1])*(q[0]-o[0])-(p[0]-o[0])*(q[1]-o[1])
                                # Mesh refuses smaller faces; leaving one out opens a gap of microns.
                                if abs(area) > 2e-12:
                                    require(area > 0, 'Ribbon folds over itself.', 'SCENE3D_LAYOUT')
                                    require(len(triangles) < MAX_TRIANGLES,
                                            'Ribbon needs too many triangles; carve it in shorter parts.',
                                            'SCENE3D_LAYOUT')
                                    triangles.append([corner(o), corner(p), corner(q)])
    require(triangles, 'Ribbon covers no terrain.', 'SCENE3D_LAYOUT')
    return Mesh(vertices, triangles, texcoords).validate()


def carve(terrain, points, half_width, falloff, *, elevations=None, lift=0.0005):
    """Carve one path and return a Carving; the given terrain is left unchanged.

    points are [x, z] control points. elevations gives one path height per point and
    defaults to the ground there. The bed is level across for half_width, then blends
    into the ground over falloff. lift is the ribbon's clearance, at most 1 mm.
    """
    require(isinstance(terrain, Heightfield), 'Carving needs a Heightfield.')
    half_width, falloff = positive(half_width, 'half width'), positive(falloff, 'falloff')
    require(positive(lift, 'lift') <= MAX_LIFT, 'Lift must be at most 0.001 meters.')
    p = numeric_array(points, 'path')
    require(p.ndim == 2 and p.shape[1] == 2 and 2 <= len(p) <= MAX_POINTS, 'Path needs 2 to 256 [x, z] points.')
    limits = np.array([terrain.width/2, terrain.depth/2])
    require((np.abs(p) <= limits).all(), 'Path exceeds terrain.')
    require((np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6).all(), 'Path has empty spans.')
    if elevations is None:
        y = np.array([terrain.sample(*point)['height'] for point in p.tolist()])
    else:
        y = numeric_array(elevations, 'path elevations')
        require(y.shape == (len(p),), 'Path needs one elevation per point.')
        require((np.abs(y) <= terrain.elevation_limit).all(), 'Path exceeds the terrain elevation bound.')
    # A bed at least one cell diagonal wide keeps every triangle under the centerline inside it.
    n = terrain.resolution
    diagonal = math.hypot(terrain.width/(n-1), terrain.depth/(n-1))
    require(min(half_width, falloff) >= diagonal*(1-1e-9),
            'Half width and falloff must each span a terrain cell diagonal; raise the terrain resolution.',
            'SCENE3D_LAYOUT')

    samples, direction = _centerline(np.column_stack([p[:, 0], y, p[:, 1]]), (half_width+falloff)/8)
    # Rounding can put a path along the terrain's edge outside by the last bit.
    inside = np.clip(samples[:, [0, 2]], -limits, limits)
    require((np.abs(samples[:, [0, 2]]-inside) <= 1e-9*limits).all(),
            'Path curves outside the terrain between its points.', 'SCENE3D_LAYOUT')
    samples[:, [0, 2]] = inside
    sections = np.s_[::SAMPLES_PER_SECTION]
    reach = _reach(samples[sections][:, [0, 2]], direction[sections])
    require(half_width+falloff <= reach*(1+1e-6),
            'Path bends or returns too close to itself; keep half width plus falloff below about '
            f'{.95*reach:.3g} meters here.', 'SCENE3D_LAYOUT')

    # The same expressions as Heightfield.mesh, so grid lines agree to the last bit.
    axis_x = np.arange(n)*terrain.width/(n-1)-terrain.width/2
    axis_z = np.arange(n)*terrain.depth/(n-1)-terrain.depth/2
    carved = copy(terrain)
    carved.heights = _carved_heights(terrain, axis_x, axis_z, samples, half_width, falloff)
    require((np.abs(carved.heights) <= terrain.elevation_limit).all(), 'Carved terrain exceeds its elevation bound.')
    carved.mesh()  # Refuses a carving steeper than the terrain's own slope limit.
    ribbon = _ribbon(carved, axis_x, axis_z, samples[sections], direction[sections], half_width, lift)
    error = max(abs(carved.sample(x, z)['height']-height) for x, height, z in samples.tolist())
    length = float(np.linalg.norm(np.diff(samples[:, [0, 2]], axis=0), axis=1).sum())
    return Carving(carved, ribbon, samples.tolist(), length, error)
