"""Bounded, offline pre-drape meshing of simple sewing panels.

Input must already pass cloth_pattern_contracts.validate_contract. Anchors are
row-major affine 4x4 matrices keyed by role; a null role uses the model origin.
"""
from __future__ import annotations

import math

from cloth_pattern_contracts import place_point, _cylinder_span, _inside, _rotate
from cloth_pattern_seams import sample_boundaries

MAX_VERTICES = 2000


def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def _cross_3d(points):
    u = [points[1][i]-points[0][i] for i in range(3)]
    v = [points[2][i]-points[0][i] for i in range(3)]
    return math.hypot(u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])


def _chord(a, b, radius):
    """Return the local cylinder chord and its arc length uncertainty."""
    dx, error = _cylinder_span(a[0], b[0], radius)
    angle = dx / radius
    return (radius * math.sin(angle), b[1] - a[1],
            -2 * radius * math.sin(angle / 2) ** 2), error


def _cylinder_cross(a, b, c, radius):
    # Each edge must be measured directly to account for endpoint rounding.
    return min(_cross_3d([(0, 0, 0), _chord(u, v, radius)[0], _chord(u, w, radius)[0]])
               for u, v, w in ((a, b, c), (b, c, a), (c, a, b)))


def _placed_edge(placement, a, b):
    # Form differences before either translation can perturb a projection.
    radius = placement['cylinder_radius_m']
    if radius is None:
        error = 0.
        edge = (b[0] - a[0], b[1] - a[1], 0.)
    else:
        (x, y, z), span_error = _chord(a, b, radius)
        arc, phase_error = _cylinder_span(placement['pattern_origin_m'][0], a[0], radius)
        angle = arc / radius
        # A phase error rotates the horizontal chord by phase_error / radius.
        error = span_error + math.hypot(x, z) * phase_error / radius
        sine, cosine = math.sin(angle), math.cos(angle)
        edge = (x * cosine + z * sine, y, z * cosine - x * sine)
    rotation = placement['rotation']
    if any(rotation[:3]):
        # Rotation itself may cancel a component before projection.
        error += 8 * math.ulp(math.hypot(*edge))
    return _rotate(rotation, edge), error


def _has_rank_two_or_more(matrix):
    # Normalize each nonzero row so the rank test is independent of units.
    rows = []
    for row in matrix[:3]:
        scale = max(map(abs, row[:3]))
        if scale:
            direction = tuple(x / scale for x in row[:3])
            if any(_cross_3d(((0, 0, 0), other, direction)) > 8 * math.ulp(1.) for other in rows):
                return True
            rows.append(direction)
    return False


def _project_edge(matrix, edge, error):
    products = [tuple(x * y for x, y in zip(row, edge)) for row in matrix[:3]]
    projected = tuple(map(sum, products))
    # Cancellation can make the result much smaller than the terms being added.
    magnitude = math.hypot(*(sum(map(abs, row)) for row in products))
    bound = 8 * math.ulp(magnitude)
    if error:
        bound += error * math.hypot(*(x for row in matrix[:3] for x in row[:3]))
    return projected, bound


def _triangulate(points, boundary, target, budget):
    # Ear clipping preserves every sampled boundary edge, including collinear ones.
    ring = list(boundary)
    triangles = []
    eps = 1e-12
    while len(ring) > 3:
        for j, b in enumerate(ring):
            a, c = ring[j-1], ring[(j+1) % len(ring)]
            if _cross(points[a], points[b], points[c]) <= eps:
                continue
            if any(_cross(points[a], points[b], points[k]) >= -eps and
                   _cross(points[b], points[c], points[k]) >= -eps and
                   _cross(points[c], points[a], points[k]) >= -eps
                   for k in ring if k not in (a, b, c)):
                continue
            triangles.append((a, b, c))
            ring.pop(j)
            break
        else:
            raise ValueError('cannot triangulate outline')
    triangles.append(tuple(ring))
    outline = [points[i] for i in boundary]
    lowx, highx = min(p[0] for p in outline), max(p[0] for p in outline)
    lowy, highy = min(p[1] for p in outline), max(p[1] for p in outline)
    dy = target * math.sqrt(3) / 2
    nx, ny = math.ceil((highx-lowx)/target), math.ceil((highy-lowy)/dy)
    if nx * ny + len(points) > budget:
        raise ValueError('mesh vertex limit exceeded')
    for row in range(ny):
        y = lowy + (row + .5) * dy
        for col in range(nx):
            x = lowx + (col + (.5 if row % 2 == 0 else 1.0)) * target
            p = (x, y)
            if not _inside(p, outline):
                continue
            # Avoid near-boundary lattice points that would create needless slivers.
            if any(_distance(p, outline[i-1], outline[i]) < target * .3 for i in range(len(outline))):
                continue
            for idx, (a, b, c) in enumerate(triangles):
                sides = [_cross(points[a], points[b], p), _cross(points[b], points[c], p),
                         _cross(points[c], points[a], p)]
                if min(sides) > eps:
                    q = len(points)
                    points.append(p)
                    triangles[idx:idx+1] = [(a,b,q), (b,c,q), (c,a,q)]
                    break
    _improve(points, triangles, set(tuple(sorted((boundary[i-1], boundary[i]))) for i in range(len(boundary))))
    return triangles


def _distance(p, a, b):
    x, y = b[0]-a[0], b[1]-a[1]
    t = max(0., min(1., ((p[0]-a[0])*x+(p[1]-a[1])*y)/(x*x+y*y)))
    return math.hypot(p[0]-a[0]-t*x, p[1]-a[1]-t*y)


def _angle(a, b, c):
    u, v = (a[0]-b[0], a[1]-b[1]), (c[0]-b[0], c[1]-b[1])
    return math.atan2(abs(u[0]*v[1]-u[1]*v[0]), u[0]*v[0]+u[1]*v[1])


def _improve(points, triangles, constrained):
    # Flip an unconstrained diagonal only if the convex quadrilateral's worst
    # angle improves. Restart after each flip to keep the adjacency current.
    for _ in range(len(triangles) * 8):
        edges = {}
        for i, tri in enumerate(triangles):
            for j in range(3):
                a, b, c = tri[j], tri[(j+1)%3], tri[(j+2)%3]
                edges.setdefault(tuple(sorted((a,b))), []).append((i,a,b,c))
        for edge, adjacent in edges.items():
            if edge in constrained or len(adjacent) != 2:
                continue
            (i,a,b,c), (j,_,_,d) = adjacent
            if _cross(points[c], points[d], points[b]) <= 1e-12 or _cross(points[d], points[c], points[a]) <= 1e-12:
                continue
            old = min(_angle(points[x], points[y], points[z]) for t in (triangles[i], triangles[j])
                      for x,y,z in ((t[0],t[1],t[2]), (t[1],t[2],t[0]), (t[2],t[0],t[1])))
            newtris = ((c,d,b), (d,c,a))
            new = min(_angle(points[x], points[y], points[z]) for t in newtris
                      for x,y,z in ((t[0],t[1],t[2]), (t[1],t[2],t[0]), (t[2],t[0],t[1])))
            if new > old + 1e-10:
                triangles[i], triangles[j] = newtris
                break
        else:
            return


def mesh_pattern(pattern, *, anchors=None, max_vertices=MAX_VERTICES):
    """Mesh a validated pattern. Return global vertex arrays, panel ranges and stitch pairs.

    Cutouts, internal darts and tacks are not yet supported. A finite vertex
    limit bounds both boundary sampling and the prospective interior lattice.
    """
    if type(max_vertices) is not int or not 3 <= max_vertices <= MAX_VERTICES:
        raise ValueError('invalid mesh vertex limit')
    for panel in pattern['panels']:
        for name in ('cutouts', 'darts'):
            if panel[name]:
                raise ValueError(name + ' are not supported by the mesher')
    if pattern['tacks']:
        raise ValueError('tacks are not supported by the mesher')
    anchors = {} if anchors is None else anchors
    samples = sample_boundaries(pattern, max_samples=max_vertices)
    boxes = []
    for p in pattern['panels']:
        pts = p['contour_m']
        boxes.append((min(x for x,y in pts), min(y for x,y in pts),
                      max(x for x,y in pts), max(y for x,y in pts)))
    widths = [x1-x0 for x0,y0,x1,y1 in boxes]
    height = max(y1-y0 for x0,y0,x1,y1 in boxes)
    gap = max(sum(widths), height) * .01
    scale = 1 / max(sum(widths) + gap * (len(widths)-1), height)
    result = dict(positions=[], pattern_coordinates=[], texcoord_0=[], panels={}, stitch_pairs=[])
    cursor = 0.
    for p, (x0,y0,x1,y1), width in zip(pattern['panels'], boxes, widths):
        name = p['id']
        sampled = samples['panels'][name]
        pts = list(sampled['vertices'])
        offset = len(result['positions'])
        triangles = _triangulate(pts, sampled['contours'][0]['indices'], p['triangle_target_edge_m'], max_vertices-offset)
        role = p['placement']['anchor_role']
        if role is None:
            matrix = ((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1))
        else:
            if role not in anchors:
                raise ValueError('missing anchor transform')
            matrix = anchors[role]
            if (len(matrix) != 4 or any(len(row) != 4 for row in matrix) or
                any(not math.isfinite(v) for row in matrix for v in row) or
                list(matrix[3]) != [0,0,0,1]):
                raise ValueError('invalid anchor transform')
            if not _has_rank_two_or_more(matrix):
                raise ValueError('collapsed placed triangle; anchor rank below two')
        radius = p['placement']['cylinder_radius_m']
        wrapped = [place_point(p['placement'], point) for point in pts]
        for a, b, c in triangles:
            cross = _cross_3d([wrapped[i] for i in (a, b, c)])
            threshold = abs(_cross(pts[a], pts[b], pts[c])) * 1e-12
            if (not math.isfinite(cross) or cross <= threshold or
                    (radius is not None and _cylinder_cross(pts[a], pts[b], pts[c], radius) <= threshold)):
                raise ValueError('collapsed placed triangle; refine the mesh or change placement')
        for point, xyz in zip(pts, wrapped):
            result['positions'].append(tuple(sum(matrix[i][j]*xyz[j] for j in range(3)) + matrix[i][3] for i in range(3)))
            result['pattern_coordinates'].append(point)
            result['texcoord_0'].append(((cursor + point[0]-x0)*scale, (point[1]-y0)*scale))
        for a, b, c in triangles:
            xyz = [result['positions'][offset+i] for i in (a, b, c)]
            cross = _cross_3d(xyz)
            flat_edge = max(math.dist(pts[i], pts[j]) for i, j in ((a,b), (b,c), (c,a)))
            (u, du), (v, dv) = [_project_edge(matrix, *_placed_edge(p['placement'], pts[a], pts[k]))
                                for k in (b, c)]
            # Bound the change in |u x v| when each edge is uncertain.
            area_error = du * math.hypot(*v) + dv * math.hypot(*u) + du * dv
            linear_points = [(0, 0, 0), u, v]
            linear_scale = max(math.dist(linear_points[i], linear_points[j])
                               for i, j in ((0, 1), (1, 2), (2, 0))) / flat_edge
            linear_cross = _cross_3d(linear_points)
            placed_edge = max(math.dist(xyz[i], xyz[j]) for i, j in ((0,1), (1,2), (2,0)))
            placed_scale = placed_edge / flat_edge
            threshold = abs(_cross(pts[a], pts[b], pts[c])) * 1e-12
            if (not all(map(math.isfinite, (linear_cross, cross, area_error))) or
                    linear_cross <= max(area_error, threshold * linear_scale * linear_scale) or
                    cross <= max(area_error, threshold * placed_scale * placed_scale)):
                raise ValueError('collapsed placed triangle; refine the mesh or change placement')
        result['panels'][name] = dict(offset=offset, count=len(pts),
                                      triangles=[tuple(offset+i for i in t) for t in triangles],
                                      grain_angle_deg=p['grain_angle_deg'])
        cursor += width + gap
    for group in samples['stitches']:
        for (a, ia), (b, ib), rest in group['pairs']:
            result['stitch_pairs'].append((result['panels'][a]['offset']+ia, result['panels'][b]['offset']+ib, rest))
    return result
