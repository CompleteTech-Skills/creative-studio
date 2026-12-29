"""Bounded pure-Python triangulation of planar glyph contours.

triangulate_rings accepts unordered, unclosed rings and returns (vertices,
triangles, boundaries). Vertices retain input order; boundaries correspond to
input rings and are CCW for filled contours and CW for holes. Containment
uses even-odd fill, including islands inside holes. Coordinates are finite
numbers within +/-10000 and at most 256 vertices are accepted in total.
Touching or crossing rings and repeated or collinear corners are rejected.
Triangles are CCW and indices refer directly to the returned vertices.
"""
from fractions import Fraction
import math

MAX_POINTS = 256
MAX_COORDINATE = 10000

_POLYGON_EPS = 1e-10


def _turn_products(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]), (b[1]-a[1])*(c[0]-a[0])


def _turn(a, b, c):
    left, right = _turn_products(a,b,c)
    return left-right


def _area_comparison_is_clear(area2, product_sum, minimum):
    # Bound rounding in the coordinate differences, products and sum using
    # the magnitude before cancellation, including across a ring's fan.
    error = 8 * math.ulp(product_sum)
    magnitude = abs(area2)
    return magnitude > error and (minimum == 0 or abs(magnitude-minimum) > error)


def _oriented_area2(a, b, c, *, minimum=0):
    """Signed double area for geometric predicates on float or exact rational coordinates."""
    left, right = _turn_products(a,b,c)
    area2 = left-right
    if isinstance(area2, Fraction) or _area_comparison_is_clear(area2, abs(left)+abs(right), minimum):
        return area2
    return _turn(tuple(map(Fraction, a)), tuple(map(Fraction, b)), tuple(map(Fraction, c)))


def _edges(ring):
    return zip(ring, ring[1:]+ring[:1])


def _within_segment_bounds(a, b, point):
    return all(min(x,y) <= z <= max(x,y) for x,y,z in zip(a,b,point))


def _intersects(a, b, c, d):
    if any(max(x,y) < min(z,w) or max(z,w) < min(x,y) for x,y,z,w in zip(a,b,c,d)):
        return False
    abc, abd = _oriented_area2(a,b,c), _oriented_area2(a,b,d)
    cda, cdb = _oriented_area2(c,d,a), _oriented_area2(c,d,b)
    return (((abc < 0 < abd or abd < 0 < abc) and (cda < 0 < cdb or cdb < 0 < cda))
            or (abc == 0 and _within_segment_bounds(a,b,c))
            or (abd == 0 and _within_segment_bounds(a,b,d))
            or (cda == 0 and _within_segment_bounds(c,d,a))
            or (cdb == 0 and _within_segment_bounds(c,d,b)))


def _contains(ring, point):
    # Boundaries are already disjoint. Half-open crossings count vertices once.
    z = point[1]
    # On an upward edge a point left of the edge has the crossing to its right.
    return sum((a[1] > z) != (b[1] > z)
               and ((_oriented_area2(a,b,point) > 0) == (b[1] > a[1]))
               for a,b in _edges(ring)) % 2 == 1


def _containers(rings):
    """Return enclosing ring indices for each disjoint contour in input order."""
    return [
        [j for j, other in enumerate(rings) if i != j and _contains(other, ring[0])]
        for i, ring in enumerate(rings)
    ]


def _signed_area2(ring):
    products = [_turn_products(ring[0],a,b) for a,b in _edges(ring)]
    area2 = math.fsum(left-right for left,right in products)
    product_sum = math.fsum(abs(left)+abs(right) for left,right in products)
    if _area_comparison_is_clear(area2, product_sum, _POLYGON_EPS):
        return area2
    exact = [tuple(map(Fraction, point)) for point in ring]
    return sum(_turn(exact[0],a,b) for a,b in _edges(exact))


def _in_sector(before, at, after, target):
    # The interior lies to the left of this oriented boundary. At a duplicated
    # bridge endpoint each occurrence has its own interior sector.
    incoming = _oriented_area2(before,at,target) > 0
    outgoing = _oriented_area2(at,after,target) > 0
    if _oriented_area2(before,at,after) > 0:
        return incoming and outgoing
    return incoming or outgoing


def _bridge_holes(vertices, boundaries):
    # Connect each rightmost hole vertex to a visible vertex of the joined
    # boundary. Duplicate only indices: each seam disappears in the final mesh.
    boundary = boundaries[0].copy()
    edges = [edge for ring in boundaries for edge in _edges(ring)]
    holes = []
    for ring in boundaries[1:]:
        right = max(range(len(ring)), key=lambda i: vertices[ring[i]])
        holes.append(ring[right:] + ring[:right])
    for ring in sorted(holes, key=lambda r: vertices[r[0]], reverse=True):
        tip = ring[0]
        a = vertices[tip]
        candidates = sorted(range(len(boundary)), key=lambda i: math.dist(a, vertices[boundary[i]]))
        for i in candidates:
            end = boundary[i]
            b = vertices[end]
            if not (_in_sector(vertices[ring[-1]],a,vertices[ring[1]],b)
                    and _in_sector(vertices[boundary[i-1]],b,vertices[boundary[(i+1)%len(boundary)]],a)):
                continue
            for u,v in edges:
                if u in (tip,end) or v in (tip,end):
                    # A shared endpoint is valid, an overlapping edge is not.
                    other = vertices[v if u in (tip,end) else u]
                    if _within_segment_bounds(a,b,other) and _oriented_area2(a,b,other) == 0:
                        break
                elif _intersects(a,b,vertices[u],vertices[v]):
                    break
            else:
                boundary[i+1:i+1] = [*ring, tip, end]
                edges.append((tip,end))
                break
        else:
            raise ValueError('Polygon hole cannot be connected without degeneracy.')
    return boundary


def _usable_cap_triangle(a, b, c, minimum):
    # The emitted XZ normal uses ordinary float arithmetic, even when exact
    # orientation distinguishes a turn lost to cancellation in that normal.
    return (_turn(a,b,c) > minimum
            and _oriented_area2(a,b,c,minimum=minimum) > minimum)


def _clip_ears(vertices, boundary, min_ear_area2, edge_tolerance, diagonal_tolerance):
    indices = boundary.copy()
    faces = []
    while len(indices) > 3:
        for k,b in enumerate(indices):
            a, c = indices[k-1], indices[(k+1)%len(indices)]
            pa, pb, pc = vertices[a], vertices[b], vertices[c]
            if not _usable_cap_triangle(pa,pb,pc,min_ear_area2):
                continue
            if any(_oriented_area2(pa,pb,vertices[q],minimum=edge_tolerance) >= -edge_tolerance
                   and _oriented_area2(pb,pc,vertices[q],minimum=edge_tolerance) >= -edge_tolerance
                   and _oriented_area2(pc,pa,vertices[q],minimum=diagonal_tolerance) >= -diagonal_tolerance
                   for q in indices if q not in (a,b,c)):
                continue
            faces.append([a,b,c])
            indices.pop(k)
            break
        else:
            break
    return faces, indices


def _validate_rings(sources):
    """Return normalized rings, signed double areas and enclosing ring indices."""
    if not isinstance(sources, (list, tuple)) or not sources or len(sources) > MAX_POINTS // 3:
        raise ValueError('Expected a bounded nonempty list of rings.')
    if any(not isinstance(r, (list, tuple)) or len(r) < 3 for r in sources):
        raise ValueError('Each ring needs at least three points.')
    if sum(map(len, sources)) > MAX_POINTS:
        raise ValueError('Too many outline points.')
    rings = []
    areas = []
    for source in sources:
        ring = []
        for point in source:
            if (not isinstance(point, (tuple, list)) or len(point) != 2 or
                any(type(x) not in (int, float) or abs(x) > MAX_COORDINATE or
                    not math.isfinite(x) for x in point)):
                raise ValueError('Invalid outline coordinate.')
            ring.append(tuple(map(float, point)))
        edges = list(_edges(ring))
        for i, (a, b) in enumerate(edges):
            if a == b or _oriented_area2(ring[i-1], a, b) == 0:
                raise ValueError('Repeated or collinear outline corner.')
            for j in range(i+2, len(edges)):
                if (i or j != len(edges)-1) and _intersects(a, b, *edges[j]):
                    raise ValueError('Self-intersecting outline.')
        area = _signed_area2(ring)
        if area == 0:
            raise ValueError('Outline has no area.')
        for other in rings:
            if any(_intersects(a, b, c, d) for a, b in edges for c, d in _edges(other)):
                raise ValueError('Outline rings touch or cross.')
        rings.append(ring)
        areas.append(area)
    return rings, areas, _containers(rings)


def triangulate_rings(sources):
    """Triangulate non-touching rings, raising ValueError for invalid outlines."""
    rings, areas, containers = _validate_rings(sources)

    # Disjoint simple rings have a chain of containers. Its deepest member
    # is the parent even when distinct rings round to the same area.
    depths = [len(chain) for chain in containers]
    parents = [max(chain, key=depths.__getitem__, default=None) for chain in containers]
    vertices, boundaries = [], []
    for ring, area, depth in zip(rings, areas, depths):
        indices = list(range(len(vertices), len(vertices) + len(ring)))
        vertices.extend(ring)
        if (area > 0) != (depth % 2 == 0):
            indices.reverse()
        boundaries.append(indices)
    faces = []
    for i, depth in enumerate(depths):
        if depth % 2:
            continue
        component = [boundaries[i]] + [boundaries[j] for j in range(len(rings)) if parents[j] == i]
        boundary = _bridge_holes(vertices, component)
        part, remaining = _clip_ears(vertices, boundary, 0, 0, 0)
        if len(remaining) != 3 or not _usable_cap_triangle(*(vertices[k] for k in remaining), 0):
            raise ValueError('Outline cannot be triangulated without degeneracy.')
        part.append(remaining)
        faces.extend(part)
    return vertices, faces, boundaries
