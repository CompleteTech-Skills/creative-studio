"""Deterministic bottom-left placement of already compensated simple outlines.

``nest`` accepts parts as {"id": str, "polygon": [(x, y), ...]}, sheet
width and height, rotations in degrees, and an optional edge margin. Polygons
must be finite, simple, non-degenerate outer rings without holes. Rotation is
about the input origin, followed by the reported translation. Sheet indices
are zero based. Touching boundaries are allowed. This finite candidate heuristic
is deterministic, but does not promise globally optimal packing. Coordinates,
sheet dimensions, margins and rotations must be exactly representable as floats.
Lossy conversion raises ValueError.
"""
import heapq
import itertools
import math
from fractions import Fraction

_EPS = 1e-9


def _geometry_float(value):
    converted = float(value)
    if math.isfinite(converted) and Fraction(value) != Fraction(converted):
        raise ValueError('geometry conversion loses precision')
    return converted


def _determinant(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _orientation(a, b, p):
    """Return a determinant with a reliable sign for the input floats."""
    if p == a or p == b:
        return 0
    u = (b[0]-a[0]) * (p[1]-a[1])
    v = (b[1]-a[1]) * (p[0]-a[0])
    if abs(u-v) > 8 * math.ulp(max(abs(u), abs(v))):
        return u-v
    return _determinant(*(tuple(map(Fraction, point)) for point in (a, b, p)))


def _area(poly):
    # Keep the exact area: float conversion can underflow for tiny polygons,
    # and determinants can cancel in a concave ring.
    points = [tuple(map(Fraction, point)) for point in poly]
    twice = sum(_determinant(points[0], a, b) for a, b in zip(points[1:], points[2:]))
    return twice / 2


def _bounds(poly):
    return (min(p[0] for p in poly), min(p[1] for p in poly),
            max(p[0] for p in poly), max(p[1] for p in poly))


def _between(a, b, p):
    return (min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and
            min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))


def _segments_intersect(a, b, c, d):
    ab_c, ab_d = _orientation(a, b, c), _orientation(a, b, d)
    cd_a, cd_b = _orientation(c, d, a), _orientation(c, d, b)
    if ((ab_c > 0 > ab_d or ab_d > 0 > ab_c) and
            (cd_a > 0 > cd_b or cd_b > 0 > cd_a)):
        return True
    return ((ab_c == 0 and _between(a, b, c)) or (ab_d == 0 and _between(a, b, d)) or
            (cd_a == 0 and _between(c, d, a)) or (cd_b == 0 and _between(c, d, b)))


def _prepare(points):
    try:
        poly = [(_geometry_float(x), _geometry_float(y)) for x, y in points]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('polygon must contain coordinate pairs without precision loss') from exc
    if len(poly) > 1 and poly[0] == poly[-1]:
        poly.pop()
    if not 3 <= len(poly) <= 256 or any(not math.isfinite(v) for p in poly for v in p):
        raise ValueError('polygon must have 3 to 256 finite vertices')
    n = len(poly)
    for i in range(n):
        if poly[i] == poly[(i+1) % n]:
            raise ValueError('zero-length edge')
        for j in range(i+1, n):
            if j == i+1 or (i == 0 and j == n-1):
                continue
            if _segments_intersect(poly[i], poly[(i+1)%n], poly[j], poly[(j+1)%n]):
                raise ValueError('polygon must be simple')
    area = _area(poly)
    if area == 0:
        raise ValueError('polygon has zero area')
    if area < 0:
        poly.reverse()
    return poly


def _simplify(points):
    poly = list(points)
    # Remove redundant collinear vertices before ear clipping.
    changed = True
    while changed and len(poly) > 3:
        changed = False
        for i in range(len(poly)):
            a, b, c = poly[i-1], poly[i], poly[(i+1)%len(poly)]
            if _between(a, c, b) and _orientation(a, c, b) == 0:
                del poly[i]
                changed = True
                break
    return poly


def _triangles(poly):
    vertices = list(poly)
    result = []
    while len(vertices) > 3:
        for i, b in enumerate(vertices):
            a, c = vertices[i-1], vertices[(i+1) % len(vertices)]
            if _orientation(a, b, c) <= 0:
                continue
            if any(_orientation(a, b, p) >= 0 and
                   _orientation(b, c, p) >= 0 and
                   _orientation(c, a, p) >= 0 for j, p in enumerate(vertices)
                   if j not in (i-1 if i else len(vertices)-1, i, (i+1)%len(vertices))):
                continue
            result.append((a, b, c))
            del vertices[i]
            break
        else:
            raise ValueError('polygon cannot be triangulated')
    result.append(tuple(vertices))
    return result


def _edges(poly):
    for (x, y), (u, v) in zip(poly, poly[1:]+poly[:1]):
        yield u-x, v-y


def _valid_placement(outline, area, expected_edges):
    # Translation can shear the part even when its area is unchanged.
    for actual, expected in zip(_edges(outline), expected_edges):
        # Scale both components together, even when one is close to zero.
        tolerance = _EPS * max(map(abs, expected))
        if not all(math.isclose(a, e, rel_tol=0, abs_tol=tolerance)
                   for a, e in zip(actual, expected)):
            return False
    # Rounding can merge vertices, cross edges or change the part's area.
    try:
        return (abs(_area(outline) - area) <= Fraction(_EPS) * abs(area) and
                _prepare(outline) == outline)
    except (ValueError, OverflowError):
        return False


def _triangles_overlap(a, b):
    # For CCW triangles a separating edge has no opposing vertex strictly
    # to its left. A distance allowance here would open gaps at internal edges.
    for tri, other in ((a, b), (b, a)):
        for p, q in zip(tri, tri[1:]+tri[:1]):
            if not any(_orientation(p, q, v) > 0 for v in other):
                return False
    return True


def _overlap(a, b, ta, tb):
    x1,y1,x2,y2 = _bounds(a)
    u1,v1,u2,v2 = _bounds(b)
    if min(x2,u2) <= max(x1,u1) or min(y2,v2) <= max(y1,v1):
        return False
    return any(_triangles_overlap(x, y) for x in ta for y in tb)


def polygons_overlap(a, b):
    """Return whether two simple polygons have positive-area intersection."""
    a, b = _simplify(_prepare(a)), _simplify(_prepare(b))
    return _overlap(a, b, _triangles(a), _triangles(b))


def _rotation(angle):
    # Evaluate only the small signed departure from an exact quarter turn.
    degrees = math.remainder(angle, 360)
    turns = round(degrees / 90)
    residual = math.radians(degrees - 90 * turns)
    c, s = math.cos(residual), math.sin(residual)
    return ((c, s), (-s, c), (-c, -s), (s, -c))[turns % 4]


def _offsets(occupied, rotated, axis, bounds, margin, maximum, limit):
    """Keep the smallest distinct feasible shifts for one axis."""
    low, high = bounds[axis], bounds[axis+2]
    start = margin - low
    if start + low < margin:
        start = math.nextafter(start, math.inf)
    kept = set()
    heap = []
    if margin <= start + low and start + high <= maximum:
        kept.add(start)
        heap.append(-start)
    # Each row of differences increases, so once the largest retained
    # shift is reached the rest of that row cannot improve the prefix.
    coords = sorted((q[axis] for q in rotated), reverse=True)
    for existing, _ in occupied:
        for point in existing:
            for coord in coords:
                shift = point[axis] - coord
                if len(heap) == limit and shift >= -heap[0]:
                    break
                if shift + high > maximum:
                    break
                if shift + low < margin or shift in kept:
                    continue
                if len(heap) == limit:
                    kept.remove(-heapq.heapreplace(heap, -shift))
                else:
                    heapq.heappush(heap, -shift)
                kept.add(shift)
    return sorted(kept)


def _candidate_stream(xs, ys, bounds, order):
    """Yield one rotation's candidates in bottom-left order without a grid."""
    for dy in ys:
        for dx in xs:
            yield (dy+bounds[1], dx+bounds[0], order, dx, dy)


def _upper_bound(size, margin):
    # Round inward if subtraction would give away part of the far margin.
    limit = size - margin
    if Fraction(limit) + Fraction(margin) > size:
        return math.nextafter(limit, -math.inf)
    return limit


def nest(parts, sheet_width, sheet_height, rotations=(0,), margin=0):
    """Place every input part in input order, opening sheets as needed.

    Candidate translations align coordinates of vertices and bounding edges;
    candidates are considered by sheet, then bottom, left and rotation order.
    On occupied sheets the search tries at most 4096 candidates, reduced
    for complex shapes to limit triangle comparisons. This may open an
    extra sheet even when a later candidate would fit.
    An oversized part raises ValueError instead of returning a partial result.
    Utilization is polygon area divided by the full area of sheets used.
    """
    try:
        width, height, margin = map(_geometry_float, (sheet_width, sheet_height, margin))
        angles = [_geometry_float(a) for a in rotations]
        parts = list(parts)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid nesting parameters or geometry precision loss') from exc
    if (not all(math.isfinite(v) for v in (width, height, margin)) or
            width <= 0 or height <= 0 or margin < 0 or
            2*margin >= width or 2*margin >= height):
        raise ValueError('invalid sheet dimensions or margin')
    if not 1 <= len(angles) <= 32 or any(not math.isfinite(a) for a in angles):
        raise ValueError('provide 1 to 32 finite rotations')
    if len(parts) > 256:
        raise ValueError('at most 256 parts are supported')
    max_x, max_y = _upper_bound(width, margin), _upper_bound(height, margin)
    max_width = Fraction(width) - 2*Fraction(margin)
    max_height = Fraction(height) - 2*Fraction(margin)
    ids, sheets, placements = set(), [], []
    # Keep sums and sheet products representable even beyond float range.
    total_area = Fraction()
    for part in parts:
        try:
            ident = part['id']
            if not isinstance(ident, str) or not ident or ident in ids:
                raise ValueError('part IDs must be unique nonempty strings')
            outline = _prepare(part['polygon'])
        except (KeyError, TypeError) as exc:
            raise ValueError('part must contain id and polygon') from exc
        ids.add(ident)
        area = _area(outline)
        total_area += area
        # A collinear vertex can move off its edge during rotation or translation.
        # Include it in the shared triangulation so every candidate tracks that edge.
        indices = {point: i for i, point in enumerate(outline)}
        faces = [(indices[a], indices[b], indices[c]) for a, b, c in _triangles(outline)]
        variants = []
        for angle in angles:
            c, s = _rotation(angle)
            rotated = [(x*c-y*s, x*s+y*c) for x,y in outline]
            bounds = _bounds(rotated)
            if (all(math.isfinite(v) for v in bounds) and
                    Fraction(bounds[2])-Fraction(bounds[0]) <= max_width and
                    Fraction(bounds[3])-Fraction(bounds[1]) <= max_height):
                edges = [(x*c-y*s, x*s+y*c) for x, y in _edges(outline)]
                variants.append((angle, rotated, bounds, edges))
        if not variants:
            raise ValueError('part does not fit on a sheet: ' + ident)
        chosen = None
        for sheet_index in range(len(sheets)+1):
            occupied = sheets[sheet_index] if sheet_index < len(sheets) else []
            limit = len(variants)  # One margin alignment per empty-sheet variant.
            if occupied:
                pairs = len(faces) * sum(len(tris) for _, tris in occupied)
                limit = max(1, min(4096, 1_000_000 // pairs))
            # No candidate in the first limit entries of the merged streams
            # can need more than limit distinct shifts on either axis.
            streams = []
            for order, (_, rotated, bounds, _) in enumerate(variants):
                xs = _offsets(occupied, rotated, 0, bounds, margin, max_x, limit)
                ys = _offsets(occupied, rotated, 1, bounds, margin, max_y, limit)
                streams.append(_candidate_stream(xs, ys, bounds, order))
            candidates = itertools.islice(heapq.merge(*streams), limit)
            for _, _, order, dx, dy in candidates:
                angle, rotated, _, edges = variants[order]
                placed = [(x+dx, y+dy) for x,y in rotated]
                triangles = [(placed[a], placed[b], placed[c]) for a, b, c in faces]
                # Rounding can invalidate a diagonal while leaving the ring simple.
                # Rebuild before collision checks so both parts use CCW triangles.
                rebuild = any(_orientation(*tri) <= 0 for tri in triangles)
                if rebuild:
                    if not _valid_placement(placed, area, edges):
                        continue
                    triangles = _triangles(placed)
                if any(_overlap(placed, other, triangles, other_triangles)
                       for other, other_triangles in occupied):
                    continue
                # On the cached path, defer the quadratic ring check until now.
                if not rebuild and not _valid_placement(placed, area, edges):
                    continue
                chosen = (sheet_index, angle, dx, dy, _simplify(placed), triangles)
                break
            if chosen:
                break
        if chosen is None:
            raise ValueError('no representable placement for part: ' + ident)
        sheet_index, angle, dx, dy, placed, triangles = chosen
        if sheet_index == len(sheets):
            sheets.append([])
        sheets[sheet_index].append((placed, triangles))
        placements.append({'id': ident, 'sheet': sheet_index, 'rotation': angle,
                           'translation': (dx, dy), 'polygon': placed})
    sheet_area = Fraction(width) * Fraction(height) * len(sheets)
    return {'placements': placements, 'sheets_used': len(sheets),
            'material_utilization_pct': float(total_area / sheet_area * 100) if sheets else 0.0}


def _point_in_ring(point, ring):
    """Return strict interior membership for a point in a simple ring."""
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if _orientation((x1, y1), (x2, y2), point) == 0 and _between((x1, y1), (x2, y2), point):
            return False
        if (y1 > point[1]) != (y2 > point[1]):
            side = _orientation((x1, y1), (x2, y2), point)
            if (y2 > y1 and side > 0) or (y2 < y1 and side < 0):
                inside = not inside
    return inside


def _rings_disjoint(a, b):
    return not any(_segments_intersect(p, q, r, s)
                   for p, q in zip(a, a[1:]+a[:1])
                   for r, s in zip(b, b[1:]+b[:1]))


def _offset_ring(ring, distance):
    """Offset a CCW ring by a signed distance (positive is outward).

    At corners whose miter exceeds four offset radii, use a bevel to avoid
    long spikes. Collinear runs share a shifted point.
    """
    if distance == 0:
        return list(ring)
    shifted = []
    for a, b in zip(ring, ring[1:] + ring[:1]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = math.hypot(dx, dy)
        nx, ny = distance * dy / length, -distance * dx / length
        shifted.append(((a[0]+nx, a[1]+ny), (dx, dy)))

    result = []
    limit = 4 * abs(distance)
    for i, (vertex_x, vertex_y) in enumerate(ring):
        pa, pd = shifted[i-1]
        ca, cd = shifted[i]
        det = pd[0]*cd[1] - pd[1]*cd[0]
        if det == 0:
            result.append(((pa[0] + ca[0]) / 2, (pa[1] + ca[1]) / 2))
            continue
        t = ((ca[0]-pa[0])*cd[1] - (ca[1]-pa[1])*cd[0]) / det
        corner = (pa[0] + t*pd[0], pa[1] + t*pd[1])
        if math.dist(corner, (vertex_x, vertex_y)) <= limit:
            result.append(corner)
        elif det * distance > 0:
            pb = (pa[0] + pd[0], pa[1] + pd[1])
            result.extend((pb, ca))
        else:
            # At a reflex corner for this offset direction, the shifted runs
            # cross and their intersection is the boundary. Beveling it would
            # make the ring cross itself.
            result.append(corner)
    return result


def _validated_nominal_ring(points, ident, label):
    try:
        return _prepare(points)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'part {ident}: invalid {label}: {exc}') from exc


def nest_kerf(parts, sheet_width, sheet_height, kerf, rotations=(0,), margin=0):
    """Nest nominal millimetre contours after compensating for cutter kerf.

    Each part has ``id``, ``outer`` (the nominal outer ring), and optional
    ``holes`` (a list of nominal interior rings). Outer cut centerlines move
    outward and hole centerlines inward by half the nonnegative kerf. Holes
    receive the exact same rotation and translation as their outer ring and
    are returned in each placement's ``holes`` field. The returned
    ``material_utilization_pct`` measures nominal solid area (outer area minus
    hole areas) divided by the full area of the sheets used; kerf allowance is
    not counted as material. Use :func:`nest` for polygons that have already
    been compensated.
    """
    try:
        kerf = _geometry_float(kerf)
        raw_parts = list(parts)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid kerf or parts') from exc
    if not math.isfinite(kerf) or kerf < 0:
        raise ValueError('kerf must be finite and nonnegative')

    prepared, hole_map = [], {}
    nominal_solid_area = Fraction()
    for part in raw_parts:
        try:
            ident = part['id']
            if not isinstance(ident, str) or not ident:
                raise ValueError('part IDs must be nonempty strings')
            outer = _validated_nominal_ring(part['outer'], ident, 'outer ring')
            holes = [_validated_nominal_ring(ring, ident, f'hole {index}')
                     for index, ring in enumerate(part.get('holes', []))]
            nominal_solid_area += _area(outer) - sum((_area(hole) for hole in holes), Fraction())
            for index, hole in enumerate(holes):
                if not _rings_disjoint(outer, hole) or not all(_point_in_ring(p, outer) for p in hole):
                    raise ValueError(f'part {ident}: hole {index} is not strictly contained in the outer ring')
                for prior_index, prior in enumerate(holes[:index]):
                    if (not _rings_disjoint(prior, hole) or _point_in_ring(hole[0], prior) or
                            _point_in_ring(prior[0], hole)):
                        raise ValueError(f'part {ident}: holes {prior_index} and {index} overlap or touch')

            half = kerf / 2
            try:
                raw_outer = _offset_ring(outer, half)
                raw_holes = [_offset_ring(hole, -half) for hole in holes]
                # `_prepare` normalizes winding. Check it first so an offset
                # that has passed through a narrow feature cannot reappear as
                # a plausible ring with its interior reversed.
                if _area(raw_outer) <= 0 or any(_area(ring) <= 0 for ring in raw_holes):
                    raise ValueError('offset collapsed or reversed ring winding')
                cut_outer = _prepare(raw_outer)
                cut_holes = [_prepare(ring) for ring in raw_holes]
                if half and _area(cut_outer) <= _area(outer):
                    raise ValueError('outer offset collapsed or changed topology')
                if half and any(_area(cut) >= _area(source)
                                for cut, source in zip(cut_holes, holes)):
                    raise ValueError('hole offset collapsed or changed topology')
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f'part {ident}: kerf offset collapsed or self-intersected: {exc}') from exc
            for index, hole in enumerate(cut_holes):
                if (not _rings_disjoint(cut_outer, hole) or
                        not all(_point_in_ring(p, cut_outer) for p in hole)):
                    raise ValueError(f'part {ident}: compensated hole {index} collapsed or changed topology')
                for other_index, other in enumerate(cut_holes[:index]):
                    if (not _rings_disjoint(other, hole) or _point_in_ring(hole[0], other) or
                            _point_in_ring(other[0], hole)):
                        raise ValueError(f'part {ident}: compensated holes {other_index} and {index} changed topology')
            prepared.append({'id': ident, 'polygon': cut_outer})
            hole_map[ident] = cut_holes
        except (KeyError, TypeError) as exc:
            raise ValueError('part must contain id and outer') from exc

    result = nest(prepared, sheet_width, sheet_height, rotations=rotations, margin=margin)
    sheet_area = (Fraction(_geometry_float(sheet_width)) *
                  Fraction(_geometry_float(sheet_height)) * result['sheets_used'])
    result['material_utilization_pct'] = (
        float(nominal_solid_area / sheet_area * 100) if sheet_area else 0.0)
    for placement in result['placements']:
        c, s = _rotation(placement['rotation'])
        dx, dy = placement['translation']
        placement['holes'] = [[(x*c-y*s+dx, x*s+y*c+dy) for x, y in ring]
                              for ring in hole_map[placement['id']]]
    return result
