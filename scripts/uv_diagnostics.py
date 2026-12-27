"""Read-only TEXCOORD_0 diagnostics for indexed native meshes."""
from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from numbers import Integral

from rig_errors import require


def _coordinate(x):
    # Promote fixed-width integers before subtraction to avoid wraparound.
    if isinstance(x, Integral):
        return int(x)
    value = float(x)
    require(value == x, 'UV_INVALID', 'Coordinate loses precision as a float.')
    return value


def _cross(a, b, c):
    """Measure twice the signed area exactly for the input coordinates."""
    ax, ay = map(Fraction, a)
    bx, by = map(Fraction, b)
    cx, cy = map(Fraction, c)
    return (bx-ax)*(cy-ay) - (by-ay)*(cx-ax)


def _orientation(a, b, c):
    # Only overlap predicates can use a sign bound without controlling
    # the relative error in the magnitude of the determinant.
    left = (b[0]-a[0]) * (c[1]-a[1])
    right = (b[1]-a[1]) * (c[0]-a[0])
    determinant = left - right
    # The filter covers rounding in the differences and products. Subnormal
    # results also take the exact path, where relative error bounds fail.
    if abs(determinant) <= max(1e-300, 3.3306690738754716e-16 * (abs(left) + abs(right))):
        determinant = _cross(a, b, c)
    return (determinant > 0) - (determinant < 0)


def _overlaps(a, b):
    # The separating-axis test with strict interior intersection distinguishes
    # shared edges and points from arbitrarily small positive-area overlaps.
    for triangle, other in ((a, b), (b, a)):
        winding = _orientation(*triangle)
        if not winding:
            return False
        for i in range(3):
            if all(winding * _orientation(triangle[i], triangle[(i+1) % 3], p) <= 0
                   for p in other):
                return False
    return True


def _stretch_mean(a, b):
    """Round (sqrt(a) + sqrt(b)) / 2 once, with 0 < a <= b."""
    def compare(target):
        # Compare sqrt(a) + sqrt(b) with a nonnegative target by
        # isolating the radical 2*sqrt(a*b) before squaring again.
        remainder = target**2 - a - b
        return 1 if remainder < 0 else 4*a*b - remainder**2

    # The mean lies between sqrt(b)/2 and sqrt(b). Find the spacing
    # of binary64 values at the mean, including the subnormal range.
    exponent = (b.numerator.bit_length() - b.denominator.bit_length()) // 2
    while compare(Fraction(2)**(exponent + 1)) < 0:
        exponent -= 1
    shift = max(-1074, exponent - 52)
    unit = Fraction(2)**shift

    # Separate integer square roots bound the mean within one unit.
    lower = (math.isqrt(a // unit**2) + math.isqrt(b // unit**2)) // 2
    if compare(2 * (lower + 1) * unit) >= 0:
        lower += 1
    side = compare((2 * lower + 1) * unit)
    if side > 0 or (side == 0 and lower % 2):
        lower += 1
    return math.ldexp(lower, shift)


def _stats(ordered, mean):
    if not ordered:
        return None
    mid = len(ordered) // 2
    try:
        result = dict(min=mean(ordered[0], ordered[0]),
                      median=mean(ordered[(len(ordered) - 1) // 2], ordered[mid]),
                      max=mean(ordered[-1], ordered[-1]))
    except OverflowError:
        require(False, 'UV_INVALID', 'UV statistics exceed the numeric range.')
    require(0 < result['min'] and result['max'] < math.inf,
            'UV_INVALID', 'UV statistics are outside the numeric range.')
    return result


def _density(stretch_squared, pixels):
    # Scale before taking the fourth root to retain subnormal stretch precision.
    n, d = stretch_squared.as_integer_ratio()
    exponent = (n.bit_length() - d.bit_length()) // 4
    scaled = (n << max(0, -4 * exponent)) / (d << max(0, 4 * exponent))
    return math.ldexp(math.sqrt(math.sqrt(scaled) * pixels), exponent)


def inspect_uvs(mesh, texture_resolution=(1024, 1024)):
    """Analyze a Mesh. Density is the square root of pixel area / surface area.

    Islands connect triangles sharing an indexed edge. Out-of-range ratio uses
    referenced vertices. Degenerate triangles have zero UV or 3D area and are
    excluded from area-ratio and density statistics.
    """
    require(len(texture_resolution) == 2 and all(isinstance(x, int) and not isinstance(x, bool) and 0 < x <= 1000000 for x in texture_resolution),
            'UV_RESOLUTION', 'Texture resolution must contain two positive integer dimensions at most 1000000.')
    uv = mesh.attributes.get('TEXCOORD_0')
    if uv is None:
        return dict(id=mesh.id, status='missing-uvs', message='Mesh has no TEXCOORD_0; UV diagnostics are unavailable.')
    require(len(uv) == len(mesh.positions) and all(len(p) == 2 and all(math.isfinite(float(x)) and abs(float(x)) <= 1e50 for x in p) for p in uv),
            'UV_INVALID', 'TEXCOORD_0 must have finite, bounded 2D coordinates for every vertex.')
    require(all(len(p) == 3 and all(math.isfinite(float(x)) and abs(float(x)) <= 1e50 for x in p) for p in mesh.positions),
            'UV_INVALID', 'Positions must be finite, bounded 3D coordinates.')
    uvs = [tuple(map(_coordinate, p)) for p in uv]
    positions = [tuple(map(_coordinate, p)) for p in mesh.positions]
    triangles = [tuple(int(i) for i in tri) for tri in mesh.triangles]
    require(all(len(t) == 3 and all(0 <= i < len(uvs) for i in t) for t in triangles),
            'UV_INVALID', 'Triangles must reference existing vertices.')
    parent = list(range(len(triangles)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    edges = {}
    for i, tri in enumerate(triangles):
        for j in range(3):
            edge = tuple(sorted((tri[j], tri[(j+1) % 3])))
            if edge in edges:
                a, b = root(i), root(edges[edge])
                parent[a] = b
            else:
                edges[edge] = i
    groups = defaultdict(set)
    for i, tri in enumerate(triangles):
        groups[root(i)].update(tri)
    islands = []
    for indices in groups.values():
        points = [uvs[i] for i in indices]
        islands.append(dict(bounds=[[min(p[d] for p in points) for d in range(2)],
                                    [max(p[d] for p in points) for d in range(2)]], vertices=len(indices)))
    referenced = {i for tri in triangles for i in tri}
    outside = sum(any(x < 0 or x > 1 for x in uvs[i]) for i in referenced)
    squared_stretches, flipped, deg_uv, deg_3d = [], 0, 0, 0
    uv_triangles, boxes = [], []
    for tri in triangles:
        t = [uvs[i] for i in tri]
        signed = _cross(*t)
        flipped += signed < 0
        deg_uv += signed == 0
        a, b, c = (positions[i] for i in tri)
        components = [_cross(*[(p[j], p[k]) for p in (a, b, c)])
                      for j, k in ((1, 2), (2, 0), (0, 1))]
        surface_squared = sum(component**2 for component in components)
        deg_3d += surface_squared == 0
        if signed and surface_squared:
            squared_stretches.append(signed**2 / surface_squared)
        uv_triangles.append(t)
        boxes.append((min(p[0] for p in t), min(p[1] for p in t), max(p[0] for p in t), max(p[1] for p in t)))
    # Grid dimensions are bounded, as are entries per triangle. A pair is
    # tested in its first common cell, so no quadratic pair set is needed.
    # Wide triangles use a separate scan to cap grid entries per triangle.
    overlaps = 0
    if boxes:
        lo = [min(b[d] for b in boxes) for d in range(2)]
        hi = [max(b[d+2] for b in boxes) for d in range(2)]
        size = min(64, max(1, int(math.sqrt(len(boxes)))))
        def cell(value, axis):
            span = hi[axis]-lo[axis]
            return min(size-1, int((value-lo[axis])/span*size)) if span else 0
        grid = defaultdict(list)
        ranges = []
        large = []
        for i, box in enumerate(boxes):
            x0, y0, x1, y1 = cell(box[0], 0), cell(box[1], 1), cell(box[2], 0), cell(box[3], 1)
            ranges.append((x0, y0, x1, y1))
            if _orientation(*uv_triangles[i]) == 0:
                continue
            if (x1-x0+1)*(y1-y0+1) > 64:
                large.append(i)
                continue
            for x in range(x0, x1+1):
                for y in range(y0, y1+1):
                    grid[x, y].append(i)
        large_set = set(large)
        for a in large:
            for b in range(len(boxes)):
                if a == b or (b in large_set and b < a):
                    continue
                if _orientation(*uv_triangles[b]) == 0:
                    continue
                if boxes[a][2] <= boxes[b][0] or boxes[b][2] <= boxes[a][0] or boxes[a][3] <= boxes[b][1] or boxes[b][3] <= boxes[a][1]:
                    continue
                overlaps += _overlaps(uv_triangles[a], uv_triangles[b])
        for (x, y), members in grid.items():
            for j, a in enumerate(members):
                for b in members[j+1:]:
                    if x != max(ranges[a][0], ranges[b][0]) or y != max(ranges[a][1], ranges[b][1]):
                        continue
                    if boxes[a][2] <= boxes[b][0] or boxes[b][2] <= boxes[a][0] or boxes[a][3] <= boxes[b][1] or boxes[b][3] <= boxes[a][1]:
                        continue
                    overlaps += _overlaps(uv_triangles[a], uv_triangles[b])
    # Density increases with stretch, so both statistics use the same faces.
    squared_stretches.sort()
    pixels = texture_resolution[0] * texture_resolution[1]

    def density_mean(a, b):
        return (_density(a, pixels) + _density(b, pixels)) / 2

    return dict(id=mesh.id, status='ok', islands=islands,
                out_of_range_ratio=outside/len(referenced) if referenced else 0.0,
                flipped_triangles=flipped, degenerate_uv_triangles=deg_uv,
                degenerate_3d_triangles=deg_3d, overlapping_triangle_pairs=overlaps,
                area_stretch=_stats(squared_stretches, _stretch_mean),
                texel_density_px_per_m=_stats(squared_stretches, density_mean),
                texture_resolution=list(texture_resolution))
