"""Read-only TEXCOORD_0 diagnostics for indexed native meshes."""
from __future__ import annotations

import math
import statistics
from collections import defaultdict

from rig_errors import require


def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _intersection_area(a, b):
    # Clip a against the three oriented half-planes of b.
    polygon = list(a)
    orientation = 1 if _cross(*b) > 0 else -1
    for i in range(3):
        p, q = b[i], b[(i+1) % 3]
        result = []
        if not polygon:
            return 0.0
        previous = polygon[-1]
        dp = orientation * _cross(p, q, previous)
        for current in polygon:
            dc = orientation * _cross(p, q, current)
            if (dc >= 0) != (dp >= 0):
                t = dp / (dp-dc)
                result.append((previous[0]+t*(current[0]-previous[0]),
                               previous[1]+t*(current[1]-previous[1])))
            if dc >= 0:
                result.append(current)
            previous, dp = current, dc
        polygon = result
    if len(polygon) < 3:
        return 0.0
    # Fan areas avoid cancellation from large absolute UV offsets.
    return abs(sum(_cross(polygon[0], polygon[i], polygon[i+1])
                   for i in range(1, len(polygon)-1))) / 2


def _stats(values):
    return dict(min=min(values), median=statistics.median(values), max=max(values)) if values else None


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
    uvs = [tuple(map(float, p)) for p in uv]
    positions = [tuple(map(float, p)) for p in mesh.positions]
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
    areas, density, flipped, deg_uv, deg_3d = [], [], 0, 0, 0
    uv_triangles, boxes = [], []
    for tri in triangles:
        t = [uvs[i] for i in tri]
        signed = _cross(*t) / 2
        flipped += signed < 0
        deg_uv += signed == 0
        a, b, c = (positions[i] for i in tri)
        v, w = ([b[i]-a[i] for i in range(3)], [c[i]-a[i] for i in range(3)])
        surface = math.hypot(v[1]*w[2]-v[2]*w[1], v[2]*w[0]-v[0]*w[2], v[0]*w[1]-v[1]*w[0])/2
        deg_3d += surface == 0
        if signed and surface:
            ratio = abs(signed)/surface
            value = math.sqrt(ratio) * math.sqrt(texture_resolution[0]*texture_resolution[1])
            require(math.isfinite(ratio) and math.isfinite(value), 'UV_INVALID', 'UV measurements exceed the numeric range.')
            areas.append(ratio)
            density.append(value)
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
            if _cross(*uv_triangles[i]) == 0:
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
                if _cross(*uv_triangles[b]) == 0:
                    continue
                if boxes[a][2] <= boxes[b][0] or boxes[b][2] <= boxes[a][0] or boxes[a][3] <= boxes[b][1] or boxes[b][3] <= boxes[a][1]:
                    continue
                overlaps += _intersection_area(uv_triangles[a], uv_triangles[b]) > 0
        for (x, y), members in grid.items():
            for j, a in enumerate(members):
                for b in members[j+1:]:
                    if x != max(ranges[a][0], ranges[b][0]) or y != max(ranges[a][1], ranges[b][1]):
                        continue
                    if boxes[a][2] <= boxes[b][0] or boxes[b][2] <= boxes[a][0] or boxes[a][3] <= boxes[b][1] or boxes[b][3] <= boxes[a][1]:
                        continue
                    overlaps += _intersection_area(uv_triangles[a], uv_triangles[b]) > 0
    return dict(id=mesh.id, status='ok', islands=islands,
                out_of_range_ratio=outside/len(referenced) if referenced else 0.0,
                flipped_triangles=flipped, degenerate_uv_triangles=deg_uv,
                degenerate_3d_triangles=deg_3d, overlapping_triangle_pairs=overlaps,
                area_stretch=_stats(areas), texel_density_px_per_m=_stats(density),
                texture_resolution=list(texture_resolution))
