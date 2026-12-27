"""Slice indexed native Geometry at Z in meters and emit XY ASCII DXF.

Only shared vertex indices connect triangles; separate meshes and coincident but
unshared vertices are never welded. A plane exactly on a face is ambiguous and
is rejected. Point and edge tangencies contribute no contour. Intersections
with open or branching contours are rejected. Arbitrary planes and SVG are not
implemented. Coordinates retain the native basis: XY is projected, Z is cut.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import math

import numpy as np

from rig_mesh_precision import exact_coordinates


def slice_geometry(geometry, z):
    """Return deterministic closed rings as lists of (x, y), without a repeated endpoint.

    Exact Z comparisons identify on-plane vertices; no spatial tolerance or
    coordinate welding is applied. Mesh topology must share indices at seams.
    A fully coplanar triangle or an open/branching intersection raises ValueError.
    """
    if (isinstance(z, bool) or not isinstance(z, (int, float))
            or (isinstance(z, float) and not math.isfinite(z))):
        raise ValueError('slice Z must be finite')
    cut = Fraction(z)
    z = float(z) if isinstance(z, float) else z
    rings = []
    for mesh in geometry.meshes:
        positions = np.asarray(mesh.positions)
        faces = np.asarray(mesh.triangles)
        if (positions.ndim != 2 or positions.shape[1] != 3 or positions.dtype.kind not in 'iufb'
                or not np.isfinite(positions).all()
                or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu'
                or (faces.size and (faces.min() < 0 or faces.max() >= len(positions)))):
            raise ValueError(f'invalid mesh geometry: {mesh.id}')
        if positions.dtype.kind == 'b':
            positions = positions.astype(np.uint8)
        nodes = {}
        segments = set()
        plane_edges = defaultdict(list)

        def side(index):
            height = positions[index, 2].item()
            # longdouble.item() can retain a NumPy scalar that rounds integer cuts.
            if isinstance(height, np.longdouble):
                height = Fraction(*height.as_integer_ratio())
                return (height > cut) - (height < cut)
            return (height > z) - (height < z)

        def vertex(index):
            key = ('v', index, index)
            nodes[key] = tuple(map(float, positions[index, :2]))
            return key

        def crossing(a, b):
            a, b = sorted((a, b))
            key = ('e', a, b)
            if key not in nodes:
                # Round only the final coordinates. A rounded Z weight or XY
                # difference can erase distinct hits near an apex or across zero.
                (px, py, pz), (qx, qy, qz) = exact_coordinates(positions[[a, b]])
                t = (cut - pz) / (qz - pz)
                nodes[key] = (float(px + t * (qx - px)), float(py + t * (qy - py)))
            return key

        def add(a, b):
            edge = tuple(sorted((a, b)))
            if a == b or nodes[a] == nodes[b] or edge in segments:
                raise ValueError(f'ambiguous duplicate or degenerate slice segment in mesh {mesh.id}')
            segments.add(edge)

        for face in faces:
            indices = [int(i) for i in face]
            if len(set(indices)) != 3:
                raise ValueError(f'degenerate triangle in mesh {mesh.id}')
            signs = [side(i) for i in indices]
            zeros = [i for i, s in zip(indices, signs) if s == 0]
            if len(zeros) == 3:
                raise ValueError(f'coplanar triangle in mesh {mesh.id}')
            if len(zeros) == 2:
                plane_edges[tuple(sorted(zeros))].append(next(s for s in signs if s))
                continue
            hits = [vertex(zeros[0])] if zeros else []
            for k in range(3):
                j = (k + 1) % 3
                if signs[k] * signs[j] < 0:
                    hits.append(crossing(indices[k], indices[j]))
            if len(hits) == 2:
                add(*hits)
            elif len(hits) > 2:
                raise ValueError(f'ambiguous intersection in mesh {mesh.id}')
        for (a, b), sides in plane_edges.items():
            if len(sides) != 2:
                raise ValueError(f'open or branching on-plane edge in mesh {mesh.id}')
            if sides[0] != sides[1]:
                add(vertex(a), vertex(b))
        adjacency = defaultdict(list)
        for a, b in segments:
            adjacency[a].append(b)
            adjacency[b].append(a)
        if any(len(neighbors) != 2 for neighbors in adjacency.values()):
            raise ValueError(f'open or branching slice contour in mesh {mesh.id}')
        remaining = set(segments)
        while remaining:
            first, current = min(remaining)
            previous = first
            ring = [nodes[first]]
            remaining.remove(tuple(sorted((first, current))))
            while current != first:
                ring.append(nodes[current])
                candidates = [n for n in adjacency[current] if n != previous]
                if len(candidates) != 1:
                    raise ValueError(f'open or branching slice contour in mesh {mesh.id}')
                following = candidates[0]
                edge = tuple(sorted((current, following)))
                if edge not in remaining:
                    raise ValueError(f'ambiguous slice contour in mesh {mesh.id}')
                remaining.remove(edge)
                previous, current = current, following
            if len(ring) < 3:
                raise ValueError(f'degenerate slice contour in mesh {mesh.id}')
            rings.append(ring)
    return rings


def dxf_text(rings):
    """Return ASCII DXF with meter units and explicitly closed LWPOLYLINEs."""
    pairs = [(0, 'SECTION'), (2, 'HEADER'), (9, '$ACADVER'), (1, 'AC1015'),
             (9, '$INSUNITS'), (70, '6'), (0, 'ENDSEC'), (0, 'SECTION'), (2, 'ENTITIES')]
    for ring in rings:
        if len(ring) < 3 or any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in ring):
            raise ValueError('DXF rings must contain at least three finite XY points')
        pairs.extend([(0, 'LWPOLYLINE'), (100, 'AcDbEntity'), (8, '0'),
                      (100, 'AcDbPolyline'), (90, str(len(ring))), (70, '1')])
        for x, y in ring:
            pairs.extend([(10, format(x, '.17g')), (20, format(y, '.17g'))])
    pairs.extend([(0, 'ENDSEC'), (0, 'EOF')])
    return ''.join(f'{code}\n{value}\n' for code, value in pairs)
