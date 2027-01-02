"""Slice indexed native Geometry at native Y heights in meters and emit ASCII DXF.

Only shared vertex indices connect triangles; separate meshes and coincident but
unshared vertices are never welded. A plane exactly on a face is ambiguous and
is rejected. Point and edge tangencies contribute no contour. Intersections
with open or branching contours are rejected. Native X and Z map to DXF X and
Y, respectively, for the existing Y-height API. ``slice_plane`` adds an
arbitrary plane interface with a caller-visible coordinate frame, and
``svg_text`` writes those same closed rings in millimeter-sized SVG.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import math

import numpy as np

from rig_mesh_precision import exact_coordinates


def slice_geometry(geometry, y):
    """Return deterministic closed rings as lists of (x, z), without a repeated endpoint.

    Exact Y comparisons identify on-plane vertices; no spatial tolerance or
    coordinate welding is applied. Mesh topology must share indices at seams.
    A fully coplanar triangle or an open/branching intersection raises ValueError.
    """
    if (isinstance(y, bool) or not isinstance(y, (int, float))
            or (isinstance(y, float) and not math.isfinite(y))):
        raise ValueError('slice Y must be finite')
    cut = Fraction(y)
    y = float(y) if isinstance(y, float) else y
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
            height = positions[index, 1].item()
            # longdouble.item() can retain a NumPy scalar that rounds integer cuts.
            if isinstance(height, np.longdouble):
                height = Fraction(*height.as_integer_ratio())
                return (height > cut) - (height < cut)
            return (height > y) - (height < y)

        def vertex(index):
            key = ('v', index, index)
            nodes[key] = tuple(map(float, positions[index, ::2]))
            return key

        def crossing(a, b):
            a, b = sorted((a, b))
            key = ('e', a, b)
            if key not in nodes:
                # Round only the final coordinates. A rounded Y weight or XZ
                # difference can erase distinct hits near an apex or across zero.
                (px, py, pz), (qx, qy, qz) = exact_coordinates(positions[[a, b]])
                t = (cut - py) / (qy - py)
                nodes[key] = (float(px + t * (qx - px)), float(pz + t * (qz - pz)))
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


class PlaneFrame:
    """Deterministic orthonormal mapping between world points and slice coordinates."""

    def __init__(self, origin, normal):
        self.origin = np.asarray(origin, dtype=float)
        raw_normal = np.asarray(normal, dtype=float)
        if (self.origin.shape != (3,) or raw_normal.shape != (3,)
                or not np.isfinite(self.origin).all() or not np.isfinite(raw_normal).all()):
            raise ValueError('plane origin and normal must be finite 3D vectors')
        length = float(np.linalg.norm(raw_normal))
        if not math.isfinite(length) or length == 0:
            raise ValueError('plane normal must be nonzero')
        self.normal = raw_normal / length
        # Project +X into the plane, with +Z as the stable fallback when the
        # normal is parallel to X. This keeps the legacy Y plane as X/Z.
        reference = np.array((1., 0., 0.))
        if abs(float(np.dot(reference, self.normal))) > 1 - 1e-12:
            reference = np.array((0., 0., 1.))
        u = reference - np.dot(reference, self.normal) * self.normal
        self.u_axis = u / np.linalg.norm(u)
        self.v_axis = np.cross(self.normal, self.u_axis)

    def project(self, point):
        """Map a world point to ``(u, v, signed distance)`` in meters."""
        point = np.asarray(point, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError('point must be a finite 3D vector')
        delta = point - self.origin
        return (float(np.dot(delta, self.u_axis)), float(np.dot(delta, self.v_axis)),
                float(np.dot(delta, self.normal)))

    def unproject(self, u, v):
        """Map in-plane coordinates in meters back to a world point."""
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) for value in (u, v)):
            raise ValueError('plane coordinates must be finite numbers')
        return self.origin + float(u) * self.u_axis + float(v) * self.v_axis


def slice_plane(geometry, origin, normal):
    """Slice native Geometry by a plane and return ``(rings, frame)``.

    Rings use deterministic local ``(u, v)`` coordinates in meters. The
    original indexed stitching, on-plane ambiguity checks, and tangency behavior
    are shared with :func:`slice_geometry`.
    """
    frame = PlaneFrame(origin, normal)
    transformed = []
    for mesh in geometry.meshes:
        positions = np.asarray(mesh.positions)
        if positions.ndim != 2 or positions.shape[1] != 3 or positions.dtype.kind not in 'iufb':
            raise ValueError(f'invalid mesh geometry: {mesh.id}')
        local = np.empty(positions.shape, dtype=float)
        for index, point in enumerate(positions):
            u, v, distance = frame.project(point)
            local[index] = (u, distance, v)
        transformed.append(type(mesh)(mesh.id, local, mesh.triangles))
    # Geometry's constructor can carry extra defaults; the slicer only consumes
    # meshes, so a tiny structural wrapper avoids altering native asset metadata.
    class _GeometryView:
        pass
    view = _GeometryView()
    view.meshes = transformed
    return slice_geometry(view, 0.), frame


def svg_text(rings):
    """Return SVG for the same closed meter-coordinate rings used by DXF."""
    if not rings:
        return ('<svg xmlns="http://www.w3.org/2000/svg" width="0mm" height="0mm" '
                'viewBox="0 0 0 0" fill-rule="evenodd"></svg>')
    for ring in rings:
        if len(ring) < 3 or any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in ring):
            raise ValueError('SVG rings must contain at least three finite XY points')
    xs = [point[0] for ring in rings for point in ring]
    ys = [point[1] for ring in rings for point in ring]
    left, right = min(xs), max(xs)
    bottom, top = min(ys), max(ys)
    width, height = right - left, top - bottom
    if width <= 0 or height <= 0:
        raise ValueError('SVG rings must have positive width and height')
    paths = []
    for ring in rings:
        path = 'M ' + ' '.join(f'{x:.17g} {y:.17g}' if i == 0 else f'L {x:.17g} {y:.17g}'
                               for i, (x, y) in enumerate(ring)) + ' Z'
        paths.append(path)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width * 1000:.17g}mm" '
            f'height="{height * 1000:.17g}mm" viewBox="{left:.17g} {bottom:.17g} '
            f'{width:.17g} {height:.17g}"><path d="{" ".join(paths)}" fill="black" '
            'fill-rule="evenodd"/></svg>')
