"""Reduce triangle meshes to measured LOD tiers with quadric-error edge collapse.

LOD0 is the source geometry, unchanged. Every reduced tier starts from the source
again, keeps original vertex positions and attribute values, never moves an open
boundary, and reports its distance from the source as measured, not as estimated.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from rig_errors import RigError, object_hash, require, slug

try:
    import numpy as np
    from model3d_interchange import export_mesh
    from model3d_topology import _limits
    from rig_mesh_precision import face_vectors
    from rig_models import Geometry, Mesh, validate_geometry
except ImportError:
    if __name__ != '__main__':
        raise
    print(json.dumps(dict(ok=False, error=RigError(
        'MODEL3D_DEPENDENCY', 'Install requirements-rig.txt for LOD generation.', stage='lod').report), indent=2),
        file=sys.stderr)
    raise SystemExit(2)

from model3d_contracts import IDENTIFIER_PATTERN
from model3d_lod_contracts import KIND, MAX_LEVELS, MAX_TRIANGLES, VERSION, triangle_target, validate_lods

RATIOS = (.5, .2)
CREASE_ANGLE = math.radians(35)
# Vertex data that travels with a corner. Normals are rebuilt from the reduced surface instead.
CARRIED = ('COLOR_0', 'TEXCOORD_0', 'TEXCOORD_1')
_TURN = .2          # A collapse may not turn a face by more than acos(.2), about 78 degrees.
_SLIVER = 1e-3      # Twice the area over the summed squared edges; an equilateral triangle has .29.
_SHAPE = 1e-7       # Among equally flat collapses prefer short edges, which keeps triangles compact.
_FLOOR = 4e-3       # The error search stops within this share of the mesh diagonal,
_RELATIVE = .01     # or this share of the error already found, whichever is larger.
_SEARCH = 400_000   # Triangle pieces one direction of the error search may visit.


# Measured topology -----------------------------------------------------------------------------

def _exact_owners(points):
    """Map equal source positions to their first occurrence before any change of scale."""
    _, first, inverse = np.unique(points, axis=0, return_index=True, return_inverse=True)
    return first[inverse.reshape(-1)]


def _distinct_corners(faces):
    """Check each triangle after mapping its corners to exact position owners."""
    return (faces != np.roll(faces, -1, axis=1)).all(axis=1)


def _nearby_owners(points, owner, tolerance):
    """Look up nearby distinct positions and check their distances in meters."""
    unique = np.unique(owner)
    # Cells are far wider than the tolerance, so only a point that shares a cell with another
    # point, or lies within tolerance of one that does, needs the exact comparison.
    cell = 256 * tolerance
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * tolerance
    keys = np.floor((points[unique][:, None] + corners) / cell).astype(np.int64)
    keys = (keys * np.array([73856093, 19349663, 83492791], dtype=np.int64)).sum(axis=2)
    keys.sort(axis=1)
    fresh = np.ones(keys.shape, dtype=bool)
    fresh[:, 1:] = keys[:, 1:] != keys[:, :-1]
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    counts = np.bincount(inverse.reshape(-1), weights=fresh.reshape(-1).astype(float))
    crowded = unique[(counts[inverse.reshape(keys.shape)] > 1).any(axis=1)]
    cells, target = {}, np.arange(len(points))
    for index in crowded.tolist():
        x, y, z = points[index].tolist()
        home = tuple(math.floor(value / tolerance) for value in (x, y, z))
        near = [other for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                for other in cells.get((home[0] + dx, home[1] + dy, home[2] + dz), ())
                if math.dist(points[other], (x, y, z)) <= tolerance]
        if near:
            target[index] = min(near)
        else:
            cells.setdefault(home, []).append(index)
    return target[owner]


def _pairs(faces):
    """Return each edge's incidence count, and the half-edge pairs of two-sided edges."""
    start, end = faces.reshape(-1), np.roll(faces, -1, axis=1).reshape(-1)
    low, high = np.minimum(start, end), np.maximum(start, end)
    order = np.lexsort((high, low))
    changed = np.ones(len(order), dtype=bool)
    changed[1:] = (low[order][1:] != low[order][:-1]) | (high[order][1:] != high[order][:-1])
    first = np.flatnonzero(changed)
    counts = np.diff(np.append(first, len(order)))
    edges = np.stack([low[order][first], high[order][first]], axis=1)
    two = first[counts == 2]
    one, other = order[two], order[two + 1]
    return edges, counts, one, other, start[one] != start[other]


def _fans(faces, one, other):
    """Join matching endpoints across each selected edge, independent of winding."""
    parent = list(range(3 * len(faces)))

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def after(half):
        return half - half % 3 + (half + 1) % 3

    vertices = faces.reshape(-1)
    same = vertices[one] == vertices[other]
    for a, b, aligned in zip(one.tolist(), other.tolist(), same.tolist()):
        start, end = (b, after(b)) if aligned else (after(b), b)
        for x, y in ((a, start), (after(a), end)):
            x, y = find(x), find(y)
            if x != y:
                parent[max(x, y)] = min(x, y)
    return np.array([find(item) for item in range(len(parent))], dtype=np.int64)


def _topology(faces):
    """Measure welded faces: counts, and the vertices whose surroundings form no closed fan."""
    edges, counts, one, other, consistent = _pairs(faces)
    labels = _fans(faces, one, other)
    fans = np.unique(np.stack([faces.reshape(-1), labels], axis=1), axis=0)[:, 0]
    vertices, fan_counts = np.unique(fans, return_counts=True)
    boundary, nonmanifold = edges[counts == 1], edges[counts > 2]
    crossing = edges[counts == 2][~consistent]
    pinched = vertices[fan_counts > 1]
    # Edges with more than two uses have no unique pairing and already count as defects.
    pinched = np.setdiff1d(pinched, nonmanifold)
    locked = np.unique(np.concatenate([boundary.reshape(-1), nonmanifold.reshape(-1),
                                       crossing.reshape(-1), pinched]))
    report = dict(boundary_edges=len(boundary), nonmanifold_edges=len(nonmanifold),
                  inconsistent_winding_edges=len(crossing), pinch_vertices=len(pinched),
                  watertight=len(boundary) == 0, two_manifold=len(nonmanifold) == len(pinched) == 0)
    return report, boundary, locked


# Measured surface error ------------------------------------------------------------------------

def _pair_distance(points, triangles):
    """Squared distance of each point to its own triangle, including edges and slivers."""
    def dot(x, y):
        return np.einsum('ij,ij->i', x, y)

    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    pa, pb, pc = points - a, points - b, points - c
    best = np.minimum(np.minimum(dot(pa, pa), dot(pb, pb)), dot(pc, pc))
    normal = np.cross(b - a, c - a)
    weights = []
    for edge, start, end in ((b - a, pa, pb), (c - b, pb, pc), (a - c, pc, pa)):
        # Project from both ends. Subtracting a whole long edge from
        # the far offset can erase a small distance to its near end.
        left, right = -dot(end, edge), dot(start, edge)
        inside = (left > 0) & (right > 0)
        total = np.where(inside, left + right, 1.)
        gap = (left / total)[:, None] * start + (right / total)[:, None] * end
        best = np.where(inside, np.minimum(best, dot(gap, gap)), best)
        weights.append(dot(np.cross(start, end), normal))

    # Reconstruct a point on the triangle even if the inside test is
    # inaccurate. A distance to the infinite plane alone can be too small.
    wc, wa, wb = weights
    total = wa + wb + wc
    inside = (wa >= 0) & (wb >= 0) & (wc >= 0) & (total > 0)
    total = np.where(inside, total, 1.)
    gap = (wa / total)[:, None] * pa + (wb / total)[:, None] * pb + (wc / total)[:, None] * pc
    return np.where(inside, np.minimum(best, dot(gap, gap)), best)


class _Surface:
    """A balanced box tree over triangles, for nearest-triangle queries in whole arrays."""

    def __init__(self, triangles):
        count = len(triangles)
        low, high, center = triangles.min(axis=1), triangles.max(axis=1), triangles.mean(axis=1)
        self.depth = max(0, (count // 4).bit_length() - 1)
        order = np.arange(count)
        for level in range(self.depth):
            starts = np.arange(2 ** level + 1) * count >> level
            segment = np.repeat(np.arange(2 ** level), np.diff(starts))
            spread = (np.maximum.reduceat(center[order], starts[:-1])
                      - np.minimum.reduceat(center[order], starts[:-1]))
            order = order[np.lexsort((order, center[order, np.argmax(spread, axis=1)[segment]], segment))]
        self.triangles, self.low, self.high = triangles[order], low[order], high[order]
        self.boxes = []
        for level in range(self.depth + 1):
            starts = np.arange(2 ** level + 1) * count >> level
            self.boxes.append((np.minimum.reduceat(low[order], starts[:-1]),
                               np.maximum.reduceat(high[order], starts[:-1])))
        self.starts = starts

    @staticmethod
    def _box(points, boxes, nodes):
        low, high = boxes
        gap = np.maximum(0, np.maximum(low[nodes] - points, points - high[nodes]))
        return np.einsum('ij,ij->i', gap, gap)

    def _leaves(self, points, queries, nodes, best, nearest):
        size = self.starts[nodes + 1] - self.starts[nodes]
        queries = np.repeat(queries, size)
        first = np.repeat(self.starts[nodes] - np.concatenate([[0], np.cumsum(size)[:-1]]), size)
        items = first + np.arange(len(queries))
        near = self._box(points[queries], (self.low, self.high), items) < best[queries]
        queries, items = queries[near], items[near]
        distance = _pair_distance(points[queries], self.triangles[items])
        order = np.lexsort((items, distance, queries))
        lead = order[np.unique(queries[order], return_index=True)[1]]
        better = lead[distance[lead] < best[queries[lead]]]
        best[queries[better]], nearest[queries[better]] = distance[better], items[better]

    def query(self, points):
        """Squared distance to the surface and the nearest triangle, per point."""
        if len(points) > 4096:
            parts = [self.query(points[i:i + 4096]) for i in range(0, len(points), 4096)]
            return tuple(np.concatenate(column) for column in zip(*parts))
        every = np.arange(len(points))
        best, nearest = np.full(len(points), np.inf), np.zeros(len(points), dtype=np.int64)
        node = np.zeros(len(points), dtype=np.int64)
        for level in range(1, self.depth + 1):
            left, right = (self._box(points, self.boxes[level], 2 * node + side) for side in (0, 1))
            node = 2 * node + (right < left)
        self._leaves(points, every, node, best, nearest)
        queries, nodes = every, np.zeros(len(points), dtype=np.int64)
        for level in range(1, self.depth + 1):
            queries = np.repeat(queries, 2)
            nodes = np.repeat(2 * nodes, 2) + np.tile([0, 1], len(nodes))
            keep = self._box(points[queries], self.boxes[level], nodes) < best[queries]
            queries, nodes = queries[keep], nodes[keep]
            if len(queries) > 500_000 and len(points) > 1:
                # Points far from the surface reach most of the tree; answer them in smaller groups.
                half = len(points) // 2
                parts = [self.query(points[:half]), self.query(points[half:])]
                return tuple(np.concatenate(column) for column in zip(*parts))
        for i in range(0, len(queries), 100_000):
            self._leaves(points, queries[i:i + 100_000], nodes[i:i + 100_000], best, nearest)
        return best, nearest


def _directed(triangles, surface, floor):
    """Largest distance found from triangles to a surface, and a bound it cannot exceed."""
    found = bound = 0.
    visited = depth = 0
    magnitude = max(np.abs(triangles).max(), np.abs(surface.triangles).max())
    while len(triangles):
        points, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
        squared, nearest = surface.query(points)
        corner = inverse.reshape(-1, 3)
        distance = np.sqrt(squared)[corner]
        found = max(found, float(distance.max()))
        edges = np.linalg.norm(triangles - np.roll(triangles, -1, axis=1), axis=2)
        # No point of a triangle is farther than longest / sqrt(3) from its closest corner.
        limit = distance.max(axis=1) + edges.max(axis=1) / math.sqrt(3)
        for pick in range(3):
            # Distance to one flat triangle is convex, so its largest value is at a corner.
            target = surface.triangles[nearest[corner[:, pick]]]
            reach = np.max([_pair_distance(triangles[:, i], target) for i in range(3)], axis=0)
            limit = np.minimum(limit, np.sqrt(reach))
        visited += len(triangles)
        unsettled = limit > found + max(floor, _RELATIVE * found)
        if visited + 4 * int(unsettled.sum()) > _SEARCH:
            unsettled[:] = False
        bound = max(bound, float(limit[~unsettled].max(initial=0.)))
        triangles = triangles[unsettled]
        depth += 1
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        triangles = np.concatenate([np.stack(part, axis=1) for part in
                                    ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    # Each candidate uses at most three nonnegative weights divided by
    # their sum. Regardless of projection accuracy, the exact combination
    # is on the target. Allow 32 eps per coordinate for normalization,
    # offsets (at most twice the magnitude), products, sums and the norm.
    # Each midpoint generation adds at most one rounding per coordinate.
    # The absolute floor covers underflow in squared lengths.
    allowance = (32 + depth) * math.sqrt(3) * sys.float_info.epsilon * magnitude + 1e-150
    return found, float(max(found, bound) + allowance)


# Edge collapse ---------------------------------------------------------------------------------

@dataclass
class _Welded:
    """One mesh in unit scale, with shared positions apart from the attributes on its corners."""
    mesh: Mesh
    origin: np.ndarray
    scale: float
    points: np.ndarray      # Unit-scale position of every source vertex.
    owner: np.ndarray       # Source vertex that holds the shared position.
    faces: np.ndarray       # Shared positions of every triangle.
    wedges: np.ndarray      # Source vertex that holds the shared position and attributes.
    source: np.ndarray      # Corners of every source triangle in meters.
    surface: _Surface
    topology: dict
    boundary: np.ndarray
    locked: np.ndarray
    shared: set[int]


@dataclass
class _Source:
    mesh: Mesh
    low: np.ndarray
    scale: float
    local: np.ndarray
    exact: np.ndarray
    faces: np.ndarray
    topology: dict
    boundary: np.ndarray
    locked: np.ndarray


def _referenced_mesh(mesh):
    """Keep source order for tie breaking, even with a shared glTF accessor."""
    triangles = np.asarray(mesh.triangles, dtype=np.intp)
    used = np.unique(triangles)
    if len(used) == len(mesh.positions):
        return mesh
    result = copy.copy(mesh)
    result.positions = np.asarray(mesh.positions)[used]
    result.triangles = np.searchsorted(used, triangles)
    result.attributes = {name: np.asarray(values)[used] for name, values in mesh.attributes.items()}
    return result


def _exact_float64(values, mesh):
    """Keep distinct source values distinct in position and wedge keys."""
    original = np.asarray(values)
    message = 'Positions, UVs and colors must be exactly representable in float64.'
    require(original.dtype.kind in 'iuf', 'MODEL3D_LOD_NUMERIC', message, asset=mesh.id, stage='lod')
    with np.errstate(over='ignore', under='ignore'):
        converted = original.astype(np.float64, copy=False)
        # A 64-bit integer maximum rounds up out of range. A saturating
        # cast back to integer could then appear to round-trip it.
        if original.dtype.kind in 'iu' and original.itemsize == 8:
            require(converted.max() < float(np.iinfo(original.dtype).max), 'MODEL3D_LOD_NUMERIC',
                    message, asset=mesh.id, stage='lod')
        require(np.array_equal(original, converted.astype(original.dtype, copy=False)),
                'MODEL3D_LOD_NUMERIC', message, asset=mesh.id, stage='lod')
    return converted


def _source_topology(mesh):
    """Measure exact source borders before any approximate joins."""
    _check_attributes(mesh)
    mesh = _referenced_mesh(mesh)
    points = _exact_float64(mesh.positions, mesh)
    low = points.min(axis=0)
    with np.errstate(over='ignore', invalid='ignore'):
        scale = float(np.linalg.norm(points.max(axis=0) - low))
        local = (points - low) / scale if scale else points
    require(math.isfinite(scale) and scale > 0 and np.isfinite(local).all()
            and np.abs(points).max() < 1e12 * scale and 1e-9 <= scale <= 1e9, 'MODEL3D_LOD_NUMERIC',
            'A mesh must be between 1e-9 and 1e9 meters across and not far smaller than its distance from the origin.',
            asset=mesh.id, stage='lod')
    exact = _exact_owners(points)
    faces = exact[mesh.triangles]
    valid = _distinct_corners(faces)
    require(valid.any(), 'MODEL3D_LOD_EMPTY', 'Every triangle of the mesh has a repeated position.',
            asset=mesh.id, stage='lod')
    # LOD0 retains every source triangle. Filtering even one here can hide
    # two uses of an edge and make a nonmanifold mesh appear manifold.
    require(valid.all(), 'MODEL3D_LOD_INPUT', 'Each triangle must have three distinct positions.',
            asset=mesh.id, stage='lod')
    return _Source(mesh, low, scale, local, exact, faces, *_topology(faces))


def _shared_borders(sources):
    """On a manifold, a fan split across meshes is open in each of them."""
    if sum(bool(len(source.boundary)) for source in sources) < 2:
        return [()] * len(sources)
    vertices = [np.unique(source.boundary) for source in sources]
    points = np.concatenate([np.asarray(source.mesh.positions, dtype=np.float64)[indices]
                             for source, indices in zip(sources, vertices)])
    _, inverse, counts = np.unique(points, axis=0, return_inverse=True, return_counts=True)
    masks = np.split(counts[inverse.ravel()] > 1, np.cumsum([len(v) for v in vertices[:-1]]))
    return [indices[mask] for indices, mask in zip(vertices, masks)]


def _join_facets(source, tolerance_m, protected, positions):
    """Only stitch split corners that together form a single closed fan."""
    exact, faces = source.exact, source.faces
    boundary, locked = source.boundary, source.locked
    if not tolerance_m or not len(boundary):
        return exact, locked
    candidate = _nearby_owners(positions, exact, tolerance_m)
    if np.array_equal(candidate, exact):
        return exact, locked

    # Only simple border vertices can participate. Never close a short edge
    # of a triangle or attach a loose corner to an existing interior vertex.
    degree = np.bincount(boundary.ravel(), minlength=len(positions))
    rejected = degree != 2
    # Shared edges must remain boundaries, even when stitching would hide both rims.
    if len(protected):
        rejected[protected] = True
    proposed = candidate[faces]
    repeated = proposed == np.roll(proposed, -1, axis=1)
    rejected[faces[repeated]] = True
    blocked = np.zeros(len(positions), dtype=bool)
    blocked[candidate[rejected[exact]]] = True

    # Reject whole groups that would move a border or create a pinch,
    # winding conflict or nonmanifold edge. Undoing a join can expose
    # another border, so recheck once and fall back to exact joins if needed.
    for _ in range(2):
        owner = np.where(blocked[candidate], exact, candidate)
        moved = owner[owner != exact]
        if not len(moved):
            break
        # Recheck after each rollback. Undoing one group can change the
        # orientation of a face that also uses another proposed group.
        joined = owner[faces]
        changed = (joined != faces).any(axis=1)

        before, logs, err_before = face_vectors(positions, faces[changed], with_errors=True)
        after, _, err_after = face_vectors(positions, joined[changed], with_errors=True)
        # Refuse uncertain turns as well as flattened and reversed faces.
        invalid = np.isfinite(logs) & ((before * after).sum(axis=1) <= 3 * (err_before + err_after))
        if invalid.any():
            blocked[joined[changed][invalid]] = True
            continue
        _, _, unsafe = _topology(joined)
        if not np.isin(moved, unsafe).any():
            return owner, unsafe
        blocked[unsafe] = True
    return exact, locked


def _check_attributes(mesh):
    require(not mesh.morphs and not mesh.morph_defaults and 'TANGENT' not in mesh.attributes, 'MODEL3D_LOD_ATTRIBUTE',
            'Morph targets and tangents cannot be carried through normal rebuilding.', asset=mesh.id, stage='lod',
            correction='Remove them, or rebuild tangents from the normals and UVs of the finished levels.')


def _meter_points(mesh, low, scale):
    # Keep distances in meters. Only subtract a large common offset on
    # axes where the whole source interval lies within a factor of two
    # of its minimum, so subtraction is exact (Sterbenz's lemma).
    offset = np.where(np.abs(low) >= 2 * scale, low, 0.)
    return np.asarray(mesh.positions, dtype=np.float64) - offset


def _prepare(mesh, weld_tolerance, source_info=None, protected=()):
    source_info = source_info or _source_topology(mesh)
    mesh = source_info.mesh
    low, scale, local = source_info.low, source_info.scale, source_info.local
    faces = source_info.faces
    topology, boundary = source_info.topology, source_info.boundary
    tolerance_m = min(weld_tolerance, 1e-5 * scale)
    # Meter coordinates are at most three diagonals from zero. Dividing
    # by 256 tolerances must fit signed int64 even at the grid corners.
    require(not weld_tolerance or tolerance_m / scale >= 2.**-68, 'MODEL3D_LOD_POLICY',
            'Weld tolerance is too small for this mesh. Increase it or use zero for exact joins.', stage='lod')
    positions = _meter_points(mesh, low, scale)
    owner, locked = _join_facets(source_info, tolerance_m, protected, positions)
    names = [name for name in CARRIED if name in mesh.attributes]
    keys = np.concatenate([owner[:, None].astype(np.float64),
                           *(_exact_float64(mesh.attributes[name], mesh) for name in names)], axis=1)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    wedge = first[inverse.reshape(-1)]
    source = positions[mesh.triangles]
    return _Welded(mesh, low, scale, local, owner, owner[faces], wedge[mesh.triangles], source,
                   _Surface(source), topology, boundary, locked, set(map(int, protected)))


def _quadrics(data, seam_weight):
    """Return area-weighted plane quadrics and per-channel seam incidence."""
    faces, points = data.faces, data.points
    corners = points[faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.sqrt((cross * cross).sum(axis=1))
    normal = cross / np.where(length > 0, length, 1)[:, None]
    # Unit-scale crosses have O(epsilon) absolute error. Recover direction
    # and area from the source when that can cost half the significant bits.
    small = length <= math.sqrt(sys.float_info.epsilon)
    if small.any():
        vectors, logs = face_vectors(np.asarray(data.mesh.positions), faces[small])
        size = np.hypot.reduce(vectors, axis=1)
        normal[small] = vectors / np.where(size > 0, size, 1)[:, None]
        with np.errstate(under='ignore'):
            length[small] = size * np.exp(logs - 2 * math.log(data.scale))
    result = np.zeros((len(points), 11))

    def add(vertices, planes, origins, weights):
        plane = np.concatenate([planes, -(planes * origins).sum(axis=1)[:, None]], axis=1)
        rows = [plane[:, i] * plane[:, j] * weights for i in range(4) for j in range(i, 4)] + [weights]
        rows = np.stack(rows, axis=1)
        for column in vertices.T:
            np.add.at(result, column, rows)

    add(faces, normal, corners[:, 0], length / 2)
    _, _, one, other, consistent = _pairs(faces)
    one, other = one[consistent], other[consistent]
    wedges = data.wedges.reshape(-1)
    after = lambda half: half - half % 3 + (half + 1) % 3
    seam = (wedges[one] != wedges[after(other)]) | (wedges[after(one)] != wedges[other])
    if seam_weight and seam.any():
        for half in (one[seam], other[seam]):
            ends = np.stack([faces.reshape(-1)[half], faces.reshape(-1)[after(half)]], axis=1)
            edge = points[ends[:, 1]] - points[ends[:, 0]]
            squared = (edge * edge).sum(axis=1)
            side = np.cross(edge, normal[half // 3])
            size = np.sqrt((side * side).sum(axis=1))
            add(ends, side / np.where(size > 0, size, 1)[:, None], points[ends[:, 0]],
                np.where(size > 0, squared * seam_weight, 0))
    # A continuous fan is cut into sectors by the seamed spokes, even
    # when disconnected sectors reuse the same value. Count each channel
    # separately so a second chart cannot hide a junction.
    fixed = np.zeros(len(points), dtype=bool)
    channels = np.zeros(len(points), dtype=np.uint8)
    tips = np.zeros_like(channels)
    if seam.any():
        left, right = one[seam], other[seam]
        starts, ends = faces.ravel()[left], faces.ravel()[right]
        for index, name in enumerate(CARRIED):
            if name not in data.mesh.attributes:
                continue
            values = np.asarray(data.mesh.attributes[name])
            at_start = (values[wedges[left]] != values[wedges[after(right)]]).any(axis=1)
            at_end = (values[wedges[right]] != values[wedges[after(left)]]).any(axis=1)
            split = at_start | at_end
            degree = np.bincount(np.concatenate([starts[split], ends[split]]), minlength=len(points))
            fixed |= degree > 2
            # A single spoke can end without a split at this vertex.
            # Two such spokes still make a seam that crosses the fan.
            bit = 1 << index
            channels[degree > 0] |= bit
            tips[degree == 1] |= bit
    return result, fixed, channels.tolist(), tips.tolist()


def _uv_orientation(p, q, r):
    """Sign of the UV determinant, including nearly collinear charts."""
    left = (q[0] - p[0]) * (r[1] - p[1])
    right = (q[1] - p[1]) * (r[0] - p[0])
    det = left - right
    # Allow for two subtractions per product and rounding in the products
    # and difference. Underflow, overflow and cancellation take the exact path.
    if abs(det) > 8 * sys.float_info.epsilon * (abs(left) + abs(right)) + sys.float_info.min:
        return 1 if det > 0 else -1
    if p == q or p == r or q == r:
        return 0
    (x, y), (u, v), (s, t) = (map(Fraction, point) for point in (p, q, r))
    exact = (u - x) * (t - y) - (v - y) * (s - x)
    return (exact > 0) - (exact < 0)


def _collapse(data, target, limit, seam_weight):
    """Collapse vertices onto neighbors, cheapest first, until target faces remain.

    Only a vertex inside the surface is ever removed, and only onto an existing neighbor, so
    boundaries, positions and attribute values stay exact. Returns shared and wedge faces.
    """
    matrices, fixed, channels, tips = _quadrics(data, seam_weight)
    quadrics = matrices.tolist()
    del matrices
    points = data.points.tolist()
    positions = np.asarray(data.mesh.positions, dtype=np.float64).tolist()
    faces, wedges = data.faces.tolist(), data.wedges.tolist()
    alive = [True] * len(faces)
    incident = [[] for _ in points]
    for index, face in enumerate(faces):
        for vertex in face:
            incident[vertex].append(index)
    movable = [bool(item) for item in incident]
    for vertex in data.locked.tolist() + np.flatnonzero(fixed).tolist():
        movable[vertex] = False
    attributes = {name: np.asarray(data.mesh.attributes[name], dtype=np.float64).tolist()
                  for name in CARRIED if name in data.mesh.attributes}
    channel_values = [(1 << index, attributes[name]) for index, name in enumerate(CARRIED) if name in attributes]
    charts = [values for name, values in attributes.items() if name.startswith('TEXCOORD_')]
    stamp = [0] * len(points)
    limit *= limit
    remaining, heap = len(faces), []

    def push(u, v):
        if not movable[u]:
            return
        x, y, z = points[v]
        a, b = quadrics[u], quadrics[v]
        xx, xy, xz, xw, yy, yz, yw, zz, zw, ww, weight = [p + q for p, q in zip(a, b)]
        cost = max(0., x * (xx * x + 2 * (xy * y + xz * z + xw)) + y * (yy * y + 2 * (yz * z + yw))
                   + z * (zz * z + 2 * zw) + ww)
        if cost <= limit * weight:
            p, q, r = points[u]
            squared = (x - p) ** 2 + (y - q) ** 2 + (z - r) ** 2
            heapq.heappush(heap, (cost + _SHAPE * weight * squared, squared, u, v, stamp[u], stamp[v]))

    def cross(p, q, r):
        ax, ay, az = q[0] - p[0], q[1] - p[1], q[2] - p[2]
        bx, by, bz = r[0] - p[0], r[1] - p[1], r[2] - p[2]
        return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx

    def quality(face, area):
        p, q, r = (positions[i] for i in face)
        total = math.dist(p, q) ** 2 + math.dist(q, r) ** 2 + math.dist(r, p) ** 2
        return area / total if total else 0.

    def allowed(u, v):
        """Return the replacement faces and wedges when removing u keeps a valid surface."""
        # A tip can move through a chart interior. Attaching it to a rim
        # or another seam in the same channel can disconnect that chart.
        if tips[u] and (not movable[v] or tips[u] & channels[v]):
            return None
        around_u, around_v = incident[u], incident[v]
        shared = [f for f in around_u if v in faces[f]]
        if len(shared) != 2:
            return None
        # A continuing seam can move only across a split edge in that
        # channel. The wedge checks below require both ends to keep the split.
        continuing = channels[u] & ~tips[u]
        if continuing:
            first, second = (wedges[f][faces[f].index(u)] for f in shared)
            if any(continuing & bit and values[first] == values[second] for bit, values in channel_values):
                return None
        common = {i for f in around_u for i in faces[f]} & {i for f in around_v for i in faces[f]}
        if len(common) != 4:
            return None
        # Open fans are locked, so u is interior. On a manifold the only
        # neighbors missing from the local link check are across the rim
        # at v. Never add a diagonal another mesh could also use.
        if v in data.shared and any(i in data.shared and i not in common
                                    for f in around_u for i in faces[f]):
            return None
        a, b = common - {u, v}
        # A triangular rim already has all its edges. The opposite face
        # may belong to another material, invisible to incident[v].
        if (any(a in faces[f] and b in faces[f] for f in around_u)
                and ((v in data.shared and a in data.shared and b in data.shared)
                     or any(a in faces[f] and b in faces[f] for f in around_v))):
            return None
        moves = {}
        for f in shared:
            face, wedge = faces[f], wedges[f]
            # The sector on this side must continue across at least one
            # adjacent edge. The same values elsewhere in the fan may
            # belong to a disconnected sector at v or the opposite corner.
            if attributes:
                opposite = a if a in face else b
                group = wedge[face.index(opposite)]
                if not any(g != f and opposite in faces[g]
                           and wedges[g][faces[g].index(opposite)] == group
                           and wedges[g][faces[g].index(vertex)] == wedge[face.index(vertex)]
                           for vertex in (u, v) for g in incident[vertex]):
                    return None
            here, there = wedge[face.index(u)], wedge[face.index(v)]
            if moves.setdefault(here, there) != there:
                return None
        if len(moves) == 2:
            # Preserve the split in each channel, even if another channel
            # still distinguishes the two destination wedges.
            (p, q), (r, s) = moves.items()
            if any((values[p] == values[r]) != (values[q] == values[s]) for values in attributes.values()):
                return None
        result = []
        for f in around_u:
            if f in shared:
                continue
            face, wedge = faces[f], wedges[f]
            slot = face.index(u)
            if wedge[slot] not in moves:
                return None
            moved, corner = list(face), list(wedge)
            moved[slot], corner[slot] = v, moves[wedge[slot]]
            # Subtract neighbors directly in meters. Unit coordinates
            # can lose a small altitude against a distant mesh minimum.
            before = cross(*(positions[i] for i in face))
            now = cross(*(positions[i] for i in moved))
            old, new = math.hypot(*before), math.hypot(*now)
            # Normalize first: the product of two nonzero areas can underflow.
            if not old or not new:
                return None
            if sum((a / old) * (b / new) for a, b in zip(before, now)) < _TURN:
                return None
            # Below the rounding noise of a cross product, neither
            # direction is reliable enough to authorize a collapse.
            old_quality = quality(face, old)
            if old_quality <= 32 * sys.float_info.epsilon or quality(moved, new) < min(_SLIVER, old_quality):
                return None
            for chart in charts:
                first = _uv_orientation(*(chart[i] for i in wedge))
                if first and first != _uv_orientation(*(chart[i] for i in corner)):
                    return None  # The texture would fold over or vanish.
            result.append((f, moved, corner))
        return shared, result

    edges = _pairs(data.faces)[0]
    queue_limit = 4 * len(edges)
    for a, b in edges.tolist():
        push(a, b)
        push(b, a)
    del edges
    while heap and remaining > target:
        _, _, u, v, su, sv = heapq.heappop(heap)
        if stamp[u] != su or stamp[v] != sv:
            continue
        change = allowed(u, v)
        if change is None:
            continue
        shared, moved = change
        for f in shared:
            alive[f] = False
            for vertex in faces[f]:
                if vertex != u:
                    incident[vertex].remove(f)
        for f, face, wedge in moved:
            faces[f], wedges[f] = face, wedge
            incident[v].append(f)
        incident[u] = []
        movable[u] = False
        remaining -= 2
        quadrics[v] = [p + q for p, q in zip(quadrics[u], quadrics[v])]
        channels[v] |= channels[u]
        tips[v] |= tips[u]
        stamp[u] += 1
        stamp[v] += 1
        # Repeated moves into a hub can bury many obsolete high-cost
        # entries. Keep only live candidates before adding another batch.
        neighbors = {i for f in incident[v] for i in faces[f]} - {v}
        if len(heap) + 2 * len(neighbors) > queue_limit:
            heap[:] = [item for item in heap
                       if stamp[item[2]] == item[4] and stamp[item[3]] == item[5]]
            heapq.heapify(heap)
        for other in sorted(neighbors):
            push(v, other)
            push(other, v)
    keep = [f for f in range(len(faces)) if alive[f]]
    return np.array([faces[f] for f in keep], dtype=np.int64), np.array([wedges[f] for f in keep], dtype=np.int64)


# Output meshes ---------------------------------------------------------------------------------

def split_normals_by_angle(mesh, angle_rad=CREASE_ANGLE):
    """Return a copy with corner-angle weighted normals, split where faces meet more sharply.

    Vertices at the same position share a normal across UV seams. Morphs and tangents are refused.
    """
    _check_attributes(mesh)
    require(type(angle_rad) in (int, float) and 0 <= angle_rad <= math.pi, 'MODEL3D_LOD_POLICY',
            'The crease angle must be between 0 and pi radians.', stage='lod')
    mesh = _referenced_mesh(mesh)
    points = np.asarray(mesh.positions)
    faces = _exact_owners(points)[mesh.triangles]
    cross, logs = face_vectors(points, faces)
    size = np.hypot.reduce(cross, axis=1)
    normal = cross / np.where(size > 0, size, 1)[:, None]
    # Pair only measurable faces. Keep the original corner numbers so
    # zero-area faces receive independent fallback normals below.
    measurable = size > 0
    if measurable.all():
        _, _, one, other, consistent = _pairs(faces)
    else:
        _, _, one, other, consistent = _pairs(faces[measurable])
        corners = np.flatnonzero(np.repeat(measurable, 3))
        one, other = corners[one], corners[other]
    smooth = consistent
    if angle_rad < math.pi:
        first, second = normal[one // 3], normal[other // 3]
        # A cosine tolerance widens near both ends of the angular range.
        sine = np.hypot.reduce(np.cross(first, second), axis=1)
        angles = np.arctan2(sine, (first * second).sum(axis=1))
        smooth = consistent & (angles < math.pi) & (angles <= angle_rad + 1e-9)
    labels = _fans(faces, one[smooth], other[smooth])
    total = np.zeros((len(labels), 3))
    weights = np.zeros(len(labels))
    corners = points[faces].astype(np.longdouble)

    def scaled_edge(i, j):
        edge = corners[:, j] - corners[:, i]
        scale = np.max(np.abs(edge), axis=1)
        scale[scale == 0] = 1
        return np.asarray(edge / scale[:, None], dtype=np.float64), np.asarray(np.log(scale), dtype=np.float64)

    for i in range(3):
        a, log_a = scaled_edge(i, (i + 1) % 3)
        b, log_b = scaled_edge(i, (i + 2) % 3)
        # Restore the robust cross magnitude at the same scale as the
        # dot product, even when a direct cross would cancel to zero.
        with np.errstate(under='ignore'):
            area = size * np.exp(logs - log_a - log_b)
        angle = np.arctan2(area, (a * b).sum(axis=1))
        group = labels.reshape(-1, 3)[:, i]
        np.add.at(total, group, normal * angle[:, None])
        np.add.at(weights, group, np.where(size > 0, angle, 0.))
    length = np.hypot.reduce(total, axis=1)
    stable = length > 1e-9 * weights
    total[stable] /= length[stable, None]
    # Opposing contributions can cancel. Use the first valid incident face,
    # reserving the arbitrary unit vector for fans with no direction.
    fallback = ~stable[labels] & np.repeat(size > 0, 3)
    total[~stable] = [0., 1., 0.]
    if fallback.any():
        groups, first = np.unique(labels[fallback], return_index=True)
        total[groups] = normal[np.flatnonzero(fallback)[first] // 3]
    keys = np.stack([np.asarray(mesh.triangles, dtype=np.intp).reshape(-1), labels], axis=1)
    _, seen, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(seen))  # Number vertices in the order the triangles use them.
    chosen = np.sort(seen)
    vertices = keys[chosen, 0]
    result = copy.copy(mesh)
    result.positions = np.array(mesh.positions)[vertices]
    result.triangles = rank[inverse.reshape(-1)].reshape(-1, 3).astype(np.int64)
    result.attributes = {name: np.array(values)[vertices] for name, values in mesh.attributes.items()}
    result.attributes['NORMAL'] = total[labels[chosen]]
    return result


def _rebuild(data, faces, wedges, crease):
    used, triangles = np.unique(wedges, return_inverse=True)
    position = np.empty(len(data.points), dtype=np.int64)
    position[wedges.reshape(-1)] = faces.reshape(-1)
    mesh = copy.copy(data.mesh)
    mesh.morphs, mesh.morph_defaults = {}, {}
    mesh.positions = np.asarray(data.mesh.positions)[position[used]]
    mesh.triangles = triangles.reshape(-1, 3).astype(np.int64)
    mesh.attributes = {name: np.asarray(data.mesh.attributes[name])[used]
                       for name in CARRIED if name in data.mesh.attributes}
    return split_normals_by_angle(mesh, crease)


def _measure(data, mesh, limit):
    """Compare one reduced mesh with its source: topology, boundary and surface distance."""
    points = _meter_points(mesh, data.origin, data.scale)
    faces = _exact_owners(np.asarray(mesh.positions))[mesh.triangles]
    topology, boundary, _ = _topology(faces)
    corners = points[mesh.triangles]
    floor = min(_FLOOR, limit / 4) * data.scale
    forward = _directed(data.source, _Surface(corners), floor)
    backward = _directed(corners, data.surface, floor)

    def outline(positions, edges):
        return Counter(tuple(sorted(map(tuple, pair))) for pair in (positions[edges] + 0.).tolist())

    preserved = outline(np.asarray(mesh.positions), boundary) == outline(np.asarray(data.mesh.positions), data.boundary)
    return dict(topology, open_boundary_preserved=preserved,
                max_error_m=max(forward[0], backward[0]),
                error_bound_m=max(forward[1], backward[1]))


def _qem_level(data, ratio, settings):
    """Simplify one mesh; tighten the estimate until the proven error is inside the limit."""
    target, bound = triangle_target(len(data.mesh.triangles), ratio), settings['max_error_ratio']
    estimate = bound
    while True:
        mesh = _rebuild(data, *_collapse(data, target, estimate, settings['seam_weight']), settings['crease_angle_rad'])
        measured = _measure(data, mesh, bound)
        if measured['error_bound_m'] <= bound * data.scale:
            return mesh, measured
        # The estimate is an average over planes, so the true distance can exceed it.
        require(estimate > 1e-7, 'MODEL3D_LOD_QUALITY', 'The error limit is too small to verify for this mesh.',
                asset=mesh.id, stage='lod', expected=bound * data.scale, observed=measured['error_bound_m'],
                correction='Raise the error limit.')
        estimate = estimate / 2 if estimate > bound / 64 else 1e-7


# Optional Blender backend ----------------------------------------------------------------------

def _blender_level(meshes, ratio, settings, executable, timeout):
    """Run Blender's Decimate modifier on every welded mesh in one headless process."""
    from rig_blender import find_blender
    try:
        blender = find_blender(executable)
    except RigError as exc:
        raise RigError('MODEL3D_LOD_BLENDER', 'Install Blender 4.5 LTS and set HATCH_BLENDER or --blender to its file.',
                       stage='lod') from exc
    with tempfile.TemporaryDirectory(prefix='model3d-lod-') as temporary:
        root = Path(temporary)
        arrays = {'count': np.array(len(meshes))}
        for index, data in enumerate(meshes):
            used, faces = np.unique(data.faces, return_inverse=True)
            arrays[f'{index}.points'] = data.points[used]
            arrays[f'{index}.faces'] = faces.reshape(-1, 3)
            target = triangle_target(len(data.mesh.triangles), ratio)
            arrays[f'{index}.ratio'] = np.array(min(1., target / len(data.faces)))
            for name in CARRIED:
                if name in data.mesh.attributes:
                    values = np.asarray(data.mesh.attributes[name], np.float64)
                    arrays[f'{index}.{name}'] = values[data.wedges.reshape(-1)]
        np.savez(root / 'input.npz', **arrays)
        command = [blender, '--background', '--factory-startup', '--disable-autoexec', '--python-exit-code', '1',
                   '--python', str(Path(__file__).with_name('model3d_lod_worker.py')), '--',
                   str(root / 'input.npz'), str(root / 'output.npz')]
        try:
            code = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout).returncode
        except subprocess.TimeoutExpired as exc:
            raise RigError('MODEL3D_LOD_BLENDER', 'Blender exceeded the configured time limit.', stage='lod',
                           retryable=True) from exc
        except OSError as exc:
            raise RigError('MODEL3D_LOD_BLENDER', 'The selected Blender file cannot be run.', stage='lod') from exc
        require(code == 0 and (root / 'output.npz').is_file(), 'MODEL3D_LOD_BLENDER',
                'Blender stopped before writing its result.', stage='lod', observed=code)
        with np.load(root / 'output.npz', allow_pickle=False) as output:
            result = {name: output[name] for name in output.files}
    version = str(result['version'])
    levels = []
    for index, data in enumerate(meshes):
        faces = result[f'{index}.faces']
        require(len(faces) > 0, 'MODEL3D_LOD_BLENDER', 'Blender removed the whole mesh.',
                asset=data.mesh.id, stage='lod')
        names = [name for name in CARRIED if name in data.mesh.attributes]
        columns = [faces.reshape(-1, 1).astype(np.float64), *(result[f'{index}.{name}'] for name in names)]
        _, first, inverse = np.unique(np.concatenate(columns, axis=1), axis=0, return_index=True, return_inverse=True)
        mesh = copy.copy(data.mesh)
        mesh.positions = result[f'{index}.points'][faces.reshape(-1)[first]] * data.scale + data.origin
        mesh.triangles = inverse.reshape(-1, 3).astype(np.int64)
        # Blender uses float32. Distinct indices can coincide after the round trip to meters.
        corners = _exact_owners(mesh.positions)[mesh.triangles]
        require(_distinct_corners(corners).all(), 'MODEL3D_LOD_BLENDER',
                'Blender returned a triangle with a repeated position.', asset=mesh.id, stage='lod')
        mesh.attributes = {name: result[f'{index}.{name}'][first] for name in names}
        mesh = split_normals_by_angle(mesh, settings['crease_angle_rad'])
        measured = _measure(data, mesh, settings['max_error_ratio'])
        require(measured['error_bound_m'] <= settings['max_error_ratio'] * data.scale, 'MODEL3D_LOD_QUALITY',
                'Blender moved the surface farther than the error limit.', asset=mesh.id, stage='lod',
                expected=settings['max_error_ratio'] * data.scale, observed=measured['error_bound_m'],
                correction='Raise the ratio or the error limit, or use the qem backend, which stops at the limit.')
        levels.append((mesh, measured))
    return levels, version


# Public API ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LodChain:
    """Geometry per level, LOD0 first, and the matching measurements without file records."""
    levels: tuple[Geometry, ...]
    record: dict
    _digest: str


def _chain_digest(levels, record):
    """Bind the measurements to the geometry and appearance of every level."""
    digest = hashlib.sha256(object_hash(record).encode('ascii'))
    for geometry in levels:
        images = [(image.name, image.mime_type, hashlib.sha256(image.data).hexdigest()) for image in geometry.images]
        digest.update(object_hash([len(geometry.meshes), geometry.materials, geometry.textures,
                                   geometry.samplers, geometry.extensions_used, images]).encode('ascii'))
        for mesh in geometry.meshes:
            _check_attributes(mesh)
            names = sorted(mesh.attributes)
            digest.update(object_hash([mesh.id, mesh.name, mesh.region, mesh.source_node,
                                       int(mesh.material), names]).encode('ascii'))
            for values in (mesh.positions, mesh.triangles, *(mesh.attributes[key] for key in names)):
                array = np.ascontiguousarray(values)
                digest.update(object_hash([array.shape, array.dtype.str]).encode('ascii'))
                digest.update(array)
    return digest.hexdigest()


def _number(value, low, high, message):
    require(type(value) in (int, float) and low <= value <= high, 'MODEL3D_LOD_POLICY', message, stage='lod')
    return float(value)


def generate_lods(geometry, *, ratios=RATIOS, crease_angle_rad=CREASE_ANGLE, seam_weight=1., weld_tolerance_m=1e-6,
                  max_error_ratio=.05, backend='qem', blender=None, limits=None):
    """Return LOD0, which is the given geometry, and one measured reduced level per ratio.

    A ratio is the share of each mesh's triangles to keep. A level stops early, with
    target_met false, when the candidate queue runs out before reaching the target.
    The error bound must fit within max_error_ratio of each mesh diagonal.
    """
    limits = _limits(limits)
    require(isinstance(geometry, Geometry), 'MODEL3D_LOD_INPUT', 'Expected native geometry.', stage='lod')
    require(all(isinstance(mesh.id, str) for mesh in geometry.meshes), 'MODEL3D_LOD_INPUT',
            'Mesh IDs must be strings.', stage='lod')
    validate_geometry(geometry, limits)
    require(isinstance(ratios, (list, tuple)) and 1 <= len(ratios) < MAX_LEVELS
            and all(type(value) in (int, float) and 0 < value < 1 for value in ratios)
            and all(a > b for a, b in zip(ratios, ratios[1:])), 'MODEL3D_LOD_POLICY',
            'Give one to seven decreasing ratios between 0 and 1.', stage='lod')
    require(backend in ('qem', 'blender'), 'MODEL3D_LOD_POLICY', 'Choose the qem or blender backend.', stage='lod')
    settings = dict(
        crease_angle_rad=_number(crease_angle_rad, 0, math.pi, 'The crease angle must be between 0 and pi radians.'),
        weld_tolerance_m=_number(weld_tolerance_m, 0, 1, 'The weld tolerance must be between 0 and 1 meter.'),
        max_error_ratio=_number(max_error_ratio, 1e-3, 1, 'The error limit must be between 0.001 and 1.'),
        seam_weight=_number(seam_weight, 0, 1e6, 'The seam weight must be between 0 and 1000000.')
        if backend == 'qem' else None)
    require(geometry.triangle_count <= MAX_TRIANGLES, 'RIG_LIMIT_TRIANGLES', 'Too many triangles for LOD generation.',
            stage='lod', expected=MAX_TRIANGLES, observed=geometry.triangle_count)
    # A 200,000-triangle sphere peaks near 600 MB, Python included.
    require(geometry.triangle_count * 3500 + geometry.vertex_count * 600 <= limits['memory_bytes'], 'RIG_LIMIT_MEMORY',
            'LOD generation would exceed the memory budget.', stage='lod')
    sources = [_source_topology(mesh) for mesh in geometry.meshes]
    shared = _shared_borders(sources)
    meshes = [_prepare(mesh, settings['weld_tolerance_m'], source, protected)
              for mesh, source, protected in zip(geometry.meshes, sources, shared)]
    del sources, shared
    levels, records = [geometry], []
    tool = dict(name='creative-studio', version=VERSION)

    def record(ratio, parts):
        entries = []
        for data, (mesh, measured) in zip(meshes, parts):
            source, triangles = len(data.mesh.triangles), len(mesh.triangles)
            entries.append(dict(mesh=mesh.id, vertices=len(mesh.positions), triangles=triangles,
                                target_met=triangles <= triangle_target(source, ratio), **measured))
        triangles = sum(item['triangles'] for item in entries)
        records.append(dict(level=len(records), target_ratio=float(ratio),
                            triangle_ratio=triangles / geometry.triangle_count,
                            vertices=sum(item['vertices'] for item in entries), triangles=triangles,
                            target_met=all(item['target_met'] for item in entries),
                            max_error_m=max(item['max_error_m'] for item in entries),
                            error_bound_m=max(item['error_bound_m'] for item in entries), meshes=entries))

    previous = [(mesh, dict(data.topology, open_boundary_preserved=True, max_error_m=0., error_bound_m=0.))
                for mesh, data in zip(geometry.meshes, meshes)]
    record(1, previous)
    for ratio in ratios:
        if backend == 'qem':
            parts = [_qem_level(data, ratio, settings) for data in meshes]
        else:
            parts, version = _blender_level(meshes, ratio, settings, blender, limits['timeout_seconds'])
            tool = dict(name='blender', version=version)
        # Independent retries can stop earlier at a coarser target.
        parts = [old if len(new[0].triangles) > len(old[0].triangles) else new
                 for old, new in zip(previous, parts)]
        previous = parts
        record(ratio, parts)
        level = copy.copy(geometry)
        level.meshes = [mesh for mesh, _ in parts]
        validate_geometry(level, limits)
        levels.append(level)
    result = dict(backend=backend, tool=tool, settings=settings, levels=records)
    return LodChain(tuple(levels), result, _chain_digest(levels, result))


def _new_directory(destination, name):
    """Check the record ID and the destination; return the destination in its resolved parent."""
    require(isinstance(name, str) and re.fullmatch(IDENTIFIER_PATTERN, name) is not None, 'MODEL3D_LOD_POLICY',
            'The ID needs 1 to 128 letters, digits, dots, colons, hyphens or underscores.', stage='lod')
    destination = Path(destination).absolute()
    destination = destination.parent.resolve(strict=True) / destination.name
    require(not os.path.lexists(destination), 'MODEL3D_EXPORT_EXISTS', 'The destination must not exist.', stage='lod')
    return destination


def export_lods(chain, destination, *, name, version='1.0.0', format='glb', source_snapshot=None, limits=None):
    """Publish lod0, lod1, ... folders and lods.json as one new directory; return the record.

    Paths in the record are relative to the directory. With a source snapshot, the original
    file bytes are kept below lod0/source.
    """
    from atomic_publish import _rename_no_replace
    require(isinstance(chain, LodChain), 'MODEL3D_LOD_INPUT', 'Expected a generated LOD chain.', stage='lod')
    require(_chain_digest(chain.levels, chain.record) == chain._digest, 'MODEL3D_LOD_INPUT',
            'The geometry or measurements changed. Generate the levels again before export.', stage='lod')
    destination = _new_directory(destination, name)
    stage = Path(tempfile.mkdtemp(prefix='.model3d-lod-', dir=destination.parent))
    try:
        def payload(path):
            data = (stage / path).read_bytes()
            return dict(path=path, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))

        levels = []
        for index, (geometry, measured) in enumerate(zip(chain.levels, chain.record['levels'])):
            export_mesh(geometry, stage / f'lod{index}', format=format, limits=limits,
                        source_snapshot=None if index else source_snapshot, preserve_coincidence=True)
            levels.append(dict(measured, file=payload(f'lod{index}/model.{format}')))
        entry = source_snapshot.provenance['source_entry'] if source_snapshot is not None else None
        record = validate_lods(dict(
            schema_version=1, kind=KIND, id=name, version=version,
            source=payload('lod0/source/' + entry) if entry else None, backend=chain.record['backend'],
            tool=chain.record['tool'], settings=chain.record['settings'], levels=levels))
        (stage / 'lods.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8',
                                         newline='\n')
        _rename_no_replace(stage, destination)
        return record
    finally:
        if stage.exists():
            shutil.rmtree(stage)


class _LodParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse includes raw argument values and option names in its messages.
        raise RigError('MODEL3D_LOD_POLICY', 'Invalid command arguments. See --help for usage.', stage='lod')


@np.errstate(over='raise', invalid='raise', divide='raise')
def main(argv=None):
    parser = _LodParser(description='Write measured LOD tiers of one unrigged model.', allow_abbrev=False)
    parser.add_argument('--file', required=True, help='GLB, glTF or OBJ model, or a packed .blend file.')
    parser.add_argument('--destination', required=True, help='New directory for the levels; never replaced.')
    parser.add_argument('--id', help='Identifier of the LOD record (default: from the file name).')
    parser.add_argument('--scale', type=float, default=1., help='Meters per source unit.')
    parser.add_argument('--format', choices=['glb', 'gltf', 'obj'], default='glb')
    parser.add_argument('--ratios', type=float, nargs='+', default=list(RATIOS),
                        help='Share of triangles per reduced level.')
    parser.add_argument('--crease-angle-deg', type=float, default=35.,
                        help='Split normals where faces meet more sharply.')
    parser.add_argument('--seam-weight', type=float, default=1.,
                        help='How strongly UV and color seams keep their shape.')
    parser.add_argument('--weld-tolerance', type=float, default=1e-6, help='Meters within which vertices are merged.')
    parser.add_argument('--max-error-ratio', type=float, default=.05,
                        help='Error limit as a share of each mesh diagonal.')
    parser.add_argument('--backend', choices=['qem', 'blender'], default='qem')
    parser.add_argument('--blender', help='Blender file; default HATCH_BLENDER, then PATH.')
    operation = 'prepare'
    try:
        args = parser.parse_args(argv)
        from rig_source_snapshot import import_snapshot
        name = slug(Path(args.file).stem) if args.id is None else args.id
        _new_directory(args.destination, name)  # Fail before the slow part.
        operation = 'import'
        with import_snapshot(args.file, scale=args.scale, blender=args.blender) as snapshot:
            operation = 'generate'
            model = snapshot.model
            require(model.skeleton is None and not model.weights and not model.clips
                    and not model.report.get('blender', {}).get('assigned_animation'), 'MODEL3D_LOD_ATTRIBUTE',
                    'Skinned or animated models need a skin-aware simplifier.', stage='lod')
            chain = generate_lods(model.geometry, ratios=args.ratios,
                                  crease_angle_rad=math.radians(args.crease_angle_deg), seam_weight=args.seam_weight,
                                  weld_tolerance_m=args.weld_tolerance, max_error_ratio=args.max_error_ratio,
                                  backend=args.backend, blender=args.blender)
            operation = 'export'
            record = export_lods(chain, args.destination, name=name, format=args.format, source_snapshot=snapshot)
        print(json.dumps(record, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        report = exc.report
        # Shared adapters can include paths, attribute names and worker output
        # in any detail field, including the human-readable message.
        if operation == 'import' or report['stage'] != 'lod':
            report = RigError(report['code'], f'Could not {operation} the model.', stage='lod',
                              retryable=report['retryable']).report
        else:
            report = dict(report, asset=None)
    except FloatingPointError:
        report = RigError('MODEL3D_LOD_NUMERIC', 'Model data exceeds the numeric range.', stage='lod').report
    except ImportError:
        report = RigError('MODEL3D_DEPENDENCY', 'Install requirements-rig.txt, and Pillow for textured models.',
                          stage='lod').report
    except (OSError, RuntimeError, UnicodeError):
        # Filesystem and encoding errors can include local paths or source text.
        report = RigError('MODEL3D_IO', 'Cannot read the model or write the destination.', stage='lod').report
    print(json.dumps(dict(ok=False, error=report), indent=2), file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
