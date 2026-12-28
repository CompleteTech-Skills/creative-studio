"""Propose unreviewed revolute axes from nearby cylindrical mesh vertices.

Positions are in metres in the common Geometry coordinate frame. Each mesh is
considered one part. This is a conservative heuristic, not a joint contract;
complex surfaces, partial arcs and sampled meshes may produce no candidate.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import itertools
import math

import numpy as np


_MIN_ALIGNMENT = math.cos(math.radians(1))
_MIN_THICKNESS_RATIO = .05
_RADIUS_TOLERANCE = .1


# Shared by partitioning, full vertex projections and all three edge passes.
_MAX_TOPOLOGY_WORK = 12_000_000
# Cached fits and point clouds can require comparisons without topology work.
_MAX_PATCH_COMPARISONS = 100_000


class _TopologyLimit(Exception):
    pass


class _TopologyBudget:
    def __init__(self):
        self.remaining = _MAX_TOPOLOGY_WORK

    def charge(self, work):
        if work > self.remaining:
            raise _TopologyLimit
        self.remaining -= work


@dataclass
class _Patch:
    point: np.ndarray
    radius: float
    residual: float
    lo: float
    hi: float
    axis: np.ndarray
    gaps: tuple[np.ndarray, np.ndarray, float] | None = None

    def gap_encloses(self, other):
        """Check the original radius group, even across band boundaries."""
        if self.gaps is None:
            return False
        low, high, tol = self.gaps
        index = low.searchsorted(other.lo + tol, side='right') - 1
        return index >= 0 and other.hi <= high[index] + tol


def _fit(points, direction, gaps):
    direction = direction / np.linalg.norm(direction)
    # Construct a stable cross-section basis.
    basis = np.eye(3)[np.argmin(np.abs(direction))]
    u = np.cross(direction, basis)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    origin = points.mean(axis=0)
    relative = points - origin
    xy = np.column_stack((relative @ u, relative @ v))
    matrix = np.column_stack((2 * xy, np.ones(len(xy))))
    solution, _, rank, _ = np.linalg.lstsq(matrix, (xy * xy).sum(axis=1), rcond=None)
    if rank != 3:
        return None
    center = solution[:2]
    distances = np.linalg.norm(xy - center, axis=1)
    radius = float(distances.mean())
    if radius <= 1e-9:
        return None
    residual = float(np.sqrt(np.mean((distances - radius) ** 2)))
    if residual > radius * .025:
        return None
    # A few points on a short arc do not establish a circular section.
    angles = np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0])
    bins = np.floor((angles + np.pi) * (12 / (2 * np.pi))).astype(int) % 12
    if len(np.unique(bins)) < 10:
        return None
    # A tilted planar ring must not acquire thickness from a borrowed axis.
    _, plane_axes = np.linalg.eigh(relative.T @ relative)
    if np.ptp(relative @ plane_axes[:, 0]) < radius * _MIN_THICKNESS_RATIO:
        return None
    axial = relative @ direction
    lo, hi = float(axial.min()), float(axial.max())
    if hi - lo < radius * _MIN_THICKNESS_RATIO:
        return None
    # Estimate each patch's own axis from the drift of its circle center
    # with height. Linearizing squared radius for center c + slope * z
    # adds two columns to the circle fit. Refit the constant center too,
    # since the rings need not have identical angular sampling.
    radial = xy - center
    drift = np.column_stack((matrix, 2 * axial[:, None] * radial))
    coefficients, _, rank, _ = np.linalg.lstsq(drift, (radial * radial).sum(axis=1), rcond=None)
    if rank != 5:
        return None
    axis = direction + coefficients[3] * u + coefficients[4] * v
    axis /= np.linalg.norm(axis)
    if axis @ direction < _MIN_ALIGNMENT:
        return None
    point = origin + center[0] * u + center[1] * v
    height = float(origin @ direction)
    return _Patch(point, radius, residual, lo + height, hi + height, axis, gaps)


def _cloud_labels(axial, selected, coordinate_scale, radius):
    """Find gaps between axial bands using the sample before proximity clipping."""
    # Compare each gap with the distance to the next distinct height on
    # either side. Use the same 0.1 micron noise floor as radial splitting
    # for rounded mesh coordinates, plus a bound for projection roundoff.
    # Two end rings alone cannot distinguish a gap from a solid cylinder.
    heights = np.sort(axial)
    gaps = np.diff(heights)
    tolerance = max(1e-7, 64 * np.finfo(float).eps * coordinate_scale)
    steps = np.flatnonzero(gaps > 2 * tolerance)
    low, high = heights[steps], heights[steps + 1]
    left = np.searchsorted(heights, low - tolerance, side='right') - 1
    right = np.searchsorted(heights, high + tolerance)
    supported = (left >= 0) & (right < len(heights))
    spacing = np.maximum(low[supported] - heights[left[supported]],
                         heights[right[supported]] - high[supported])
    interior = steps[supported]
    clear = gaps[interior] > 2 * spacing

    # Within each separated band, two rings on each side can be distinct
    # ears even when the gap is smaller than either ear. Split gaps that
    # could hide a whole matching cylinder. Finer spacing can stay together
    # so dense samples still establish the thickness needed by _fit.
    boundaries = interior[clear]
    before = np.searchsorted(boundaries, left[supported])
    after = np.searchsorted(boundaries, right[supported])
    min_span = radius * (1 - _RADIUS_TOLERANCE) * _MIN_THICKNESS_RATIO
    ambiguous = (before == after) & (gaps[interior] >= min_span)
    cuts = interior[clear | ambiguous]
    labels = np.searchsorted(heights[cuts] + gaps[cuts] / 2, selected)
    # A cut on either side can suppress an ambiguous split. Share all
    # interior gap endpoints across fits for the later pairwise check.
    return labels, (low[supported], high[supported], tolerance) if len(interior) else None


def _sections(points, direction, vertices, triangles, indices, budget):
    """Split distinct concentric radii around a preliminary circle center."""
    origin = points.mean(axis=0)
    basis = np.eye(3)[np.argmin(np.abs(direction))]
    u = np.cross(direction, basis)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    xy = np.column_stack(((points - origin) @ u, (points - origin) @ v))
    matrix = np.column_stack((2 * xy, np.ones(len(xy))))
    solution, _, rank, _ = np.linalg.lstsq(matrix, (xy * xy).sum(axis=1), rcond=None)
    if rank != 3:
        return []
    radii = np.linalg.norm(xy - solution[:2], axis=1)
    order = np.argsort(radii)
    sorted_radii = radii[order]
    # Limit the number of sections and do not promote isolated outliers.
    band_margin = max(1e-7, .04 * np.median(radii))
    gaps = np.diff(sorted_radii)
    split = gaps > band_margin
    # Even a small shoulder breaks axial support. Compare each gap with
    # the radial scatter of a minimum-sized patch on either side so that
    # distinct plateaus split without fragmenting a noisy cylinder.
    size = 12
    cuts_at = np.arange(size, len(order) - size + 1)
    left = sorted_radii[cuts_at - 1] - sorted_radii[cuts_at - size]
    right = sorted_radii[cuts_at + size - 1] - sorted_radii[cuts_at]
    scatter = np.maximum(left, right)
    split[cuts_at - 1] |= gaps[cuts_at - 1] > np.maximum(1e-7, scatter)
    cuts = np.flatnonzero(split) + 1
    if len(cuts) > 16:
        return []
    groups = np.split(order, cuts)
    fits = []
    boundaries = (sorted_radii[cuts - 1] + sorted_radii[cuts]) / 2
    if triangles.size:
        budget.charge(len(vertices))
    full_xy = np.column_stack(((vertices - origin) @ u, (vertices - origin) @ v))
    full_radii = np.linalg.norm(full_xy - solution[:2], axis=1)
    for number, group in enumerate(groups):
        if len(group) >= max(12, len(points) // 20):
            # Use the full topology or the entire bounded cloud sample.
            # Other radii cannot supply support between bearing surfaces.
            min_radius = radii[group].min()
            lower = min_radius - band_margin
            upper = radii[group].max() + band_margin
            if number:
                lower = max(lower, boundaries[number - 1])
            if number < len(boundaries):
                upper = min(upper, boundaries[number])
            if triangles.size:
                budget.charge(len(vertices) + 3 * len(triangles))
            members = (full_radii >= lower) & (full_radii <= upper)
            if triangles.size:
                labels = _surface_labels(triangles, members, indices[group])
                cloud_gaps = None
            else:
                # Use the same absolute axial coordinates as the fitted spans.
                labels, cloud_gaps = _cloud_labels(vertices[members] @ direction,
                                                  points[group] @ direction,
                                                  np.max(np.abs(vertices)), min_radius)
            for label in np.unique(labels):
                patch = points[group[labels == label]]
                if len(patch) >= 12:
                    fit = _fit(patch, direction, cloud_gaps)
                    if fit is not None:
                        fits.append(fit)
    return fits


def _surface_labels(triangles, members, indices):
    """Connect vertices only along edges whose endpoints are in the section."""
    parent = np.arange(len(members))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for first, second in ((0, 1), (1, 2), (2, 0)):
        edges = triangles[members[triangles[:, first]] & members[triangles[:, second]]]
        for a, b in edges[:, [first, second]]:
            root_a, root_b = root(a), root(b)
            if root_a != root_b:
                parent[root_b] = root_a
    return np.array([root(index) for index in indices])


def _components(mesh, points, sampled_indices, budget):
    """Partition full faces and map sample slots to component-local vertices."""
    triangles = np.asarray(mesh.triangles)
    if triangles.size == 0:
        slots = np.arange(len(points))
        return [(slots, points, triangles, slots)]
    vertices = np.asarray(mesh.positions)
    vertex_count = len(vertices)
    if (vertex_count > 1_000_000 or triangles.ndim != 2 or
            triangles.shape[1] != 3 or len(triangles) > 2_000_000 or
            not np.issubdtype(triangles.dtype, np.integer)):
        return []
    # Reserve connectivity and partitioning before even validating indices.
    budget.charge(vertex_count + 2 * len(triangles))
    if np.any(triangles < 0) or np.any(triangles >= vertex_count):
        return []
    parent = np.arange(vertex_count)

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for a, b, c in triangles:
        root_a = root(a)
        for vertex in (b, c):
            root_b = root(vertex)
            if root_a != root_b:
                parent[root_b] = root_a
    labels = np.array([root(index) for index in sampled_indices])
    # All three corners share a root, so one lookup identifies each face.
    face_labels = np.fromiter((root(i) for i in triangles[:, 0]), dtype=int,
                              count=len(triangles))
    order = np.argsort(face_labels, kind='stable')
    sorted_labels = face_labels[order]
    components = []
    names, counts = np.unique(labels, return_counts=True)
    for name in names[counts >= 12]:
        slots = np.flatnonzero(labels == name)
        start = np.searchsorted(sorted_labels, name)
        end = np.searchsorted(sorted_labels, name, side='right')
        faces = triangles[order[start:end]]
        ids, inverse = np.unique(faces, return_inverse=True)
        local = np.searchsorted(ids, sampled_indices[slots])
        components.append((slots, np.asarray(vertices[ids], dtype=float),
                           inverse.reshape(faces.shape), local))
    return components


def _overlapping_patches(first, second):
    """Yield each pair of patch indices with positive axial overlap once."""
    if not first or not second:
        return
    events = []
    for side, patches in enumerate((first, second)):
        for index, patch in enumerate(patches):
            if patch.lo < patch.hi:
                events.append((patch.lo, True, side, index))
                events.append((patch.hi, False, side, index))
    # Ends sort before starts at the same height, excluding mere contact.
    active = (set(), set())
    for _, start, side, index in sorted(events):
        if not start:
            active[side].remove(index)
            continue
        for other in active[1 - side]:
            yield (index, other) if side == 0 else (other, index)
        active[side].add(index)


def find_revolute_axes(geometry, *, max_pairs=4096, max_vertices=4096, proximity_m=.001):
    """Return deterministic candidate dictionaries, capped by pairs and vertices.

    At most 256 meshes and ``max_pairs`` ordered input pairs are examined. Large
    meshes are sampled uniformly by index to ``max_vertices`` per part. Limits
    are explicit because sampling and truncation can miss real joints. Meshed
    parts over one million vertices or two million triangles are skipped.
    Without triangles, ambiguous gaps between ring pairs can split even
    a continuous cylinder if the sampling leaves room for a matching pin.
    Topology work is capped at 12 million vertex or triangle units across
    all meshes, including one triangle unit per edge pass. At most 100,000
    axially overlapping patch pairs are compared across all directions and
    meshes. If either budget runs out mid-pair, only completed mesh pairs
    are returned.
    """
    if type(max_pairs) is not int or not 0 <= max_pairs <= 4096:
        raise ValueError('max_pairs must be an integer from 0 to 4096')
    if type(max_vertices) is not int or not 12 <= max_vertices <= 4096:
        raise ValueError('max_vertices must be an integer from 12 to 4096')
    if not math.isfinite(proximity_m) or proximity_m < 0 or proximity_m > 1:
        raise ValueError('proximity_m must be finite and between 0 and 1 metre')
    meshes = geometry.meshes[:256]
    prepared = []
    for mesh in meshes:
        values = np.asarray(mesh.positions)
        if values.ndim != 2 or values.shape[1] != 3 or len(values) < 12:
            prepared.append(None)
            continue
        indices = np.linspace(0, len(values) - 1, min(len(values), max_vertices), dtype=int)
        points = np.asarray(values[indices], dtype=float)
        if not np.isfinite(points).all():
            prepared.append(None)
            continue
        prepared.append((points, points.min(axis=0), points.max(axis=0), indices))

    budget = _TopologyBudget()
    comparisons_left = _MAX_PATCH_COMPARISONS

    @lru_cache(maxsize=256)
    def components(index):
        points, _, _, indices = prepared[index]
        return _components(meshes[index], points, indices, budget)

    @lru_cache(maxsize=1024)
    def sections(index, mask_bytes, direction):
        mask = np.frombuffer(mask_bytes, dtype=bool)
        points = prepared[index][0]
        fits = []
        for slots, vertices, triangles, local in components(index):
            selected = mask[slots]
            if np.count_nonzero(selected) >= 12:
                fits.extend(_sections(points[slots[selected]], np.asarray(direction),
                                      vertices, triangles, local[selected], budget))
        return fits

    result = []
    for i, j in itertools.islice(itertools.combinations(range(len(meshes)), 2), max_pairs):
        if prepared[i] is None or prepared[j] is None:
            continue
        a, amin, amax, _ = prepared[i]
        b, bmin, bmax, _ = prepared[j]
        if np.any(amin > bmax + proximity_m) or np.any(bmin > amax + proximity_m):
            continue
        # Keep only vertices near the other part's bounds. Padding accommodates
        # pin clearance and neighboring sections without admitting distant geometry.
        padding = max(proximity_m, .2 * max(np.max(amax - amin), np.max(bmax - bmin)))
        amask = np.all((a >= bmin - padding) & (a <= bmax + padding), axis=1)
        bmask = np.all((b >= amin - padding) & (b <= amax + padding), axis=1)
        aa, bb = a[amask], b[bmask]
        if len(aa) < 12 or len(bb) < 12:
            continue
        directions = {}
        for points in (aa, bb):
            centered = points - points.mean(axis=0)
            _, vectors = np.linalg.eigh(centered.T @ centered)
            for direction in vectors.T:
                if direction[np.argmax(np.abs(direction))] < 0:
                    direction = -direction
                directions[tuple(direction)] = direction
        best = None
        for order, (key, direction) in enumerate(directions.items()):
            try:
                first = sections(i, amask.tobytes(), key)
                second = sections(j, bmask.tobytes(), key)
            except _TopologyLimit:
                return result
            for ia, ib in _overlapping_patches(first, second):
                if not comparisons_left:
                    return result
                comparisons_left -= 1
                left, right = first[ia], second[ib]
                overlap = min(left.hi, right.hi) - max(left.lo, right.lo)
                if overlap < .05 * min(left.hi - left.lo, right.hi - right.lo):
                    continue
                if left.axis @ right.axis < _MIN_ALIGNMENT:
                    continue
                ra, rb = left.radius, right.radius
                if abs(ra - rb) > _RADIUS_TOLERANCE * max(ra, rb):
                    continue
                # A pin wholly between rings has no axial support, even
                # when flush. Mutual containment means both clouds have
                # matching interior ring pairs, as in repeated bands.
                if left.gap_encloses(right) != right.gap_encloses(left):
                    continue
                pa, pb = left.point, right.point
                offset = np.linalg.norm(np.cross(pa - pb, direction))
                if offset > min(.001, .1 * min(ra, rb)):
                    continue
                ea, eb = left.residual, right.residual
                residual = math.sqrt((ea * ea + eb * eb) / 2)
                # Preserve the original direction and patch order for tied fits.
                rank = (residual + offset, order, ia, ib)
                if best is None or rank < best[0]:
                    best = (rank, direction, (pa + pb) / 2, residual, max(ra, rb))
        if best is None:
            continue
        _, direction, point, residual, radius = best
        evidence = dict(source='geometry-fit', reference='Cylindrical vertex fit; review required',
                        confidence=float(max(0, min(.9, .8 * (1 - residual / radius)))))
        result.append(dict(type='revolute', parts=[meshes[i].id, meshes[j].id],
                           axis_point=point.tolist(), axis_direction=direction.tolist(),
                           rms_residual_m=residual, evidence=evidence,
                           uncertainties=[dict(element=meshes[i].id + ':' + meshes[j].id,
                                               code='axis-fit-pending',
                                               message='Confirm joint axis and mechanical function.',
                                               evidence=evidence.copy(), resolution='pending')]))
    return result
