"""Bounded processing for native, meter-space PLY point clouds.

``voxel_downsample(mesh, voxel_size_m)`` returns a new Mesh. Cells are ordered
lexicographically by signed integer coordinates. COLOR_0 is averaged in native
linear RGBA space; input normals are normalized before averaging. A cell whose
mean normal has length at most 1e-12 is rejected, since it has no stable direction.
Other attributes and morphs are rejected rather than silently discarded.

``nearest_neighbors`` uses a sparse spatial hash and stable distance/index ties.
``statistical_outlier_removal`` compares each point's mean k-neighbor distance
with the cloud mean plus a requested multiple of the population standard deviation.

The caller must convert PLY units to meters first. The conservative scratch budget
includes the output and is charged per input point, independent of cloud extent.
"""
from dataclasses import replace
from decimal import Context, Decimal, localcontext
from fractions import Fraction
import math
import sys

import numpy as np

from model3d_contracts import LIMITS
from rig_models import Mesh

MAX_SCRATCH_BYTES = 256 * 1024 * 1024
# Includes dictionary over-allocation, keys and integer objects, row indices,
# per-cell attribute rows, sorted key references, and fully attributed output arrays.
# The fixed allowance covers array headers and temporary ratio arithmetic.
_BYTES_PER_POINT = 1536
_SCRATCH_OVERHEAD = 65536


def _ratio(value):
    if isinstance(value, (int, np.integer)):
        return int(value), 1
    return value.as_integer_ratio()


def _cell_index(value, size_num, size_den):
    num, den = _ratio(value)
    return (num * size_den) // (den * size_num)


def _matrix(value, rows, width, message):
    # Only inspect bounded, already materialized containers before conversion.
    # Arbitrary array-like objects may allocate without regard to their shape.
    if isinstance(value, np.ndarray):
        if value.shape != (rows, width) or value.dtype.kind not in 'fiu':
            raise ValueError(message)
        return value
    if not isinstance(value, (list, tuple)) or len(value) != rows:
        raise ValueError(message)
    for row in value:
        if isinstance(row, np.ndarray) and (row.shape != (width,) or row.dtype.kind not in 'fiu'):
            raise ValueError(message)
        if not isinstance(row, (list, tuple, np.ndarray)) or len(row) != width:
            raise ValueError(message)
        for x in row:
            if isinstance(x, np.generic):
                if x.dtype.kind not in 'fiu':
                    raise ValueError(message)
            elif type(x) is int:
                if not -sys.float_info.max <= x <= sys.float_info.max:
                    raise ValueError(message)
            elif type(x) is not float:
                raise ValueError(message)
    # A common NumPy dtype can round integers in mixed rows before indexing.
    return value


def _centroid(positions, rows):
    # Keep exact sums local to one cell so even extended-precision ratios
    # only use temporary storage. Round once, after division by the count.
    totals = [0, 0, 0]
    for row in rows:
        for axis, x in enumerate(positions[row]):
            num, den = _ratio(x)
            totals[axis] += num if den == 1 else Fraction(num, den)
    return [float(total / len(rows)) for total in totals]


def _unit_normal(row):
    # Scale before narrowing so even components outside the float64 range
    # retain their relative magnitudes. Promote integers before taking abs.
    normal = tuple(np.longdouble(x) for x in row)
    scale = max(abs(x) for x in normal)
    if scale == 0 or not all(np.isfinite(x) for x in normal):
        raise ValueError('normals must be finite and nonzero')
    scaled = tuple(float(x / scale) for x in normal)
    length = math.hypot(*scaled)
    return tuple(x / length for x in scaled)


def _mean_normal(normals, rows):
    mean = _attribute_mean(normals, rows, _unit_normal)
    length = math.hypot(*mean)
    # Allow ample room for rounding each unit vector before fsum. Near
    # cancellation this error can change both the decision and the direction.
    if length > 2e-12:
        return [x / length for x in mean]

    # Start again from the original ratios, including extended-precision
    # inputs. Compare the sum against the scaled cutoff before narrowing.
    with localcontext(Context(prec=80)):
        total = [Decimal(0)] * 3
        for row in rows:
            vector = []
            for x in normals[row]:
                num, den = _ratio(x)
                vector.append(Decimal(num) / den)
            norm = sum(x * x for x in vector).sqrt()
            for axis, x in enumerate(vector):
                total[axis] += x / norm
        magnitude = sum(x * x for x in total).sqrt()
        if magnitude <= Decimal('1e-12') * len(rows):
            raise ValueError('averaged normals cancel in a voxel')
        return [float(x / magnitude) for x in total]


def _linear_color(row):
    if not all(0 <= x <= 1 for x in row):
        raise ValueError('linear colors must be finite and in [0, 1]')
    return tuple(float(x) for x in row)


def _attribute_mean(attribute, rows, convert):
    # Keep converted values for only one voxel. A running mean can lose
    # small components when larger opposing normals later cancel.
    values = [convert(attribute[row]) for row in rows]
    return [math.fsum(value[j] for value in values) / len(rows)
            for j in range(len(values[0]))]


def voxel_downsample(mesh: Mesh, voxel_size_m: float, *, max_scratch_bytes: int = MAX_SCRATCH_BYTES) -> Mesh:
    """Average occupied voxels; reject invalid data and unrepresentable indices.

    ``max_scratch_bytes`` may lower, but not raise, the default processing budget.
    Point positions and attributes in the input are never modified.
    Float64 output centroids that would lie outside their original cell are rejected.
    Positions and attributes must be NumPy arrays or bounded lists or tuples;
    triangles must be an empty NumPy array with shape (0, 3).
    """
    if (isinstance(voxel_size_m, (bool, np.bool_, np.timedelta64))
            or not isinstance(voxel_size_m, (int, float, np.integer, np.floating))
            or (not isinstance(voxel_size_m, (int, np.integer)) and not np.isfinite(voxel_size_m))
            or voxel_size_m <= 0):
        raise ValueError('voxel_size_m must be finite and positive')
    if isinstance(voxel_size_m, (int, np.integer)) and int(voxel_size_m).bit_length() > 16384:
        raise ValueError('voxel_size_m exceeds ratio budget')
    if type(max_scratch_bytes) is not int or not 0 < max_scratch_bytes <= MAX_SCRATCH_BYTES:
        raise ValueError('invalid scratch budget')
    if (not isinstance(mesh, Mesh) or not isinstance(mesh.triangles, np.ndarray)
            or mesh.triangles.shape != (0, 3)):
        raise ValueError('a point cloud must have zero triangles')
    if (mesh.morphs or mesh.morph_defaults or len(mesh.attributes) > 2
            or any(name not in ('NORMAL', 'COLOR_0') for name in mesh.attributes)):
        raise ValueError('unsupported point cloud attributes or morphs')
    try:
        count = len(mesh.positions)
    except TypeError:
        raise ValueError('positions must be a nonempty Nx3 array') from None
    if count > LIMITS['vertices'] or _SCRATCH_OVERHEAD + count * _BYTES_PER_POINT > max_scratch_bytes:
        raise ValueError('point cloud exceeds scratch or vertex budget')
    if not count:
        raise ValueError('positions must be a nonempty Nx3 array')
    positions = _matrix(mesh.positions, count, 3, 'positions must be a nonempty numeric Nx3 array')
    attrs = {}
    for name, width in (('NORMAL', 3), ('COLOR_0', 4)):
        if name in mesh.attributes:
            attrs[name] = _matrix(mesh.attributes[name], count, width, 'invalid ' + name)

    # Preserve integer coordinates and sizes as well as exact floating ratios.
    size_num, size_den = _ratio(voxel_size_m)
    cells = {}
    for i in range(count):
        original = positions[i]
        if not all(isinstance(x, int) or np.isfinite(x) for x in original):
            raise ValueError('positions must be finite')
        key = []
        for x in original:
            index = _cell_index(x, size_num, size_den)
            if not -(1 << 63) <= index < (1 << 63):
                raise ValueError('voxel index is outside signed 64-bit range')
            key.append(index)
        key = tuple(key)
        if not all(math.isfinite(float(x)) for x in original):
            raise ValueError('positions cannot be represented in output')
        cells.setdefault(key, []).append(i)

    points = np.empty((len(cells), 3), dtype=np.float64)
    result = {}
    if 'NORMAL' in attrs:
        result['NORMAL'] = np.empty((len(cells), 3), dtype=np.float64)
    if 'COLOR_0' in attrs:
        result['COLOR_0'] = np.empty((len(cells), 4), dtype=np.float64)
    for i, key in enumerate(sorted(cells)):
        rows = cells[key]
        centroid = _centroid(positions, rows)
        if any(_cell_index(x, size_num, size_den) != index for x, index in zip(centroid, key)):
            raise ValueError('voxel centroid cannot be represented in output')
        points[i] = centroid
        if 'NORMAL' in attrs:
            result['NORMAL'][i] = _mean_normal(attrs['NORMAL'], rows)
        if 'COLOR_0' in attrs:
            result['COLOR_0'][i] = _attribute_mean(attrs['COLOR_0'], rows, _linear_color)
    return replace(mesh, positions=points,
                   triangles=np.empty((0, 3), dtype=np.int64), attributes=result)


MAX_SEARCH_WORK = 25_000_000
_NEIGHBOR_BYTES_PER_POINT = 1536


def _positions_array(positions, *, max_scratch_bytes):
    try:
        count = len(positions)
    except TypeError:
        raise ValueError('positions must be a nonempty Nx3 array') from None
    if count < 2 or count > LIMITS['vertices']:
        raise ValueError('positions must contain between two and the vertex limit')
    if _SCRATCH_OVERHEAD + count * _NEIGHBOR_BYTES_PER_POINT > max_scratch_bytes:
        raise ValueError('point cloud exceeds scratch budget')
    result = _matrix(positions, count, 3, 'positions must be a nonempty numeric Nx3 array')
    points = np.asarray(result, dtype=np.float64)
    if points.shape != (count, 3) or not np.isfinite(points).all():
        raise ValueError('positions must be finite and representable as float64')
    return points


def _cell_of(point, origin, width):
    return tuple(math.floor((float(point[axis]) - origin[axis]) / width) for axis in range(3))


def _surface_cells(center, radius, bounds):
    """Yield the clipped shell of a cube, without scanning its interior again."""
    low = tuple(max(bounds[0][axis], center[axis] - radius) for axis in range(3))
    high = tuple(min(bounds[1][axis], center[axis] + radius) for axis in range(3))
    if any(low[axis] > high[axis] for axis in range(3)):
        return
    for x in range(low[0], high[0] + 1):
        for y in range(low[1], high[1] + 1):
            for z in range(low[2], high[2] + 1):
                if max(abs(x - center[0]), abs(y - center[1]), abs(z - center[2])) == radius:
                    yield (x, y, z)


def nearest_neighbors(positions, k: int, *, max_scratch_bytes: int = MAX_SCRATCH_BYTES,
                      max_search_work: int = MAX_SEARCH_WORK):
    """Return the k nearest other point indices and Euclidean distances per row.

    Equal distances are ordered by source index. Only the query's own index is
    excluded, so coincident points remain valid zero-distance neighbors. Search
    uses bounded spatial-hash shells; the work ceiling counts both cell probes
    and point distance evaluations.
    """
    if type(max_scratch_bytes) is not int or not 0 < max_scratch_bytes <= MAX_SCRATCH_BYTES:
        raise ValueError('invalid scratch budget')
    if type(max_search_work) is not int or not 0 < max_search_work <= MAX_SEARCH_WORK:
        raise ValueError('invalid search work budget')
    points = _positions_array(positions, max_scratch_bytes=max_scratch_bytes)
    count = len(points)
    if type(k) is not int or not 1 <= k < count:
        raise ValueError('k must be an integer between one and point count minus one')
    if _SCRATCH_OVERHEAD + count * (_NEIGHBOR_BYTES_PER_POINT + 16 * k) > max_scratch_bytes:
        raise ValueError('neighborhood output exceeds scratch budget')
    if count * k > max_search_work:
        raise ValueError('nearest-neighbor search exceeds work budget')

    minimum = tuple(float(x) for x in np.min(points, axis=0))
    maximum = tuple(float(x) for x in np.max(points, axis=0))
    extents = tuple(maximum[i] - minimum[i] for i in range(3))
    if not all(math.isfinite(x) for x in extents):
        raise ValueError('position range cannot be searched safely')
    # A cube-root scale keeps the occupied grid shallow even for sparse clouds.
    # Keep the scale relative to the cloud so small meter-space scans still split.
    span = max(extents)
    width = span / max(1, math.ceil(count ** (1 / 3))) if span else 1.0
    if width == 0:
        width = span
    cells = {}
    cell_rows = []
    for i, point in enumerate(points):
        cell = _cell_of(point, minimum, width)
        cells.setdefault(cell, []).append(i)
        cell_rows.append(cell)
    bounds = (tuple(min(cell[a] for cell in cells) for a in range(3)),
              tuple(max(cell[a] for cell in cells) for a in range(3)))
    indices = np.empty((count, k), dtype=np.int64)
    distances = np.empty((count, k), dtype=np.float64)
    work = 0

    for query, point in enumerate(points):
        center = cell_rows[query]
        best = []
        max_radius = max(max(center[a] - bounds[0][a], bounds[1][a] - center[a]) for a in range(3))
        for radius in range(max_radius + 1):
            for cell in _surface_cells(center, radius, bounds):
                work += 1
                if work > max_search_work:
                    raise ValueError('nearest-neighbor search exceeds work budget')
                for candidate in cells.get(cell, ()):
                    if candidate == query:
                        continue
                    work += 1
                    if work > max_search_work:
                        raise ValueError('nearest-neighbor search exceeds work budget')
                    delta = points[candidate] - point
                    distance = math.hypot(float(delta[0]), float(delta[1]), float(delta[2]))
                    if not math.isfinite(distance):
                        raise ValueError('point distance exceeds float64 range')
                    best.append((distance, candidate))
            if len(best) >= k:
                best.sort(key=lambda item: (item[0], item[1]))
                best = best[:k]
                # Any point in an unvisited cell lies at least this far away.
                local = tuple((float(point[a]) - minimum[a]) / width - center[a] for a in range(3))
                outside = min(min((radius + 1 - local[a]) * width,
                                  (radius + local[a]) * width) for a in range(3))
                # Equality still needs inspection because an unvisited point can
                # tie the distance and win by its lower source index.
                if best[-1][0] < outside:
                    break
            if radius == max_radius:
                if len(best) < k:
                    raise ValueError('not enough distinct neighbor indices')
                best.sort(key=lambda item: (item[0], item[1]))
                best = best[:k]
                break
        indices[query] = [item[1] for item in best]
        distances[query] = [item[0] for item in best]
    return indices, distances


def statistical_outlier_removal(mesh: Mesh, k: int, std_ratio: float, *,
                                max_scratch_bytes: int = MAX_SCRATCH_BYTES,
                                max_search_work: int = MAX_SEARCH_WORK):
    """Return ``(retained_mesh, source_indices)`` after global k-distance SOR.

    A point is retained when its mean distance to its k nearest other points is
    no greater than the global mean plus ``std_ratio`` population deviations.
    The returned indices are increasing and every per-point attribute stays aligned.
    """
    if (isinstance(std_ratio, (bool, np.bool_))
            or not isinstance(std_ratio, (int, float, np.integer, np.floating))
            or not np.isfinite(std_ratio) or std_ratio < 0):
        raise ValueError('std_ratio must be finite and nonnegative')
    if (not isinstance(mesh, Mesh) or not isinstance(mesh.triangles, np.ndarray)
            or mesh.triangles.shape != (0, 3)):
        raise ValueError('a point cloud must have zero triangles')
    if (mesh.morphs or mesh.morph_defaults or len(mesh.attributes) > 2
            or any(name not in ('NORMAL', 'COLOR_0') for name in mesh.attributes)):
        raise ValueError('unsupported point cloud attributes or morphs')
    points = _positions_array(mesh.positions, max_scratch_bytes=max_scratch_bytes)
    count = len(points)
    for name, width in (('NORMAL', 3), ('COLOR_0', 4)):
        if name in mesh.attributes:
            _matrix(mesh.attributes[name], count, width, 'invalid ' + name)
    indices, distances = nearest_neighbors(points, k, max_scratch_bytes=max_scratch_bytes,
                                           max_search_work=max_search_work)
    means = np.asarray([math.fsum(float(value) / k for value in row) for row in distances],
                       dtype=np.float64)
    mean = math.fsum(float(value) / count for value in means)
    deviations = [abs(float(value) - mean) for value in means]
    deviation_scale = max(deviations, default=0.0)
    spread = (deviation_scale * math.sqrt(math.fsum((value / deviation_scale) ** 2
                                                    for value in deviations) / count)
              if deviation_scale else 0.0)
    threshold = mean + float(std_ratio) * spread
    selected = np.flatnonzero(means <= threshold).astype(np.int64)
    attributes = {name: np.asarray(value)[selected].copy() for name, value in mesh.attributes.items()}
    result = replace(mesh, positions=points[selected].copy(),
                     triangles=np.empty((0, 3), dtype=np.int64), attributes=attributes)
    return result, selected
