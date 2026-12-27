"""Sparse voxel downsampling for native, meter-space PLY point clouds.

``voxel_downsample(mesh, voxel_size_m)`` returns a new Mesh. Cells are ordered
lexicographically by signed integer coordinates. COLOR_0 is averaged in native
linear RGBA space; input normals are normalized before averaging. A cell whose
mean normal has length at most 1e-12 is rejected, since it has no stable direction.
Other attributes and morphs are rejected rather than silently discarded.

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
