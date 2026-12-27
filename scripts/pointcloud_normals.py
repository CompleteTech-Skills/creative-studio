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
import math

import numpy as np

from model3d_contracts import LIMITS
from rig_models import Mesh

MAX_SCRATCH_BYTES = 256 * 1024 * 1024
# Includes dictionary over-allocation, keys and integer objects, accumulator
# lists and floats, sorted key references, and fully attributed output arrays.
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


def voxel_downsample(mesh: Mesh, voxel_size_m: float, *, max_scratch_bytes: int = MAX_SCRATCH_BYTES) -> Mesh:
    """Average occupied voxels; reject invalid data and unrepresentable indices.

    ``max_scratch_bytes`` may lower, but not raise, the default processing budget.
    Point positions and attributes in the input are never modified.
    Float64 output centroids that would lie outside their original cell are rejected.
    """
    if (isinstance(voxel_size_m, (bool, np.bool_)) or not isinstance(voxel_size_m, (int, float, np.integer, np.floating))
            or (not isinstance(voxel_size_m, (int, np.integer)) and not np.isfinite(voxel_size_m))
            or voxel_size_m <= 0):
        raise ValueError('voxel_size_m must be finite and positive')
    if isinstance(voxel_size_m, (int, np.integer)) and int(voxel_size_m).bit_length() > 16384:
        raise ValueError('voxel_size_m exceeds ratio budget')
    if type(max_scratch_bytes) is not int or not 0 < max_scratch_bytes <= MAX_SCRATCH_BYTES:
        raise ValueError('invalid scratch budget')
    if not isinstance(mesh, Mesh) or np.shape(mesh.triangles) != (0, 3):
        raise ValueError('a point cloud must have zero triangles')
    if mesh.morphs or mesh.morph_defaults or set(mesh.attributes) - {'NORMAL', 'COLOR_0'}:
        raise ValueError('unsupported point cloud attributes or morphs')
    try:
        count = len(mesh.positions)
    except TypeError:
        raise ValueError('positions must be a nonempty Nx3 array') from None
    if count > LIMITS['vertices'] or _SCRATCH_OVERHEAD + count * _BYTES_PER_POINT > max_scratch_bytes:
        raise ValueError('point cloud exceeds scratch or vertex budget')
    positions = np.asarray(mesh.positions)
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
        raise ValueError('positions must be a nonempty Nx3 array')
    if positions.dtype.kind not in 'fiu':
        raise ValueError('positions must be numeric')
    attrs = {}
    for name, width in (('NORMAL', 3), ('COLOR_0', 4)):
        if name in mesh.attributes:
            value = np.asarray(mesh.attributes[name])
            if value.shape != (count, width) or value.dtype.kind not in 'fiu':
                raise ValueError('invalid ' + name)
            attrs[name] = value

    # Preserve integer coordinates and sizes as well as exact floating ratios.
    size_num, size_den = _ratio(voxel_size_m)
    cells = {}
    for i in range(count):
        original = positions[i]
        if not all(np.isfinite(x) for x in original):
            raise ValueError('positions must be finite')
        key = []
        for x in original:
            index = _cell_index(x, size_num, size_den)
            if not -(1 << 63) <= index < (1 << 63):
                raise ValueError('voxel index is outside signed 64-bit range')
            key.append(index)
        key = tuple(key)
        point = tuple(float(x) for x in original)
        if not all(math.isfinite(x) for x in point):
            raise ValueError('positions cannot be represented in output')
        values = list(point)
        if 'NORMAL' in attrs:
            normal = tuple(float(x) for x in attrs['NORMAL'][i])
            length = math.hypot(*normal)
            if not math.isfinite(length) or length == 0:
                raise ValueError('normals must be finite and nonzero')
            values.extend(x / length for x in normal)
        if 'COLOR_0' in attrs:
            color = tuple(float(x) for x in attrs['COLOR_0'][i])
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in color):
                raise ValueError('linear colors must be finite and in [0, 1]')
            values.extend(color)
        if key not in cells:
            cells[key] = (1, values)
        else:
            n, mean = cells[key]
            n += 1
            # Positions in one cell have the same sign, so subtraction is safe.
            # Attributes remain bounded and can use the same stable update.
            cells[key] = (n, [a + (b - a) / n for a, b in zip(mean, values)])

    points = np.empty((len(cells), 3), dtype=np.float64)
    result = {}
    if 'NORMAL' in attrs:
        result['NORMAL'] = np.empty((len(cells), 3), dtype=np.float64)
    if 'COLOR_0' in attrs:
        result['COLOR_0'] = np.empty((len(cells), 4), dtype=np.float64)
    for i, key in enumerate(sorted(cells)):
        values = cells[key][1]
        if any(_cell_index(x, size_num, size_den) != index for x, index in zip(values[:3], key)):
            raise ValueError('voxel centroid cannot be represented in output')
        points[i] = values[:3]
        offset = 3
        if 'NORMAL' in attrs:
            normal = values[offset:offset + 3]
            length = math.hypot(*normal)
            if length <= 1e-12:
                raise ValueError('averaged normals cancel in a voxel')
            result['NORMAL'][i] = [x / length for x in normal]
            offset += 3
        if 'COLOR_0' in attrs:
            result['COLOR_0'][i] = values[offset:offset + 4]
    return replace(mesh, positions=points,
                   triangles=np.empty((0, 3), dtype=np.int64), attributes=result)
