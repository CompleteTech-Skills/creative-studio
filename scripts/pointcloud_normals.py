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
_BYTES_PER_POINT = 1024


def voxel_downsample(mesh: Mesh, voxel_size_m: float, *, max_scratch_bytes: int = MAX_SCRATCH_BYTES) -> Mesh:
    """Average occupied voxels; reject invalid data and unrepresentable indices.

    ``max_scratch_bytes`` may lower, but not raise, the default processing budget.
    Point positions and attributes in the input are never modified.
    """
    if (isinstance(voxel_size_m, (bool, np.bool_)) or not isinstance(voxel_size_m, (int, float, np.integer, np.floating))
            or not math.isfinite(voxel_size_m) or voxel_size_m <= 0):
        raise ValueError('voxel_size_m must be finite and positive')
    if type(max_scratch_bytes) is not int or not 0 < max_scratch_bytes <= MAX_SCRATCH_BYTES:
        raise ValueError('invalid scratch budget')
    if not isinstance(mesh, Mesh) or np.shape(mesh.triangles) != (0, 3):
        raise ValueError('a point cloud must have zero triangles')
    if mesh.morphs or mesh.morph_defaults or set(mesh.attributes) - {'NORMAL', 'COLOR_0'}:
        raise ValueError('unsupported point cloud attributes or morphs')
    positions = np.asarray(mesh.positions)
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
        raise ValueError('positions must be a nonempty Nx3 array')
    count = len(positions)
    if count > LIMITS['vertices'] or count * _BYTES_PER_POINT > max_scratch_bytes:
        raise ValueError('point cloud exceeds scratch or vertex budget')
    if positions.dtype.kind not in 'fiu':
        raise ValueError('positions must be numeric')
    attrs = {}
    for name, width in (('NORMAL', 3), ('COLOR_0', 4)):
        if name in mesh.attributes:
            value = np.asarray(mesh.attributes[name])
            if value.shape != (count, width) or value.dtype.kind not in 'fiu':
                raise ValueError('invalid ' + name)
            attrs[name] = value

    # Exact binary float ratios avoid overflow and boundary errors in division.
    size_num, size_den = float(voxel_size_m).as_integer_ratio()
    cells = {}
    for i in range(count):
        point = tuple(float(x) for x in positions[i])
        if not all(math.isfinite(x) for x in point):
            raise ValueError('positions must be finite')
        key = []
        for x in point:
            num, den = x.as_integer_ratio()
            index = (num * size_den) // (den * size_num)
            if not -(1 << 63) <= index < (1 << 63):
                raise ValueError('voxel index is outside signed 64-bit range')
            key.append(index)
        key = tuple(key)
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
            # Weighted terms avoid overflowing when coordinates have opposite signs.
            cells[key] = (n, [a * ((n - 1) / n) + b / n for a, b in zip(mean, values)])

    points, normals, colors = [], [], []
    for key in sorted(cells):
        values = cells[key][1]
        points.append(values[:3])
        offset = 3
        if 'NORMAL' in attrs:
            normal = values[offset:offset + 3]
            length = math.hypot(*normal)
            if length <= 1e-12:
                raise ValueError('averaged normals cancel in a voxel')
            normals.append([x / length for x in normal])
            offset += 3
        if 'COLOR_0' in attrs:
            colors.append(values[offset:offset + 4])
    result = {}
    if 'NORMAL' in attrs:
        result['NORMAL'] = np.asarray(normals, dtype=np.float64)
    if 'COLOR_0' in attrs:
        result['COLOR_0'] = np.asarray(colors, dtype=np.float64)
    return replace(mesh, positions=np.asarray(points, dtype=np.float64),
                   triangles=np.empty((0, 3), dtype=np.int64), attributes=result)
