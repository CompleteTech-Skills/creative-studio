"""Offline conversion of a binary OpenSCAD STL intermediate to native geometry.

This module does not run OpenSCAD or establish source provenance. Each STL
facet owns three render vertices so its recomputed flat normal stays local.
"""
from __future__ import annotations

import os
import struct

import numpy as np

from model3d_contracts import LIMITS
from model3d_coordinates import conversion_matrix, transform_geometry
from rig_errors import require
from rig_models import Geometry, Mesh


_UNITS = {'mm': .001, 'cm': .01, 'm': 1.0}


def read_binary_stl(path, *, source_unit, limits=None):
    """Read an exact binary STL and return canonical meter-space Geometry.

    The source unit must be explicitly selected as mm, cm or m. Limits may lower
    Model3D's file_bytes, vertices, triangles and memory_bytes
    ceilings. The intermediate must remain unchanged while being read. Stored
    STL normals are ignored; zero-area facets are rejected, not repaired.
    """
    require(isinstance(source_unit, str) and source_unit in _UNITS,
            'OPENCAD_STL_UNIT', 'Choose an explicit source unit: mm, cm or m.')
    selected = {key: LIMITS[key] for key in ('file_bytes', 'vertices', 'triangles', 'memory_bytes')}
    require(limits is None or isinstance(limits, dict), 'OPENCAD_STL_LIMIT', 'Limits must be a mapping.')
    for key, value in (limits or {}).items():
        require(key in selected and type(value) is int and 0 < value <= selected[key],
                'OPENCAD_STL_LIMIT', 'Limits must be positive integers within Model3D ceilings.')
        selected[key] = value
    with open(path, 'rb') as stream:
        size = os.fstat(stream.fileno()).st_size
        require(84 <= size <= selected['file_bytes'], 'OPENCAD_STL_SIZE', 'STL file size is outside the allowed range.')
        header = stream.read(84)
        require(len(header) == 84, 'OPENCAD_STL_SIZE', 'Truncated STL header.')
        count = struct.unpack_from('<I', header, 80)[0]
        require(count > 0 and 84 + count * 50 == size, 'OPENCAD_STL_SIZE',
                'STL facet count must match its exact byte length.')
        require(count <= selected['triangles'] and count * 3 <= selected['vertices'],
                'OPENCAD_STL_LIMIT', 'STL exceeds mesh limits.')
        # Include conversion copies, temporary arrays and the exporter's own
        # conservative estimate, before creating any count-sized array.
        require(count * 7000 <= selected['memory_bytes'], 'OPENCAD_STL_LIMIT',
                'STL processing exceeds the memory budget.')
        positions = np.empty((count * 3, 3), dtype=np.float64)
        normals = np.empty_like(positions)
        for index in range(count):
            record = stream.read(50)
            require(len(record) == 50, 'OPENCAD_STL_SIZE', 'Truncated STL facet.')
            values = struct.unpack('<12fH', record)
            points = np.asarray(values[3:12], dtype=np.float64).reshape(3, 3)
            require(np.isfinite(points).all(), 'OPENCAD_STL_COORDINATE', 'STL coordinates must be finite.')
            cross = np.cross(points[1] - points[0], points[2] - points[0])
            length = np.linalg.norm(cross)
            require(np.isfinite(length) and length > 0, 'OPENCAD_STL_DEGENERATE', 'STL facets must have nonzero area.')
            positions[index * 3:index * 3 + 3] = points
            normals[index * 3:index * 3 + 3] = cross / length
        require(not stream.read(1), 'OPENCAD_STL_SIZE', 'STL has trailing data.')
    triangles = np.arange(count * 3, dtype=np.int64).reshape(count, 3)
    geometry = Geometry([Mesh('openscad', positions, triangles, name='OpenSCAD',
                              attributes={'NORMAL': normals})], materials=[{}])
    native_limits = {key: selected[key] for key in ('vertices', 'triangles', 'memory_bytes')}
    matrix = conversion_matrix(source_basis='right-handed-z-up', unit_scale=_UNITS[source_unit])
    return transform_geometry(geometry, matrix, limits=native_limits)
