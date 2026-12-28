"""Convert already tessellated CAD parts into canonical native geometry.

Input coordinates are right-handed Z-up, in the explicitly declared source
unit. Deflections describe the upstream tessellation; this module does not
run CAD, capture sources, publish receipts, or judge tessellation quality.
IDs are stable for a given input order, including repeated labels.
"""
from dataclasses import dataclass
import math
import numbers

import numpy as np

from model3d_coordinates import conversion_matrix, transform_geometry
from opencad_contracts import LIMITS
from rig_errors import require
from rig_models import Geometry, Mesh, validate_geometry


@dataclass(frozen=True)
class TessellatedPart:
    name: str
    points: object
    triangles: object


@dataclass(frozen=True)
class PreparedParts:
    geometry: Geometry
    parts: list
    tessellation: dict


def prepare_parts(parts, *, unit, linear_deflection, angular_deflection, limits=None):
    """Return converted geometry and receipt-compatible part/tessellation fields.

    ``limits`` may lower the OpenCAD parts, vertices, and triangles ceilings.
    Source arrays are not modified; each part retains its own index namespace.
    """
    require(isinstance(unit, str) and unit in ('mm', 'm'), 'OPENCAD_UNIT', 'Unit must be mm or m.')
    deflections = []
    for value in (linear_deflection, angular_deflection):
        require(isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_)),
                'OPENCAD_TESSELLATION', 'Deflections must be finite positive numbers at most 1e9.')
        try:
            value = float(value)
        except (ValueError, TypeError, OverflowError):
            require(False, 'OPENCAD_TESSELLATION', 'Deflections must be finite positive numbers at most 1e9.')
        require(math.isfinite(value) and 0 < value <= 1e9,
                'OPENCAD_TESSELLATION', 'Deflections must be finite positive numbers at most 1e9.')
        deflections.append(value)
    ceilings = {key: LIMITS[key] for key in ('parts', 'vertices', 'triangles')}
    require(limits is None or isinstance(limits, dict), 'OPENCAD_LIMIT', 'Limits must be a mapping.')
    if limits is not None:
        require(not set(limits) - set(ceilings), 'OPENCAD_LIMIT', 'Unknown part limit.')
        for key, value in limits.items():
            require(type(value) is int and 1 <= value <= ceilings[key], 'OPENCAD_LIMIT', 'Invalid part limit.')
            ceilings[key] = value
    require(isinstance(parts, (list, tuple)) and 0 < len(parts) <= ceilings['parts'],
            'OPENCAD_LIMIT', 'Expected a bounded nonempty sequence of parts.')
    vertices = triangles = 0
    for part in parts:
        require(isinstance(part, TessellatedPart), 'OPENCAD_PARTS', 'Expected tessellated parts.')
        require(isinstance(part.name, str) and 0 < len(part.name) <= 256 and '\x00' not in part.name,
                'OPENCAD_PARTS', 'Part names must be nonempty bounded strings.')
        for values in (part.points, part.triangles):
            require(isinstance(values, (list, tuple, np.ndarray)) and
                    (not isinstance(values, np.ndarray) or values.ndim > 0),
                    'OPENCAD_PARTS', 'Expected point and triangle arrays.')
        vertices += len(part.points)
        triangles += len(part.triangles)
        require(vertices <= ceilings['vertices'] and triangles <= ceilings['triangles'],
                'OPENCAD_LIMIT', 'Aggregate geometry exceeds the part budget.')
        for values, kinds, scalar_type in ((part.points, 'fiu', numbers.Real),
                                            (part.triangles, 'iu', numbers.Integral)):
            if isinstance(values, np.ndarray):
                require(values.ndim == 2 and values.shape[1] == 3 and values.dtype.kind in kinds,
                        'OPENCAD_PARTS', 'Expected numeric Nx3 arrays.')
            else:
                for row in values:
                    require(isinstance(row, (list, tuple, np.ndarray)) and
                            (not isinstance(row, np.ndarray) or row.ndim == 1) and len(row) == 3 and
                            all(isinstance(item, scalar_type) and not isinstance(item, (bool, np.bool_))
                                for item in row),
                            'OPENCAD_PARTS', 'Expected rows of three numeric scalars.')
    meshes = []
    for index, part in enumerate(parts):
        try:
            points = np.asarray(part.points)
            faces = np.asarray(part.triangles)
        except (ValueError, TypeError, OverflowError):
            require(False, 'OPENCAD_PARTS', 'Invalid point or triangle arrays.')
        require(points.ndim == 2 and points.shape[1] == 3 and points.dtype.kind in 'fiu',
                'OPENCAD_PARTS', 'Points must be a numeric Nx3 array.')
        require(faces.ndim == 2 and faces.shape[1] == 3 and faces.dtype.kind in 'iu',
                'OPENCAD_PARTS', 'Triangles must be an integer Nx3 array.')
        meshes.append(Mesh(f'part-{index + 1:04d}', points.copy(), faces.copy(), name=part.name))
    geometry = Geometry(meshes, [dict(name='CAD part')])
    validate_geometry(geometry)
    matrix = conversion_matrix(source_basis='right-handed-z-up', unit_scale=0.001 if unit == 'mm' else 1.)
    geometry = transform_geometry(geometry, matrix)
    records = []
    for mesh in geometry.meshes:
        lower, upper = mesh.positions.min(axis=0), mesh.positions.max(axis=0)
        require(np.all(np.abs(lower) <= 1e9) and np.all(np.abs(upper) <= 1e9),
                'OPENCAD_PARTS', 'Converted bounds exceed the receipt range.')
        records.append(dict(id=mesh.id, name=mesh.name, vertices=len(mesh.positions),
                            triangles=len(mesh.triangles), bounds_m=dict(minimum=lower.tolist(), maximum=upper.tolist())))
    return PreparedParts(geometry, records, dict(deflection=deflections[0], angular=deflections[1]))
