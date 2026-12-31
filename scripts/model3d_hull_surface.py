"""Indexed exposed-cell surface extraction for calibrated visual hulls.

The mesh is the boundary of inferred occupied cells on their original metric
grid. It does not smooth the boundary or add unobserved detail.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

from rig_errors import require

DEFAULT_MAX_FACES = 1_000_000
DEFAULT_MAX_MEMORY_BYTES = 256 * 1024 * 1024


def _whole(value, name, minimum=1, maximum=2**53 - 1):
    require(isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value)) and int(value) == value
            and minimum <= value <= maximum,
            'MODEL3D_HULL_SURFACE', f'{name} must be a whole number in [{minimum}, {maximum}].')
    return int(value)


def build_hull_surface(bounds, grid_shape, retained_cells, *, views=(),
                       max_faces=DEFAULT_MAX_FACES,
                       max_memory_bytes=DEFAULT_MAX_MEMORY_BYTES):
    """Build an indexed triangular mesh from retained visual-hull cell indices.

    Coordinates retain the original metric grid. ``views`` accepts view IDs or
    view/contradiction records; their IDs and supplied contradiction summaries
    are carried alongside the editable mesh as evidence.
    """
    try:
        box = np.asarray(bounds, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        box = np.empty((0,))
    require(box.shape == (2, 3) and np.isfinite(box).all() and np.all(box[1] > box[0]),
            'MODEL3D_HULL_SURFACE', 'bounds must be finite [[min x,y,z], [max x,y,z]] with positive extents.')
    require(isinstance(grid_shape, (list, tuple, np.ndarray)) and len(grid_shape) == 3,
            'MODEL3D_HULL_SURFACE', 'grid_shape must contain three dimensions.')
    shape = tuple(_whole(v, 'grid dimension', 1, 1_000_000) for v in grid_shape)
    face_limit = _whole(max_faces, 'max_faces')
    memory_limit = _whole(max_memory_bytes, 'max_memory_bytes')
    require(isinstance(retained_cells, (list, tuple)) and len(retained_cells) > 0,
            'MODEL3D_HULL_EMPTY', 'Cannot build a surface from empty occupancy.')
    occupied = set()
    for cell in retained_cells:
        require(isinstance(cell, (list, tuple, np.ndarray)) and len(cell) == 3,
                'MODEL3D_HULL_SURFACE', 'Each retained cell must have three grid indices.')
        index = tuple(_whole(v, 'cell index', 0, shape[i] - 1) for i, v in enumerate(cell))
        require(index not in occupied, 'MODEL3D_HULL_SURFACE', 'Retained cell indices must be unique.')
        occupied.add(index)

    # Diagonal contacts can be hidden by a route elsewhere in the solid. Edge
    # pairs need a bridge in their shared 2D neighborhood; corner pairs need a
    # face-connected path inside their shared local 2x2x2 block.
    for x, y, z in occupied:
        cell = (x, y, z)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == dy == dz == 0 or abs(dx) + abs(dy) + abs(dz) == 1:
                        continue
                    other = (x + dx, y + dy, z + dz)
                    if other not in occupied or cell >= other:
                        continue
                    if abs(dx) + abs(dy) + abs(dz) == 2:
                        shared = []
                        for axis, delta in enumerate((dx, dy, dz)):
                            if delta:
                                neighbor = list(cell)
                                neighbor[axis] += delta
                                shared.append(tuple(neighbor))
                        if not any(neighbor in occupied for neighbor in shared):
                            require(False, 'MODEL3D_HULL_CONTACT',
                                    'Edge or corner contact between occupied cells prevents a manifold solid.')
                        continue
                    lower = tuple(min(cell[i], other[i]) for i in range(3))
                    local_cells = {
                        (local_x, local_y, local_z)
                        for local_x in (lower[0], lower[0] + 1)
                        for local_y in (lower[1], lower[1] + 1)
                        for local_z in (lower[2], lower[2] + 1)
                        if (local_x, local_y, local_z) in occupied
                    }
                    reachable = {cell}
                    pending = [cell]
                    while pending:
                        current = pending.pop()
                        for axis in range(3):
                            for step in (-1, 1):
                                neighbor = list(current)
                                neighbor[axis] += step
                                neighbor = tuple(neighbor)
                                if neighbor in local_cells and neighbor not in reachable:
                                    reachable.add(neighbor)
                                    pending.append(neighbor)
                    if other not in reachable:
                        require(False, 'MODEL3D_HULL_CONTACT',
                                'Edge or corner contact between occupied cells prevents a manifold solid.')

    # Each corner cycle has outward winding for its direction in right-handed xyz.
    sides = (
        ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
        ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
        ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
        ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
        ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
        ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
    )
    exposed_quads = sum(
        1 for cell in occupied for delta, _ in sides
        if tuple(cell[i] + delta[i] for i in range(3)) not in occupied
    )
    face_count = exposed_quads * 2
    require(face_count <= face_limit, 'MODEL3D_HULL_LIMIT', 'Triangle face budget exceeded before mesh allocation.')
    # Includes Python container/index overhead and temporary output records,
    # not just the packed coordinate and triangle numbers.
    estimated_bytes = exposed_quads * 1024
    require(estimated_bytes <= memory_limit, 'MODEL3D_HULL_LIMIT',
            'Mesh memory budget exceeded before mesh allocation.')

    grid_extent = box[1] - box[0]
    require(np.isfinite(grid_extent).all(), 'MODEL3D_HULL_SURFACE',
            'Metric bounds must have finite representable extents.')
    spacing = grid_extent / np.asarray(shape, dtype=np.float64)
    vertices, vertex_ids, triangles = [], {}, []
    for cell in sorted(occupied):
        for delta, corners in sides:
            neighbor = tuple(cell[i] + delta[i] for i in range(3))
            if neighbor in occupied:
                continue
            quad = []
            for corner in corners:
                lattice = tuple(cell[i] + corner[i] for i in range(3))
                if lattice not in vertex_ids:
                    vertex_ids[lattice] = len(vertices)
                    point = box[0] + np.asarray(lattice, dtype=np.float64) * spacing
                    vertices.append(tuple(float(v) for v in point))
                quad.append(vertex_ids[lattice])
            triangles.extend(((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])))

    view_evidence = []
    for view in views:
        if isinstance(view, dict):
            identifier = view.get('id', view.get('view_id'))
            record = {'view_id': identifier} if isinstance(identifier, str) else {}
            if 'count' in view:
                record['contradictions'] = int(view['count'])
            elif 'contradictions' in view:
                record['contradictions'] = view['contradictions']
            if record:
                view_evidence.append(record)
        elif isinstance(view, str):
            view_evidence.append({'view_id': view})
    return {
        'vertices': vertices,
        'faces': [tuple(face) for face in triangles],
        'volume': float(len(occupied) * np.prod(spacing)),
        'dimensions': [float(v) for v in np.ptp(np.asarray(vertices, dtype=np.float64), axis=0)],
        'occupancy_label': 'inferred',
        'view_evidence': view_evidence,
        'grid_shape': list(shape),
        'retained_cells': [list(cell) for cell in sorted(occupied)],
    }
