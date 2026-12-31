"""Indexed exposed-cell surface extraction for calibrated visual hulls.

The mesh is the boundary of inferred occupied cells on their original metric
grid. It does not smooth the boundary or add unobserved detail.
"""
from __future__ import annotations

from itertools import product
import math
import numbers

import numpy as np

from rig_errors import require

DEFAULT_MAX_FACES = 1_000_000
DEFAULT_MAX_MEMORY_BYTES = 256 * 1024 * 1024

# Conservative estimates for 64-bit Python containers. Each cell needs an
# index tuple and integers, set capacity, sorting space and an output list.
_BYTES_PER_CELL = 384
_BYTES_PER_QUAD = 1024  # shared vertices, index map and two triangles
_BYTES_PER_VIEW = 256  # evidence dictionary, count and list slot


def _whole(value, name, minimum=1, maximum=2**53 - 1):
    require(isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value)) and int(value) == value
            and minimum <= value <= maximum,
            'MODEL3D_HULL_SURFACE', f'{name} must be a whole number in [{minimum}, {maximum}].')
    return int(value)


def _face_connected(octants):
    # The three bits of each octant index encode its side of the vertex on
    # each axis. Flipping one bit crosses a shared face.
    remaining = set(octants)
    pending = [remaining.pop()]
    while pending:
        current = pending.pop()
        for bit in (1, 2, 4):
            neighbor = current ^ bit
            if neighbor in remaining:
                remaining.remove(neighbor)
                pending.append(neighbor)
    return not remaining


def _check_vertex(lattice, occupied):
    # At a boundary vertex both sides are present. Each must form one local
    # component, or the incident faces pinch at an edge or split into fans.
    x, y, z = lattice
    local = product((x - 1, x), (y - 1, y), (z - 1, z))
    solid = {i for i, cell in enumerate(local) if cell in occupied}
    require(_face_connected(solid) and _face_connected(set(range(8)) - solid),
            'MODEL3D_HULL_CONTACT', 'Edge or corner contact prevents a manifold solid.')


def _metric_dimensions(origin, spacing, occupied):
    dimensions = []
    for axis in range(3):
        # Check distinct used planes in order, including gaps between solids.
        indices = sorted({cell[axis] for cell in occupied})
        first = origin[axis] + indices[0] * spacing[axis]
        previous_index, previous = -1, -math.inf
        for index in indices:
            for plane in (index, index + 1):
                if plane == previous_index:
                    continue
                coordinate = origin[axis] + plane * spacing[axis]
                require(math.isfinite(coordinate) and coordinate > previous,
                        'MODEL3D_HULL_SURFACE', 'Metric grid planes must be finite and strictly increasing.')
                if plane == index + 1:
                    # Compare the emitted cell width to the step used for volume.
                    # At a large origin, even distinct planes can be far off.
                    require(math.isclose(coordinate - previous, spacing[axis], rel_tol=1e-9),
                            'MODEL3D_HULL_SURFACE', 'Metric grid planes must preserve cell spacing.')
                previous_index, previous = plane, coordinate
        dimensions.append(previous - first)
    require(all(math.isfinite(d) and d > 0 for d in dimensions),
            'MODEL3D_HULL_SURFACE', 'Metric dimensions must be finite and positive.')
    return dimensions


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
    cell_bytes = len(retained_cells) * _BYTES_PER_CELL
    require(cell_bytes <= memory_limit, 'MODEL3D_HULL_LIMIT',
            'Cell memory budget exceeded before occupancy allocation.')
    occupied = set()
    for cell in retained_cells:
        require(isinstance(cell, (list, tuple, np.ndarray)) and len(cell) == 3,
                'MODEL3D_HULL_SURFACE', 'Each retained cell must have three grid indices.')
        index = tuple(_whole(v, 'cell index', 0, shape[i] - 1) for i, v in enumerate(cell))
        require(index not in occupied, 'MODEL3D_HULL_SURFACE', 'Retained cell indices must be unique.')
        occupied.add(index)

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
    estimated_bytes = cell_bytes + exposed_quads * _BYTES_PER_QUAD
    require(estimated_bytes <= memory_limit, 'MODEL3D_HULL_LIMIT',
            'Mesh memory budget exceeded before mesh allocation.')

    origin, upper = box.tolist()
    spacing = tuple((upper[i] - origin[i]) / shape[i] for i in range(3))
    dimensions = _metric_dimensions(origin, spacing, occupied)
    volume = len(occupied) * math.prod(spacing)
    require(math.isfinite(volume) and volume > 0, 'MODEL3D_HULL_SURFACE',
            'Metric volume must be finite and positive.')

    vertices, vertex_ids, triangles = [], {}, []
    ordered_cells = sorted(occupied)
    for cell in ordered_cells:
        for delta, corners in sides:
            neighbor = tuple(cell[i] + delta[i] for i in range(3))
            if neighbor in occupied:
                continue
            quad = []
            for corner in corners:
                lattice = tuple(cell[i] + corner[i] for i in range(3))
                if lattice not in vertex_ids:
                    _check_vertex(lattice, occupied)
                    vertex_ids[lattice] = len(vertices)
                    vertices.append(tuple(origin[i] + lattice[i] * spacing[i] for i in range(3)))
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
        elif isinstance(view, str):
            record = {'view_id': view}
        else:
            continue
        if record:
            estimated_bytes += _BYTES_PER_VIEW
            require(estimated_bytes <= memory_limit, 'MODEL3D_HULL_LIMIT',
                    'View evidence exceeds the mesh memory budget.')
            view_evidence.append(record)
    return {
        'vertices': vertices,
        'faces': triangles,
        'volume': volume,
        'dimensions': dimensions,
        'occupancy_label': 'inferred',
        'view_evidence': view_evidence,
        'grid_shape': list(shape),
        'retained_cells': [list(cell) for cell in ordered_cells],
    }
