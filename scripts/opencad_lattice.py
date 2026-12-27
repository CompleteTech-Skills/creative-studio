"""A bounded, sampled gyroid sheet in a box, with coordinates in millimetres.

``gyroid_slab`` returns (vertices, triangles), indexed NumPy arrays. The box
runs from the origin to ``box_mm``. For g = sin(x)cos(y) + sin(y)cos(z) +
sin(z)cos(x), with coordinates scaled by 2*pi/cell_size_mm, the material is
approximately |g| < pi*wall_thickness_mm/cell_size_mm. This assumes a unit
magnitude for the dimensionless gradient of g: the actual normal thickness
varies with position, sampling and interpolation. It is not a distance field.

Boundary padding is negative and lies on the box faces. Interior samples are
at most 1e-6 grid steps inside those faces, so clipped walls are capped just
inside the box, not exactly on it. A fixed six-tetrahedron cube decomposition
and a global grid-edge cache give matching triangulations and welded seams.
Very small nonzero field values are biased outside to avoid iso-vertices.
This sampled construction does not guarantee feature fidelity or a manifold
for every parameter choice and is not a CAD boolean or a manufacturing check.
"""
import itertools
import math

import numpy as np

MAX_GRID_CELLS = 300_000
MAX_TRIANGLES = 2_000_000


def gyroid_slab(box_mm, cell_size_mm, wall_thickness_mm, grid_res=12,
                 max_triangles=MAX_TRIANGLES):
    """Mesh a box-clipped gyroid, limiting grid cubes and emitted triangles.

    ``grid_res`` is samples per period (at least 12). The nominal wall must
    span at least two grid steps. Inputs and triangle budget must be positive;
    the latter cannot exceed the OpenCAD contract's two-million limit.
    """
    def positive(value, name):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be a positive finite number')
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f'{name} must be a positive finite number') from None
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be a positive finite number')
        return value

    try:
        if len(box_mm) != 3:
            raise ValueError('box_mm must contain three dimensions')
        box = tuple(positive(v, 'box dimension') for v in box_mm)
    except TypeError:
        raise ValueError('box_mm must contain three dimensions') from None
    cell = positive(cell_size_mm, 'cell size')
    wall = positive(wall_thickness_mm, 'wall thickness')
    if isinstance(grid_res, bool) or not isinstance(grid_res, int) or grid_res < 12:
        raise ValueError('grid_res must be an integer of at least 12')
    if (isinstance(max_triangles, bool) or not isinstance(max_triangles, int)
            or not 1 <= max_triangles <= MAX_TRIANGLES):
        raise ValueError('invalid triangle budget')
    step = cell / grid_res
    # Both divisions can round a nominal two-step wall slightly below two.
    if not step or wall / step < 2 * (1 - 1e-15):
        raise ValueError('wall thickness requires at least two grid steps')
    # Check each ratio before ceil or allocation, including extreme floats.
    ratios = [v / step for v in box]
    if any(not math.isfinite(r) or r > MAX_GRID_CELLS for r in ratios):
        raise ValueError('grid exceeds work limit')
    counts = [max(1, math.ceil(r)) for r in ratios]
    if math.prod(n + 2 for n in counts) > MAX_GRID_CELLS:
        raise ValueError('grid exceeds work limit')
    axes = []
    for length, count in zip(box, counts):
        offset = min(length / count * 1e-6, length / 4)
        axis = np.concatenate(([0.0], np.linspace(offset, length - offset, count + 1), [length]))
        if not np.all(np.diff(axis) > 0):
            raise ValueError('box dimensions exceed floating point resolution')
        axes.append(axis)
    shape = tuple(len(a) for a in axes)
    x, y, z = np.meshgrid(*(a / cell * (2 * np.pi) for a in axes), indexing='ij')
    g = np.sin(x)*np.cos(y) + np.sin(y)*np.cos(z) + np.sin(z)*np.cos(x)
    values = np.pi * (wall / cell) - np.abs(g)
    if not np.isfinite(values).all():
        raise ValueError('parameters exceed floating point range')
    values[np.abs(values) < 1e-12] = -1e-12
    values[[0, -1], :, :] = -1
    values[:, [0, -1], :] = -1
    values[:, :, [0, -1]] = -1

    vertices, faces, edge_cache = [], [], {}
    # Freudenthal tetrahedra share the same diagonals on neighboring cubes.
    tetrahedra = []
    for order in itertools.permutations(range(3)):
        p = [0, 0, 0]
        corners = [(0, 0, 0)]
        for dim in order:
            p[dim] = 1
            corners.append(tuple(p))
        tetrahedra.append(corners)

    def intersection(a, b):
        key = tuple(sorted((a, b)))
        if key not in edge_cache:
            va, vb = values[a], values[b]
            t = va / (va - vb)
            point = tuple(axes[d][a[d]] + t * (axes[d][b[d]] - axes[d][a[d]])
                          for d in range(3))
            edge_cache[key] = len(vertices)
            vertices.append(point)
        return edge_cache[key]

    def emit(indices, inside, outside):
        if len(faces) >= max_triangles:
            raise ValueError('triangle budget exceeded')
        a, b, c = (np.asarray(vertices[i]) for i in indices)
        inward = np.mean([[axes[d][p[d]] for d in range(3)] for p in inside], axis=0)
        outward = np.mean([[axes[d][p[d]] for d in range(3)] for p in outside], axis=0)
        if np.dot(np.cross(b - a, c - a), outward - inward) < 0:
            indices = (indices[0], indices[2], indices[1])
        faces.append(indices)

    for base in itertools.product(*(range(n - 1) for n in shape)):
        for tetra in tetrahedra:
            points = [tuple(base[d] + corner[d] for d in range(3)) for corner in tetra]
            inside = [p for p in points if values[p] > 0]
            outside = [p for p in points if values[p] < 0]
            if not inside or not outside:
                continue
            if len(inside) == 1:
                emit(tuple(intersection(inside[0], p) for p in outside), inside, outside)
            elif len(outside) == 1:
                emit(tuple(intersection(p, outside[0]) for p in inside), inside, outside)
            else:
                a, b = inside
                c, d = outside
                ac, ad = intersection(a, c), intersection(a, d)
                bc, bd = intersection(b, c), intersection(b, d)
                emit((ac, ad, bd), inside, outside)
                emit((ac, bd, bc), inside, outside)
    return np.asarray(vertices, dtype=float).reshape(-1, 3), np.asarray(faces, dtype=np.int64).reshape(-1, 3)
