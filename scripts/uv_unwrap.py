"""Deterministic offline box projection for native indexed meshes."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import math
from numbers import Integral

import numpy as np

from rig_errors import RigError, require
from uv_diagnostics import inspect_uvs


def _signed_axis(face):
    # Float64 cross products and even edge subtraction can lose the dominant
    # component. Treat the accepted float64 coordinates as exact rationals.
    points = [[Fraction.from_float(float(value)) for value in point] for point in face]
    u = [points[1][i] - points[0][i] for i in range(3)]
    v = [points[2][i] - points[0][i] for i in range(3)]
    normal = [u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2],
              u[0]*v[1] - u[1]*v[0]]
    axis = max(range(3), key=lambda i: abs(normal[i]))
    require(normal[axis] != 0, 'UV_GEOMETRY', 'Mesh contains degenerate triangles.')
    return axis * 2 + int(normal[axis] < 0)


def box_project(mesh, margin=0.01):
    """Return a new mesh with TEXCOORD_0, or raise RigError for unsupported input.

    Faces are grouped by signed dominant normal; ties prefer X, then Y, then Z.
    Six fixed tiles occupy a 3-by-2 grid. Margin is the inset in UV units on
    every side of each tile. A chart preserves aspect ratio. Faces that overlap
    within a projection are rejected rather than silently producing bad UVs.
    Vertex arrays and morph deltas are duplicated at signed-axis seams.
    Tangent attributes and tangent morph deltas are unsupported because the
    replacement UVs require a new tangent basis.
    """
    require(isinstance(margin, (int, float)) and not isinstance(margin, bool)
            and math.isfinite(margin) and 0 <= margin < 1/6,
            'UV_MARGIN', 'Margin must be finite and in [0, 1/6).')
    require('TANGENT' not in mesh.attributes
            and all('TANGENT' not in fields for fields in mesh.morphs.values()),
            'UV_TANGENT', 'Mesh tangent attributes and tangent morph deltas must be removed or recomputed for the new UVs.')
    positions = np.asarray(mesh.positions)
    triangles = np.asarray(mesh.triangles)
    require(positions.ndim == 2 and positions.shape[1] == 3 and len(positions) > 0,
            'UV_GEOMETRY', 'Positions must be a nonempty Nx3 array.')
    require(triangles.ndim == 2 and triangles.shape[1] == 3 and len(triangles) > 0
            and np.issubdtype(triangles.dtype, np.integer)
            and np.all(triangles >= 0) and np.all(triangles < len(positions)),
            'UV_GEOMETRY', 'Triangles must be a nonempty indexed triangle array.')
    try:
        p = positions.astype(np.float64)
        valid = (np.all(np.isfinite(p)) and np.all(np.abs(p) <= 1e50)
                 and all(float(x) == (int(x) if isinstance(x, Integral) else x)
                         for x in positions.flat))
    except (ValueError, TypeError, OverflowError):
        valid = False
    require(valid, 'UV_GEOMETRY', 'Positions must be finite, bounded and exactly representable as float64.')
    for name, values in list(mesh.attributes.items()) + [(f'{target}/{name}', values)
                            for target, fields in mesh.morphs.items() for name, values in fields.items()]:
        require(np.asarray(values).ndim > 0 and len(values) == len(positions),
                'UV_GEOMETRY', f'Vertex array {name} must match the position count.')

    groups = np.array([_signed_axis(face) for face in p[triangles]], dtype=int)
    charts = {}
    for group in sorted(set(groups.tolist())):
        axis = group // 2
        dimensions = [(1, 2), (2, 0), (0, 1)][axis]
        indices = np.unique(triangles[groups == group])
        points = p[indices][:, dimensions]
        low, high = points.min(axis=0), points.max(axis=0)
        extent = high - low
        scale = min((1/3 - 2*margin) / extent[0], (1/2 - 2*margin) / extent[1])
        require(math.isfinite(scale) and scale > 0, 'UV_GEOMETRY', 'Projection cannot be represented at this scale.')
        origin = np.array([(group % 3)/3 + margin, (group // 3)/2 + margin])
        upper = np.array([((group % 3) + 1)/3 - margin, ((group // 3) + 1)/2 - margin])
        charts[group] = (dimensions, low, scale, origin, upper)

    remap, source, uv, result_triangles = {}, [], [], []
    for face, group in zip(triangles, groups):
        result_face = []
        dims, low, scale, origin, upper = charts[group]
        for vertex in face:
            key = (int(vertex), int(group))
            if key not in remap:
                remap[key] = len(source)
                source.append(int(vertex))
                # Rounding in the scale and offset can cross a shared tile edge.
                uv.append(np.clip(origin + (p[vertex, list(dims)] - low) * scale, origin, upper))
            result_face.append(remap[key])
        result_triangles.append(result_face)
    source = np.array(source, dtype=np.int64)
    attributes = {name: np.asarray(values)[source].copy() for name, values in mesh.attributes.items()}
    attributes['TEXCOORD_0'] = np.asarray(uv)
    morphs = {target: {name: np.asarray(values)[source].copy() for name, values in fields.items()}
              for target, fields in mesh.morphs.items()}
    result = replace(mesh, positions=positions[source].copy(), triangles=np.asarray(result_triangles, dtype=np.int64),
                     attributes=attributes, morphs=morphs, morph_defaults=mesh.morph_defaults.copy())
    try:
        report = inspect_uvs(result)
    except RigError as exc:
        raise RigError('UV_GEOMETRY', 'Projected mesh cannot be inspected: ' + str(exc)) from exc
    require(report['out_of_range_ratio'] == 0 and report['degenerate_uv_triangles'] == 0
            and report['degenerate_3d_triangles'] == 0, 'UV_GEOMETRY',
            'Projection produced invalid bounds or degenerate triangles.')
    require(report['overlapping_triangle_pairs'] == 0, 'UV_OVERLAP',
            'Box projection produced overlapping faces; this geometry needs another unwrap method.',
            observed=report['overlapping_triangle_pairs'])
    return result
