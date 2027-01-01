"""Offline structural and stitch checks for a pre-weld cloth pattern mesh.

The evaluated positions are caller supplied. This module checks their shape
and seam separation; it does not infer how they were produced or validate a
simulation, body collision, normals, or an export.
"""
from __future__ import annotations

import math
from collections.abc import Mapping


STITCH_TOLERANCE_M = 0.001


def _coordinate(value, dimensions, what):
    if not isinstance(value, (tuple, list)) or len(value) != dimensions:
        raise ValueError(f'{what} must have {dimensions} coordinates')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in value):
        raise ValueError(f'{what} must be finite')
    return tuple(float(v) for v in value)


def _integer(value, what):
    if type(value) is not int or value < 0:
        raise ValueError(f'{what} must be a nonnegative integer')
    return value


def _area2(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _area3(a, b, c):
    u = tuple(b[i] - a[i] for i in range(3))
    v = tuple(c[i] - a[i] for i in range(3))
    return math.hypot(u[1] * v[2] - u[2] * v[1],
                      u[2] * v[0] - u[0] * v[2],
                      u[0] * v[1] - u[1] * v[0])


def check_mesh(mesh, evaluated_positions=None):
    """Check a ``mesh_pattern`` result and optional corresponding evaluated XYZs.

    Returns an explicit ``missing_samples`` status when evaluated positions
    have not been supplied. Stitch residuals compare current separation to
    each stored, metric rest separation before any seam welding.
    """
    if not isinstance(mesh, Mapping):
        raise ValueError('mesh must be a mapping')
    positions_raw = mesh.get('positions')
    pattern_raw = mesh.get('pattern_coordinates')
    uv_raw = mesh.get('texcoord_0')
    panels = mesh.get('panels')
    stitches = mesh.get('stitch_pairs')
    if not isinstance(positions_raw, (list, tuple)):
        raise ValueError('mesh positions must be a sequence')
    if not isinstance(pattern_raw, (list, tuple)) or len(pattern_raw) != len(positions_raw):
        raise ValueError('pattern coordinate count must match vertex count')
    if not isinstance(uv_raw, (list, tuple)) or len(uv_raw) != len(positions_raw):
        raise ValueError('mesh UV count must match vertex count')
    if not isinstance(panels, Mapping) or not panels:
        raise ValueError('mesh panels must be a nonempty mapping')
    if not isinstance(stitches, (list, tuple)):
        raise ValueError('mesh stitch_pairs must be a sequence')

    positions = [_coordinate(point, 3, 'mesh position') for point in positions_raw]
    [_coordinate(point, 2, 'pattern coordinate') for point in pattern_raw]
    uvs = [_coordinate(point, 2, 'mesh UV') for point in uv_raw]
    count = len(positions)
    owner = [None] * count
    panel_ranges = {}
    panel_triangles = {}
    for name, panel in panels.items():
        if not isinstance(name, str) or not name or not isinstance(panel, Mapping):
            raise ValueError('invalid panel entry')
        offset = _integer(panel.get('offset'), 'panel offset')
        panel_count = _integer(panel.get('count'), 'panel count')
        if panel_count == 0 or offset + panel_count > count:
            raise ValueError(f'panel {name} range is outside the mesh')
        for index in range(offset, offset + panel_count):
            if owner[index] is not None:
                raise ValueError('panel ranges overlap')
            owner[index] = name
        triangles = panel.get('triangles')
        if not isinstance(triangles, (list, tuple)) or not triangles:
            raise ValueError(f'panel {name} triangles must be a sequence')
        panel_triangles[name] = []
        for tri in triangles:
            if not isinstance(tri, (list, tuple)) or len(tri) != 3:
                raise ValueError(f'panel {name} has malformed triangle')
            ids = tuple(_integer(i, 'triangle index') for i in tri)
            if len(set(ids)) != 3 or any(i < offset or i >= offset + panel_count for i in ids):
                raise ValueError(f'panel {name} triangle index is outside its panel')
            if _area3(*(positions[i] for i in ids)) <= 0 or abs(_area2(*(uvs[i] for i in ids))) <= 0:
                raise ValueError(f'panel {name} has collapsed triangle or UV area')
            panel_triangles[name].append(ids)
        panel_ranges[name] = (offset, offset + panel_count)
    if count == 0 or any(name is None for name in owner):
        raise ValueError('panel ranges must cover every mesh vertex')
    if any(u < -1e-12 or u > 1 + 1e-12 or v < -1e-12 or v > 1 + 1e-12 for u, v in uvs):
        raise ValueError('UV coordinates are outside [0, 1]')

    parsed_stitches = []
    for pair in stitches:
        if not isinstance(pair, (list, tuple)) or len(pair) != 3:
            raise ValueError('malformed stitch pair')
        a, b, rest = pair
        a, b = _integer(a, 'stitch index'), _integer(b, 'stitch index')
        if a >= count or b >= count or a == b:
            raise ValueError('stitch index is outside the mesh or duplicated')
        if isinstance(rest, bool) or not isinstance(rest, (int, float)) or not math.isfinite(rest) or rest < 0:
            raise ValueError('stitch rest separation must be finite and nonnegative')
        parsed_stitches.append((a, b, float(rest)))

    if evaluated_positions is None:
        return {'status': 'missing_samples', 'vertex_count': count,
                'max_stitch_residual_m': None, 'offending_vertices': [], 'issues': ['evaluated positions missing']}
    if not isinstance(evaluated_positions, (list, tuple)) or len(evaluated_positions) != count:
        raise ValueError('evaluated position count must match mesh vertex count')
    evaluated = [_coordinate(point, 3, 'evaluated position') for point in evaluated_positions]
    for name, triangles in panel_triangles.items():
        if any(_area3(*(evaluated[i] for i in tri)) <= 0 for tri in triangles):
            raise ValueError(f'panel {name} has collapsed evaluated triangle')
    maximum = 0.0
    offenders = set()
    rounding_slack = 4 * math.ulp(STITCH_TOLERANCE_M)
    for a, b, rest in parsed_stitches:
        residual = abs(math.dist(evaluated[a], evaluated[b]) - rest)
        if not math.isfinite(residual):
            raise ValueError('stitch residual must be finite')
        if STITCH_TOLERANCE_M < residual <= STITCH_TOLERANCE_M + rounding_slack:
            residual = STITCH_TOLERANCE_M
        maximum = max(maximum, residual)
        if residual > STITCH_TOLERANCE_M:
            offenders.add((owner[a], a - panel_ranges[owner[a]][0]))
            offenders.add((owner[b], b - panel_ranges[owner[b]][0]))
    return {'status': 'ok' if not offenders else 'failed',
            'vertex_count': count, 'max_stitch_residual_m': maximum,
            'offending_vertices': sorted(offenders),
            'issues': [] if not offenders else ['stitch residual exceeds 0.001 m']}
