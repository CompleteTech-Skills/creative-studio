"""Deterministic vertical support queries over evaluated Scene3D meshes.

Mesh bindings are caller-owned local-space triangle data. Each binding pins its
node identity and evaluated world matrix so geometry cannot silently be reused
after the graph has changed.
"""
from __future__ import annotations

import math

import numpy as np

from scene3d_graph import require


_MATRIX_TOLERANCE = 1e-9
_GEOMETRY_LIMIT = 200000


def _matrix(value, label):
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        require(False, label + ' must be a finite affine matrix.', 'SCENE3D_SUPPORT')
    require(result.shape == (4, 4) and np.isfinite(result).all() and
            np.allclose(result[3], [0., 0., 0., 1.], atol=1e-10, rtol=0),
            label + ' must be a finite affine matrix.', 'SCENE3D_SUPPORT')
    return result


def _geometry(binding):
    require(isinstance(binding, dict) and
            set(binding) == {'node_id', 'world_matrix', 'vertices', 'triangles'},
            'Mesh binding must contain node_id, world_matrix, vertices and triangles.',
            'SCENE3D_SUPPORT')
    try:
        vertices = np.asarray(binding['vertices'], dtype=np.float64)
        raw_faces = np.asarray(binding['triangles'])
    except (TypeError, ValueError, OverflowError):
        require(False, 'Mesh binding geometry must be numeric.', 'SCENE3D_SUPPORT')
    require(vertices.ndim == 2 and vertices.shape[1:] == (3,) and
            3 <= len(vertices) <= _GEOMETRY_LIMIT and np.isfinite(vertices).all() and
            (np.abs(vertices) <= 1_000_000).all(),
            'Mesh binding vertices are malformed or exceed the geometry limit.',
            'SCENE3D_SUPPORT')
    require(raw_faces.ndim == 2 and raw_faces.shape[1:] == (3,) and
            1 <= len(raw_faces) <= _GEOMETRY_LIMIT and raw_faces.dtype.kind in 'iu' and
            raw_faces.min() >= 0 and raw_faces.max() < len(vertices),
            'Mesh binding triangles are malformed or out of range.', 'SCENE3D_SUPPORT')
    faces = raw_faces.astype(np.int64, copy=False)
    corners = vertices[faces]
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0],
                                    corners[:, 2] - corners[:, 0]), axis=1)
    require(np.isfinite(areas).all() and (areas > 1e-12).all(),
            'Mesh binding contains degenerate triangles.', 'SCENE3D_SUPPORT')
    return vertices, faces


def _point_height(x, z, triangle):
    """Return interpolated height when (x,z) lies in a triangle, else None."""
    a, b, c = triangle
    # Barycentric coordinates in the XZ projection. Degenerate projections are
    # vertical faces and cannot support a vertical footprint probe.
    denominator = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2])
    if abs(denominator) <= 1e-14:
        return None
    u = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / denominator
    v = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / denominator
    w = 1. - u - v
    if min(u, v, w) < -1e-10:
        return None
    return float(u * a[1] + v * b[1] + w * c[1])


def query_support(graph, probes, mesh_bindings, max_distance, max_slope_degrees=45.):
    """Find the highest upward-facing surface below each world-space probe.

    ``mesh_bindings`` maps node IDs to exact evaluated local-mesh bindings with
    fields ``node_id``, ``world_matrix``, ``vertices`` and ``triangles``. Slope
    is measured from world up. Shared edges and equal-height surfaces resolve
    by node ID, then face index, independent of input mapping order.

    Returns ``contacts`` (one contact or ``None`` per probe), separate index
    lists ``missing_support`` and ``slope_failures``, and simple query counters.
    """
    require(type(max_distance) in (int, float) and math.isfinite(max_distance) and
            max_distance >= 0., 'max_distance must be finite and nonnegative.', 'SCENE3D_SUPPORT')
    require(type(max_slope_degrees) in (int, float) and math.isfinite(max_slope_degrees) and
            0. <= max_slope_degrees <= 90.,
            'max_slope_degrees must be between zero and 90.', 'SCENE3D_SUPPORT')
    require(isinstance(mesh_bindings, (dict, list, tuple)),
            'mesh_bindings must be a mapping or sequence of bindings.', 'SCENE3D_SUPPORT')
    try:
        probe_values = np.asarray(probes, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        require(False, 'Probes must be finite world-space XYZ points.', 'SCENE3D_SUPPORT')
    require(probe_values.ndim == 2 and probe_values.shape[1:] == (3,) and
            len(probe_values) <= 100000 and np.isfinite(probe_values).all(),
            'Probes must be finite world-space XYZ points.', 'SCENE3D_SUPPORT')

    evaluated = graph.evaluate_base()
    prepared = []
    bindings = list(mesh_bindings.values()) if isinstance(mesh_bindings, dict) else list(mesh_bindings)
    require(len(bindings) <= 10000, 'Too many mesh bindings.', 'SCENE3D_SUPPORT')
    require(all(isinstance(item, dict) and isinstance(item.get('node_id'), str) for item in bindings),
            'Mesh binding node identity is missing or stale.', 'SCENE3D_SUPPORT')
    bindings.sort(key=lambda item: item['node_id'])
    require(len({item['node_id'] for item in bindings}) == len(bindings),
            'Duplicate mesh binding node identity.', 'SCENE3D_SUPPORT')
    for binding in bindings:
        node_id = binding['node_id']
        require(node_id in evaluated,
                'Mesh binding node identity is missing or stale.', 'SCENE3D_SUPPORT')
        current = np.asarray(evaluated[node_id]['world_matrix'], dtype=np.float64)
        pinned = _matrix(binding.get('world_matrix'), 'Binding world_matrix')
        require(np.allclose(pinned, current, atol=_MATRIX_TOLERANCE, rtol=_MATRIX_TOLERANCE),
                'Mesh binding world matrix is stale for node ' + node_id + '.', 'SCENE3D_SUPPORT')
        vertices, faces = _geometry(binding)
        world = current
        transformed = (world[:3, :3] @ vertices.T).T + world[:3, 3]
        normal_matrix = np.linalg.inv(world[:3, :3]).T
        corners = transformed[faces]
        local_corners = vertices[faces]
        local_normals = np.cross(local_corners[:, 1] - local_corners[:, 0],
                                 local_corners[:, 2] - local_corners[:, 0])
        normals = (normal_matrix @ local_normals.T).T
        normal_lengths = np.linalg.norm(normals, axis=1)
        require(np.isfinite(normal_lengths).all() and (normal_lengths > 1e-12).all(),
                'Mesh binding transform produces invalid normals.', 'SCENE3D_SUPPORT')
        normals /= normal_lengths[:, None]
        bounds = (transformed.min(axis=0), transformed.max(axis=0))
        prepared.append((node_id, corners, normals, bounds))

    contacts, missing, slopes = [], [], []
    stats = {'triangle_tests': 0, 'bounds_rejected': 0}
    slope_cosine = math.cos(math.radians(float(max_slope_degrees)))
    for probe_index, probe in enumerate(probe_values):
        candidates, any_under_range = [], False
        low_y = float(probe[1] - max_distance)
        for node_id, triangles, normals, (minimum, maximum) in prepared:
            if (probe[0] < minimum[0] - 1e-10 or probe[0] > maximum[0] + 1e-10 or
                    probe[2] < minimum[2] - 1e-10 or probe[2] > maximum[2] + 1e-10 or
                    maximum[1] < low_y - 1e-10 or minimum[1] > probe[1] + 1e-10):
                stats['bounds_rejected'] += 1
                continue
            for face_index, triangle in enumerate(triangles):
                # Per-face AABB check keeps expensive barycentric work bounded
                # after the node-level broad phase.
                if (probe[0] < triangle[:, 0].min() - 1e-10 or probe[0] > triangle[:, 0].max() + 1e-10 or
                        probe[2] < triangle[:, 2].min() - 1e-10 or probe[2] > triangle[:, 2].max() + 1e-10 or
                        triangle[:, 1].max() < low_y - 1e-10 or triangle[:, 1].min() > probe[1] + 1e-10):
                    continue
                stats['triangle_tests'] += 1
                y = _point_height(float(probe[0]), float(probe[2]), triangle)
                if y is None:
                    continue
                gap = float(probe[1] - y)
                if gap < -1e-10 or gap > max_distance + 1e-10:
                    continue
                any_under_range = True
                normal = normals[face_index]
                if normal[1] + 1e-12 < slope_cosine or normal[1] <= 0.:
                    continue
                candidates.append((y, node_id, face_index, normal, gap))
        if not candidates:
            contacts.append(None)
            (slopes if any_under_range else missing).append(probe_index)
            continue
        # Highest world Y wins; exact ties use stable identity and face order.
        best_height = max(item[0] for item in candidates)
        tied = [item for item in candidates if abs(item[0] - best_height) <= 1e-10]
        y, node_id, face_index, normal, gap = min(tied, key=lambda item: (item[1], item[2]))
        contacts.append({'node_id': node_id, 'face_index': face_index,
                         'point': [float(probe[0]), float(y), float(probe[2])],
                         'normal': normal.tolist(), 'gap': float(gap)})
    return {'contacts': contacts, 'missing_support': missing,
            'slope_failures': slopes, 'stats': stats}

