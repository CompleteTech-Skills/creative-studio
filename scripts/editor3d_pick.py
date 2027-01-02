"""Pixel-click picking for admitted Editor3D triangle meshes.

Connects raster clicks to ``editor3d_selection.select`` using Camera3D
``screen_ray`` and the current evaluated camera matrices. Excludes bone
handles, a general spatial acceleration index, and browser UI.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import math

import numpy as np

import camera3d_math
from editor3d_contracts import _error, contract_hash, validate_runtime_state
import editor3d_selection

MAX_CANDIDATES = 256
MAX_VERTICES_PER_MESH = 200_000
MAX_TRIANGLES_PER_MESH = 200_000
MAX_TOTAL_TRIANGLES = 500_000
MESH_NODE_TYPES = frozenset({'mesh', 'primitive', 'instance', 'character'})
TIE_TOLERANCE_M = 1e-9
RAY_PARALLEL_EPS = 1e-12
BARY_EPS = 1e-9
CLIP_EPS = 1e-9
_BINDING_KEYS = frozenset({
    'native_node_id', 'mesh_id', 'positions', 'triangles', 'positions_space',
    'world_matrix', 'visible', 'geometry_sha256',
    'project_id', 'scene_id', 'base_revision', 'base_project_sha256',
})


def _positive_budget(value, maximum, label):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        _error('PICK_LIMIT', f'{label} must be an integer in 1..{maximum}.')
    return value


def _nonempty_id(value, label):
    if not isinstance(value, str) or not value:
        _error('PICK_BINDING', f'{label} must be a nonempty string.')
    return value


def _geometry_arrays(positions, triangles, max_triangles_per_mesh):
    try:
        pos = np.asarray(positions, dtype=float)
    except (TypeError, ValueError, OverflowError):
        _error('PICK_GEOMETRY', 'Mesh positions must be a finite numeric (V, 3) array.')
    if pos.ndim != 2 or pos.shape[1] != 3 or not 3 <= pos.shape[0] <= MAX_VERTICES_PER_MESH:
        _error('PICK_GEOMETRY', f'Mesh positions must have shape (V, 3) with 3 <= V <= {MAX_VERTICES_PER_MESH}.')
    if not np.isfinite(pos).all():
        _error('PICK_GEOMETRY', 'Mesh positions must contain only finite numbers.')

    try:
        raw_tris = np.asarray(triangles)
    except (TypeError, ValueError, OverflowError):
        _error('PICK_GEOMETRY', 'Mesh triangles must be an integer (T, 3) array.')
    if raw_tris.ndim != 2 or raw_tris.shape[1] != 3 or raw_tris.dtype.kind not in 'iu':
        _error('PICK_GEOMETRY', 'Mesh triangles must be a strict integer (T, 3) array.')
    if raw_tris.shape[0] < 1:
        _error('PICK_GEOMETRY', 'Mesh triangles must contain at least one triangle.')
    if raw_tris.shape[0] > max_triangles_per_mesh:
        _error('PICK_LIMIT', f'Mesh exceeds triangle budget of {max_triangles_per_mesh}.')
    tris = np.asarray(raw_tris, dtype=np.int64)
    if int(tris.min()) < 0 or int(tris.max()) >= pos.shape[0]:
        _error('PICK_GEOMETRY', 'Triangle index is outside the vertex array.')
    return np.ascontiguousarray(pos, dtype=np.float64), np.ascontiguousarray(tris, dtype=np.int64)


def _geometry_digest(positions, triangles):
    digest = hashlib.sha256()
    digest.update(str(positions.shape).encode('ascii'))
    digest.update(positions.tobytes())
    digest.update(str(triangles.shape).encode('ascii'))
    digest.update(triangles.tobytes())
    return digest.hexdigest()


def _affine_matrix(value, label):
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        _error('PICK_TRANSFORM', f'{label} must be a finite 4x4 affine matrix.')
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        _error('PICK_TRANSFORM', f'{label} must be a finite 4x4 affine matrix.')
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        _error('PICK_TRANSFORM', f'{label} must be affine with bottom row [0, 0, 0, 1].')
    return matrix


def bind_mesh(native_node_id, mesh_id, positions, triangles, *, positions_space,
              world_matrix=None, visible=True, project_id=None, scene_id=None,
              base_revision=None, base_project_sha256=None,
              max_triangles_per_mesh=MAX_TRIANGLES_PER_MESH):
    """Create a validated, hash-stamped mesh binding for ``pick_and_select``.

    Use ``positions_space='world'`` for already-evaluated world positions (no
    ``world_matrix`` allowed) or ``positions_space='local'`` with a required
    ``world_matrix`` that will be applied exactly once.
    """
    _nonempty_id(native_node_id, 'native_node_id')
    _nonempty_id(mesh_id, 'mesh_id')
    max_tris = _positive_budget(max_triangles_per_mesh, MAX_TRIANGLES_PER_MESH, 'max_triangles_per_mesh')
    if positions_space not in ('local', 'world'):
        _error('PICK_BINDING', "positions_space must be 'local' or 'world'.")
    if not isinstance(visible, bool):
        _error('PICK_BINDING', 'visible must be a boolean.')
    if positions_space == 'world' and world_matrix is not None:
        _error('PICK_TRANSFORM', "Do not pass world_matrix when positions_space='world'.")
    if positions_space == 'local' and world_matrix is None:
        _error('PICK_TRANSFORM', "world_matrix is required when positions_space='local'.")
    pos, tris = _geometry_arrays(positions, triangles, max_tris)
    matrix = None if world_matrix is None else _affine_matrix(world_matrix, 'world_matrix').tolist()
    binding = {
        'native_node_id': native_node_id,
        'mesh_id': mesh_id,
        'positions': pos.tolist(),
        'triangles': tris.tolist(),
        'positions_space': positions_space,
        'world_matrix': matrix,
        'visible': visible,
        'geometry_sha256': _geometry_digest(pos, tris),
    }
    if project_id is not None:
        binding['project_id'] = _nonempty_id(project_id, 'project_id')
    if scene_id is not None:
        binding['scene_id'] = _nonempty_id(scene_id, 'scene_id')
    if base_revision is not None:
        if isinstance(base_revision, bool) or not isinstance(base_revision, int) or base_revision < 0:
            _error('PICK_BINDING', 'base_revision must be a nonnegative integer.')
        binding['base_revision'] = base_revision
    if base_project_sha256 is not None:
        binding['base_project_sha256'] = _nonempty_id(base_project_sha256, 'base_project_sha256')
    return binding


def _validate_binding(binding, max_triangles_per_mesh):
    if not isinstance(binding, Mapping):
        _error('PICK_BINDING', 'Each pick binding must be a mapping.')
    unknown = set(binding) - _BINDING_KEYS
    if unknown:
        _error('PICK_BINDING', 'Unknown pick binding fields: ' + ', '.join(sorted(unknown)))
    for field in ('native_node_id', 'mesh_id', 'positions', 'triangles', 'positions_space'):
        if field not in binding:
            _error('PICK_BINDING', f'Missing required pick binding field: {field}.')
    native_node_id = _nonempty_id(binding['native_node_id'], 'native_node_id')
    mesh_id = _nonempty_id(binding['mesh_id'], 'mesh_id')
    positions_space = binding['positions_space']
    if positions_space not in ('local', 'world'):
        _error('PICK_BINDING', "positions_space must be 'local' or 'world'.")
    visible = binding.get('visible', True)
    if not isinstance(visible, bool):
        _error('PICK_BINDING', 'visible must be a boolean.')
    world_matrix = binding.get('world_matrix')
    if positions_space == 'world' and world_matrix is not None:
        _error('PICK_TRANSFORM', "world_matrix is forbidden when positions_space='world'.")
    if positions_space == 'local' and world_matrix is None:
        _error('PICK_TRANSFORM', "world_matrix is required when positions_space='local'.")
    pos, tris = _geometry_arrays(binding['positions'], binding['triangles'], max_triangles_per_mesh)
    expected_digest = binding.get('geometry_sha256')
    if expected_digest is not None:
        if not isinstance(expected_digest, str) or expected_digest != _geometry_digest(pos, tris):
            _error('STALE', 'Mesh binding geometry digest does not match supplied geometry.', native_node_id)
    matrix = None if world_matrix is None else _affine_matrix(world_matrix, 'world_matrix')
    return {
        'native_node_id': native_node_id,
        'mesh_id': mesh_id,
        'positions': pos,
        'triangles': tris,
        'positions_space': positions_space,
        'world_matrix': matrix,
        'visible': visible,
    }


def _validate_camera(pixel, camera, width, height):
    if not isinstance(camera, Mapping):
        _error('PICK_CAMERA', 'Evaluated camera must be a mapping.')
    try:
        camera3d_math.validate_evaluated_matrices(camera)
        origin, direction = camera3d_math.screen_ray(
            pixel, camera['world_matrix'], camera['projection_matrix'], width, height
        )
        far_point = camera3d_math.unproject(
            pixel, 1.0, camera['world_matrix'], camera['projection_matrix'], width, height
        )
    except (KeyError, TypeError, ValueError) as exc:
        _error('PICK_CAMERA', 'Invalid evaluated camera or pixel: ' + str(exc))
    if not (0.0 <= float(pixel[0]) <= float(width) and 0.0 <= float(pixel[1]) <= float(height)):
        _error('PICK_CAMERA', 'Pixel coordinates must lie within [0, width] x [0, height].')
    t_max = float(np.linalg.norm(far_point - origin))
    if not math.isfinite(t_max) or t_max <= 0.0:
        _error('PICK_CAMERA', 'Camera clipping interval must be finite and positive.')
    has_near = 'near_clip_m' in camera and camera['near_clip_m'] is not None
    has_far = 'far_clip_m' in camera and camera['far_clip_m'] is not None
    if has_near != has_far:
        _error('PICK_CAMERA', 'Provide both near_clip_m and far_clip_m together, or omit both.')
    if has_near:
        near_clip, far_clip = camera['near_clip_m'], camera['far_clip_m']
        if (isinstance(near_clip, bool) or isinstance(far_clip, bool)
                or not isinstance(near_clip, (int, float)) or not isinstance(far_clip, (int, float))
                or not math.isfinite(near_clip) or not math.isfinite(far_clip)
                or not 0.0 < near_clip < far_clip):
            _error('PICK_CAMERA', 'Camera clipping planes must satisfy 0 < near_clip_m < far_clip_m.')
        view = np.asarray(camera['view_matrix'], dtype=float)
        near_depth = float(-(view @ np.r_[origin, 1.0])[2])
        far_depth = float(-(view @ np.r_[far_point, 1.0])[2])
        tol = max(1e-6, 1e-6 * abs(far_clip))
        if abs(near_depth - near_clip) > tol or abs(far_depth - far_clip) > tol:
            _error('STALE', 'Camera clipping planes do not match the evaluated projection matrix.')
    return origin, direction, t_max


def _world_positions(entry):
    if entry['positions_space'] == 'world':
        return entry['positions']
    matrix = entry['world_matrix']
    return (entry['positions'] @ matrix[:3, :3].T) + matrix[:3, 3]


def _ray_mesh_hits(origin, direction, t_max, world_pos, triangles):
    """Vectorized double-sided Moller-Trumbore intersection within [0, t_max]."""
    v0 = world_pos[triangles[:, 0]]
    v1 = world_pos[triangles[:, 1]]
    v2 = world_pos[triangles[:, 2]]
    edge1 = v1 - v0
    edge2 = v2 - v0
    pvec = np.cross(direction, edge2)
    det = np.einsum('ij,ij->i', edge1, pvec)
    mask = np.abs(det) > RAY_PARALLEL_EPS
    if not np.any(mask):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    indices = np.nonzero(mask)[0]
    inv_det = 1.0 / det[mask]
    tvec = origin - v0[mask]
    u = np.einsum('ij,ij->i', tvec, pvec[mask]) * inv_det
    valid_u = (u >= -BARY_EPS) & (u <= 1.0 + BARY_EPS)
    if not np.any(valid_u):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    indices = indices[valid_u]
    inv_det = inv_det[valid_u]
    tvec = tvec[valid_u]
    u = u[valid_u]
    e1 = edge1[indices]
    e2 = edge2[indices]
    qvec = np.cross(tvec, e1)
    v = (qvec @ direction) * inv_det
    valid_v = (v >= -BARY_EPS) & (u + v <= 1.0 + BARY_EPS)
    if not np.any(valid_v):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    indices = indices[valid_v]
    inv_det = inv_det[valid_v]
    e2 = e2[valid_v]
    qvec = qvec[valid_v]
    t = np.einsum('ij,ij->i', e2, qvec) * inv_det
    valid_t = np.isfinite(t) & (t >= -CLIP_EPS) & (t <= t_max + CLIP_EPS)
    if not np.any(valid_t):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    return indices[valid_t], np.clip(t[valid_t], 0.0, t_max)


def _find_nearest_hit(origin, direction, t_max, prepared, editor_node_for_native=None):
    best_t = None
    candidates = []
    for entry in prepared:
        if not entry['visible']:
            continue
        world_pos = _world_positions(entry)
        tri_indices, distances = _ray_mesh_hits(origin, direction, t_max, world_pos, entry['triangles'])
        if tri_indices.size == 0:
            continue
        local_min = float(distances.min())
        if best_t is None or local_min < best_t - TIE_TOLERANCE_M:
            best_t = local_min
            candidates = []
        if local_min <= best_t + TIE_TOLERANCE_M:
            near_mask = distances <= best_t + TIE_TOLERANCE_M
            editor_id = '' if editor_node_for_native is None else editor_node_for_native[entry['native_node_id']]['id']
            for tri_idx, dist in zip(tri_indices[near_mask].tolist(), distances[near_mask].tolist()):
                candidates.append((
                    (editor_id, entry['native_node_id'], entry['mesh_id'], int(tri_idx)),
                    dist,
                    entry['native_node_id'],
                    entry['mesh_id'],
                    int(tri_idx),
                ))
    if not candidates:
        return None
    min_dist = min(item[1] for item in candidates)
    tied = [item for item in candidates if item[1] <= min_dist + TIE_TOLERANCE_M]
    winner = min(tied, key=lambda item: item[0])
    _, dist, native_node_id, mesh_id, tri_idx = winner
    hit_point = origin + dist * direction
    return {
        'status': 'hit',
        'hit': True,
        'miss_reason': None,
        'hit_point': [float(x) for x in hit_point],
        'triangle_index': tri_idx,
        'distance_m': float(dist),
        'native_node_id': native_node_id,
        'mesh_id': mesh_id,
    }


def _miss_result(reason, *, blocked_by_node=None, operation=None, session=None):
    result = {
        'status': 'miss',
        'hit': False,
        'miss_reason': reason,
        'hit_point': None,
        'triangle_index': None,
        'distance_m': None,
        'native_node_id': None,
        'mesh_id': None,
    }
    if operation is not None:
        result['selected_node'] = None
        result['blocked_by_node'] = blocked_by_node
        result['operation'] = operation
        result['session'] = session
    return result


def pick_triangles(pixel, camera, width, height, bindings, *,
                   max_candidates=MAX_CANDIDATES,
                   max_triangles_per_mesh=MAX_TRIANGLES_PER_MESH,
                   max_total_triangles=MAX_TOTAL_TRIANGLES):
    """Raycast a pixel click against admitted triangle-mesh bindings."""
    max_cand = _positive_budget(max_candidates, MAX_CANDIDATES, 'max_candidates')
    max_tris = _positive_budget(max_triangles_per_mesh, MAX_TRIANGLES_PER_MESH, 'max_triangles_per_mesh')
    max_total = _positive_budget(max_total_triangles, MAX_TOTAL_TRIANGLES, 'max_total_triangles')
    if not isinstance(bindings, Sequence) or isinstance(bindings, (str, bytes)):
        _error('PICK_BINDING', 'bindings must be a sequence of mesh bindings.')
    if len(bindings) > max_cand:
        _error('PICK_LIMIT', f'Candidate count exceeds budget of {max_cand}.')
    origin, direction, t_max = _validate_camera(pixel, camera, width, height)

    prepared = []
    seen = set()
    total_triangles = 0
    for raw in bindings:
        entry = _validate_binding(raw, max_tris)
        key = (entry['native_node_id'], entry['mesh_id'])
        if key in seen:
            _error('DUPLICATE', 'Duplicate mesh binding for native node.', f'{key[0]}:{key[1]}')
        seen.add(key)
        total_triangles += int(entry['triangles'].shape[0])
        if total_triangles > max_total:
            _error('PICK_LIMIT', f'Total triangle count exceeds budget of {max_total}.')
        prepared.append(entry)

    hit = _find_nearest_hit(origin, direction, t_max, prepared)
    return hit if hit is not None else _miss_result('no-hit')


def pick_and_select(project, scenes, nodes, session, pixel, camera, width, height, bindings, *,
                    operation='replace',
                    max_candidates=MAX_CANDIDATES,
                    max_triangles_per_mesh=MAX_TRIANGLES_PER_MESH,
                    max_total_triangles=MAX_TOTAL_TRIANGLES):
    """Pick the nearest visible mesh triangle and apply ``editor3d_selection.select``."""
    if operation not in ('replace', 'add', 'toggle'):
        _error('SELECTION', "Pick selection operation must be 'replace', 'add', or 'toggle'.")
    validate_runtime_state(session, project, scenes, nodes)
    active_scene = session['active_scene']
    if active_scene is None:
        _error('SELECTION', 'Picking requires an active scene.')

    max_cand = _positive_budget(max_candidates, MAX_CANDIDATES, 'max_candidates')
    max_tris = _positive_budget(max_triangles_per_mesh, MAX_TRIANGLES_PER_MESH, 'max_triangles_per_mesh')
    max_total = _positive_budget(max_total_triangles, MAX_TOTAL_TRIANGLES, 'max_total_triangles')
    if not isinstance(bindings, Sequence) or isinstance(bindings, (str, bytes)):
        _error('PICK_BINDING', 'bindings must be a sequence of mesh bindings.')
    if len(bindings) > max_cand:
        _error('PICK_LIMIT', f'Candidate count exceeds budget of {max_cand}.')
    origin, direction, t_max = _validate_camera(pixel, camera, width, height)

    by_native = {}
    for node in nodes:
        if node['scene_id'] != active_scene:
            continue
        native_id = node['native_node_id']
        if native_id in by_native:
            _error('DUPLICATE', 'Active scene maps a native node ID more than once.', native_id)
        by_native[native_id] = node

    project_hash = contract_hash(project)
    prepared = []
    seen = set()
    total_triangles = 0
    for raw in bindings:
        entry = _validate_binding(raw, max_tris)
        if 'project_id' in raw and raw['project_id'] != project['id']:
            _error('STALE', 'Mesh binding belongs to a different project.', entry['native_node_id'])
        if 'scene_id' in raw and raw['scene_id'] != active_scene:
            _error('STALE', 'Mesh binding belongs to a different scene.', entry['native_node_id'])
        if 'base_revision' in raw and raw['base_revision'] != project['revision']:
            _error('STALE', 'Mesh binding revision is stale.', entry['native_node_id'])
        if 'base_project_sha256' in raw and raw['base_project_sha256'] != project_hash:
            _error('STALE', 'Mesh binding project digest is stale.', entry['native_node_id'])
        native_id = entry['native_node_id']
        node = by_native.get(native_id)
        if node is None:
            _error('REFERENCE', 'Mesh binding native node is absent from the active scene.', native_id)
        if node['node_type'] not in MESH_NODE_TYPES:
            _error('PICK_UNSUPPORTED',
                   f"Node type '{node['node_type']}' is not supported for mesh picking.",
                   node['id'])
        key = (native_id, entry['mesh_id'])
        if key in seen:
            _error('DUPLICATE', 'Duplicate mesh binding for native node.', f'{key[0]}:{key[1]}')
        seen.add(key)
        total_triangles += int(entry['triangles'].shape[0])
        if total_triangles > max_total:
            _error('PICK_LIMIT', f'Total triangle count exceeds budget of {max_total}.')
        prepared.append(entry)

    hit = _find_nearest_hit(origin, direction, t_max, prepared, by_native)
    if hit is None:
        updated = (editor3d_selection.select(project, scenes, nodes, session, 'clear')
                   if operation == 'replace'
                   else editor3d_selection.select(project, scenes, nodes, session, 'add', ()))
        return _miss_result('no-hit', operation=operation, session=updated)

    target = by_native[hit['native_node_id']]
    if not target['selectable']:
        updated = (editor3d_selection.select(project, scenes, nodes, session, 'clear')
                   if operation == 'replace'
                   else editor3d_selection.select(project, scenes, nodes, session, 'add', ()))
        return _miss_result('nonselectable', blocked_by_node=target['id'],
                            operation=operation, session=updated)

    updated = editor3d_selection.select(project, scenes, nodes, session, operation, [target['id']])
    hit.update({
        'selected_node': target['id'],
        'blocked_by_node': None,
        'operation': operation,
        'session': updated,
    })
    return hit
