"""Resolve immutable Camera3D targets against one supplied evaluated scene frame.

Matrices are canonical Y-up world transforms, column-vector convention. Bone
matrices supplied by a rig evaluator must declare their source basis; they are
converted explicitly before use. This module does not evaluate scenes or rigs.
"""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np

import camera3d_contracts
import camera3d_math
from rig_errors import RigError


def _matrix(value, name):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f'camera3d {name} must be a finite 4x4 matrix')
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9):
        raise ValueError(f'camera3d {name} must be affine')
    if abs(float(np.linalg.det(matrix[:3, :3]))) < 1e-12:
        raise ValueError(f'camera3d {name} must be invertible')
    return matrix


def _point(matrix, offset):
    vector = np.asarray(offset, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError('camera3d target offset must be a finite 3-vector')
    return (matrix @ np.append(vector, 1.0))[:3]


def resolve_target(target, scene_frame, *, evaluated_rig=None):
    """Return the target world point from a validated target and evaluated frame.

    ``scene_frame`` contains ``scene_pin``, ``nodes`` (node ID to a mapping
    with ``world_matrix``), and optional ``attachments`` (socket ID to owner
    and world matrix). ``evaluated_rig`` maps owner IDs to ``{'basis':
    'canonical'|'blender',
    'bones': {bone_id: world_matrix}}``. A caller must re-supply the frame and
    poses on every evaluation; this function keeps no evaluation cache.
    """
    camera3d_contracts.validate(target, 'target')
    if not isinstance(scene_frame, Mapping):
        raise ValueError('camera3d target resolution needs an evaluated scene frame')
    if target['scene'] != scene_frame.get('scene_pin'):
        raise ValueError('camera3d target scene pin does not match supplied scene')
    nodes = scene_frame.get('nodes')
    if not isinstance(nodes, Mapping) or target['node'] not in nodes or not isinstance(nodes[target['node']], Mapping):
        raise ValueError('camera3d target node is absent from evaluated scene frame')
    node_world = _matrix(nodes[target['node']]['world_matrix'], 'node world matrix')
    space = target['space']
    attachment = target['attachment']
    if space == 'world':
        base = np.eye(4)
    elif space == 'node':
        base = node_world
    elif space == 'socket':
        sockets = scene_frame.get('attachments', {})
        if not isinstance(sockets, Mapping):
            raise ValueError('camera3d evaluated sockets must be a mapping')
        key = attachment
        if key not in sockets:
            raise ValueError('camera3d target socket is absent from evaluated frame')
        socket = sockets[key]
        if (not isinstance(socket, Mapping) or not isinstance(socket.get('owner'), str)
                or socket['owner'] not in nodes or 'world_matrix' not in socket):
            raise ValueError('camera3d target socket needs an evaluated transform and actual scene owner')
        base = _matrix(socket['world_matrix'], 'socket world matrix')
    else:
        if not isinstance(evaluated_rig, Mapping) or target['node'] not in evaluated_rig:
            raise ValueError('camera3d target bone pose is unavailable')
        pose = evaluated_rig[target['node']]
        if not isinstance(pose, Mapping) or pose.get('basis') not in ('canonical', 'blender'):
            raise ValueError('camera3d bone pose needs an explicit canonical or blender basis')
        bones = pose.get('bones')
        bone_id = attachment
        if not isinstance(bones, Mapping) or bone_id not in bones:
            raise ValueError('camera3d target bone is absent from evaluated pose')
        base = _matrix(bones[bone_id], 'evaluated bone world matrix')
        if pose['basis'] == 'blender':
            # Bone matrices may include evaluated affine scale/shear. Convert
            # the declared basis by conjugation without imposing camera rigidity.
            import rig_math
            basis = rig_math.BLENDER_FROM_CANONICAL
            base = basis.T @ base @ basis
    return _point(base, target['offset_m'])


def aim(position, target_point, up=(0, 1, 0)):
    """Return ``(rotation, status)``; parallel up uses deterministic +X up.

    Coincident points return ``(None, 'coincident')`` because no direction can
    be inferred. For a vertical aim with parallel requested up, +X is selected
    as the fallback up axis, preserving a deterministic roll.
    """
    position = np.asarray(position, dtype=np.float64)
    target_point = np.asarray(target_point, dtype=np.float64)
    if position.shape != (3,) or target_point.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(target_point).all():
        raise ValueError('camera3d aim points must be finite 3-vectors')
    if np.linalg.norm(target_point - position) < 1e-12:
        return None, 'coincident'
    try:
        return camera3d_math.look_at(position, target_point, up), 'ok'
    except RigError as exc:
        if exc.report.get('code') != 'RIG_DIRECTION':
            raise
        requested_up = np.asarray(up, dtype=np.float64)
        if requested_up.shape != (3,) or not np.isfinite(requested_up).all():
            raise
        fallback = (1, 0, 0) if abs(float(requested_up[1])) >= abs(float(requested_up[0])) and abs(float(requested_up[1])) >= abs(float(requested_up[2])) else (0, 1, 0)
        return camera3d_math.look_at(position, target_point, fallback), 'fallback-up-x' if fallback[0] else 'fallback-up-y'
