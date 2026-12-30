"""Stateless horizon leveling for evaluated Camera3D world transforms."""
from __future__ import annotations

import math

import numpy as np

import camera3d_math
import rig_math


def evaluate_horizon(world_matrix, constraint):
    """Apply a weighted horizon constraint to one evaluated rigid camera pose.

    The input is the evaluated world transform, so callers can resolve any
    parent hierarchy before calling this function. The correction rotates
    around the optical axis and therefore leaves camera position and view
    direction unchanged. The returned residual is the remaining roll angle.
    """
    world = camera3d_math._matrix(world_matrix, rigid=True).copy()
    if not isinstance(constraint, dict) or constraint.get('type') != 'horizon':
        raise ValueError('camera3d horizon requires a horizon constraint')
    enabled = constraint.get('enabled', True)
    weight = constraint.get('weight', 1.0)
    if not isinstance(enabled, bool):
        raise ValueError('camera3d horizon enabled must be boolean')
    if (isinstance(weight, bool) or not isinstance(weight, (int, float))
            or not math.isfinite(weight) or not 0 <= weight <= 1):
        raise ValueError('camera3d horizon weight must be finite and in [0,1]')

    declared_up = rig_math.unit(constraint.get('up', (0, 1, 0)))
    rotation = world[:3, :3]
    view = -rotation[:, 2]
    camera_up = rotation[:, 1]
    current_up = camera_up - float(np.dot(camera_up, view)) * view
    target_up = declared_up - float(np.dot(declared_up, view)) * view
    current_length = float(np.linalg.norm(current_up))
    target_length = float(np.linalg.norm(target_up))
    if min(current_length, target_length) < 1e-6:
        failure = constraint.get('failure', 'reject')
        if failure == 'reject':
            raise ValueError('camera3d horizon up is parallel to the optical axis')
        if failure != 'warn':
            raise ValueError('camera3d horizon failure must be reject or warn')
        return world.copy(), {'angle_rad': None, 'reason': 'parallel_up'}

    current_up /= current_length
    target_up /= target_length
    signed_angle = math.atan2(float(np.dot(view, np.cross(current_up, target_up))),
                              float(np.clip(np.dot(current_up, target_up), -1.0, 1.0)))
    if not enabled:
        return world.copy(), {'angle_rad': abs(signed_angle), 'reason': 'disabled'}
    if weight == 0:
        return world.copy(), {'angle_rad': abs(signed_angle), 'reason': 'zero_weight'}
    remaining = signed_angle * (1.0 - float(weight))
    correction = rig_math.axis_angle(view, signed_angle * float(weight))
    corrected_rotation = rig_math.qmatrix(rig_math.qmul(correction, rig_math.matrix_quaternion(rotation)))
    result = world.copy()
    result[:3, :3] = corrected_rotation
    return result, {'angle_rad': abs(remaining), 'reason': None}
