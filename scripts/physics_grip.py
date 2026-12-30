"""Bounded kinematic pickup using the rig's authored grasp and socket data."""
from __future__ import annotations

import math
import numpy as np

from rig_attachments import attach_prop, prop_world, solve_grasp, socket_world
from rig_errors import require
from rig_math import decompose, qangle, transform_matrix


def _rotation_error(left: np.ndarray, right: np.ndarray) -> float:
    """Return the shortest angular distance between two world rotations."""
    return qangle(decompose(left)['rotation'], decompose(right)['rotation'])


def _tolerance(value, label: str) -> float:
    require(not isinstance(value, (bool, np.bool_))
            and isinstance(value, (int, float, np.integer, np.floating)),
            'PHYSICS_GRIP_TOLERANCE', f'{label} tolerance must be a finite number.')
    result = float(value)
    require(math.isfinite(result) and result >= 0,
            'PHYSICS_GRIP_TOLERANCE', f'{label} tolerance must be finite and non-negative.')
    return result


def pickup_prop(rig, pose: dict, prop: dict, *, chain_id: str, socket_id: str,
                grip_id: str, expected_owner,
                position_tolerance_m: float, orientation_tolerance_rad: float) -> dict:
    """Solve and attach an unowned prop only when its named grip reaches a hand.

    The caller supplies explicit finite error bounds. Inputs are treated as
    immutable; the returned pose and prop are new values. A successful pickup
    leaves the prop's world transform continuous at the evaluated solved pose.
    """
    position_tolerance_m = _tolerance(position_tolerance_m, 'Position')
    orientation_tolerance_rad = _tolerance(orientation_tolerance_rad, 'Orientation')
    require(prop.get('owner') == expected_owner, 'RIG_PROP_OWNER',
            'Prop owner changed; an explicit handoff is required.')
    require(prop.get('owner') is None, 'PHYSICS_GRIP_HELD',
            'Prop is already held; repeated pickup is not allowed.')
    grips = prop.get('grips')
    require(isinstance(grips, dict) and grip_id in grips, 'PHYSICS_GRIP_REFERENCE',
            'Prop does not define the requested local grip.')

    initial_world = prop_world(rig, pose, prop)
    solved = solve_grasp(rig, pose, chain_id, socket_id,
                         prop['transform'], grips[grip_id])
    require(solved['converged'] and solved['reachable'], 'PHYSICS_GRIP_UNREACHABLE',
            'Hand could not converge to the requested prop grip.')
    grip_world = transform_matrix(prop['transform']) @ transform_matrix(grips[grip_id])
    hand_world = socket_world(rig, solved['pose'], socket_id)
    position_error = float(np.linalg.norm(hand_world[:3, 3] - grip_world[:3, 3]))
    rotation_error = _rotation_error(hand_world, grip_world)
    require(position_error <= position_tolerance_m, 'PHYSICS_GRIP_POSITION',
            'Solved hand is outside the position tolerance.',
            expected=position_tolerance_m, observed=position_error)
    require(rotation_error <= orientation_tolerance_rad, 'PHYSICS_GRIP_ROTATION',
            'Solved hand is outside the orientation tolerance.',
            expected=orientation_tolerance_rad, observed=rotation_error)

    held = attach_prop(rig, solved['pose'], prop, socket_id,
                       expected_owner=expected_owner, keep_world=True)
    # Guard the attachment contract against numerical drift at the evaluated pose.
    attached_world = prop_world(rig, solved['pose'], held)
    continuity_error = float(np.max(np.abs(attached_world - initial_world)))
    require(np.isfinite(continuity_error) and continuity_error <= 1e-8,
            'PHYSICS_GRIP_CONTINUITY', 'Pickup would change the prop world transform.',
            expected=1e-8, observed=continuity_error)
    return dict(pose=solved['pose'], prop=held, position_error_m=position_error,
                rotation_error_rad=rotation_error, converged=True)
