"""Evaluate Animation3D IK constraint records on a native rig pose."""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from animation3d_contracts import validate_contract
from rig_animation import blend_poses
from rig_errors import require
from rig_ik import solve_ik
from rig_skeleton import evaluate_fk


def _fail(condition, code, message):
    require(condition, code, message, stage='animation3d')


def _endpoint(rig, pose, bone):
    return evaluate_fk(rig.skeleton, pose)[bone][:3, 3].copy()


def _target_position(rig, pose, record):
    _fail(not ('target_position' in record and 'target' in record),
          'ANIMATION_IK_TARGET', 'IK must use either target_position or target, not both.')
    if 'target_position' in record:
        # The contract's vec3 is an explicit native world-space position.
        return np.asarray(record['target_position'], dtype=float)
    target = record.get('target')
    _fail(isinstance(target, dict), 'ANIMATION_IK_TARGET',
          'IK needs target_position or a registered bone target.')
    _fail(target.get('kind') == 'bone' and target.get('property') == 'translation',
          'ANIMATION_IK_SPACE', 'Only bone translation targets have a supported IK mapping.')
    _fail(target.get('actor_id') == record['source'].get('actor_id'),
          'ANIMATION_IK_SPACE', 'Cross-actor IK targets need an explicit scene transform.')
    bone = target.get('bone_id')
    _fail(bone in {item['id'] for item in rig.skeleton['bones']},
          'ANIMATION_IK_TARGET', 'IK target bone is absent from the rig.')
    return _endpoint(rig, pose, bone)


def evaluate_ik_constraint(rig, pose: dict, constraint: dict, frame: int) -> dict:
    """Return a detached pose and diagnostics after one IK record.

    ``frame`` is an integer Animation3D frame. Bone targets and poles are
    evaluated in native rig world space; unsupported object/scene spaces fail
    closed. Only the rig solver's supported whole-pose blend is admitted.
    """
    validate_contract(dict(schema_version=1, kind='animation_constraint_3d', value=constraint))
    _fail(not any(field in constraint for field in
                  ('target_object_id', 'position_limits', 'rotation_limits')),
          'ANIMATION_IK_SPACE',
          'Object targets and record-level position or rotation limits are unsupported by this evaluator.')
    _fail(constraint['type'] in ('two_bone_ik', 'multi_bone_ik'),
          'ANIMATION_IK_TYPE', 'This evaluator accepts only two_bone_ik and multi_bone_ik records.')
    _fail(type(frame) is int, 'ANIMATION_IK_FRAME', 'IK frame must be an integer.')
    chain_bones = constraint.get('chain_bones', [])
    _fail(len(chain_bones) >= 3 and (constraint['type'] != 'two_bone_ik' or len(chain_bones) == 3),
          'ANIMATION_IK_CHAIN', 'IK chain length does not match the constraint type.')
    chains = rig.manifest.get('controllers', {}).get('ik', [])
    chain = next((item for item in chains if item.get('bones') == chain_bones), None)
    _fail(chain is not None, 'ANIMATION_IK_CHAIN', 'Ordered IK bones must match a rig controller chain.')
    _fail(constraint['source'].get('kind') == 'bone' and
          constraint['source'].get('bone_id') == chain_bones[-1],
          'ANIMATION_IK_CHAIN', 'The source bone must be the chain endpoint.')
    _fail('coordinate_space' not in constraint or constraint['coordinate_space'] == 'world',
          'ANIMATION_IK_SPACE', 'Only explicit world-space IK is supported.')

    start = constraint.get('start_frame')
    end = constraint.get('end_frame')
    active = constraint.get('enabled', False) and (start is None or frame >= start) and (end is None or frame < end)
    before = deepcopy(pose)
    original_tip = _endpoint(rig, before, chain_bones[-1])
    target = _target_position(rig, before, constraint)
    if not active:
        return dict(pose=before, applied=False, residual_m=float(np.linalg.norm(original_tip - target)),
                    reachable=False, converged=True, iterations=0, constraints_applied=[])

    pole = constraint.get('pole_target')
    controller_constraints = rig.manifest.get('controllers', {}).get('constraints', [])
    result = solve_ik(rig.skeleton, before, chain, target, pole=pole,
                      constraints=controller_constraints)
    weight = float(constraint.get('weight', 1.))
    _fail(math.isfinite(weight) and 0 <= weight <= 1, 'ANIMATION_IK_WEIGHT',
          'IK blend weight must be within [0,1].')
    solved = result.pose if weight == 1 else blend_poses(rig, before, result.pose, weight)
    actual_tip = _endpoint(rig, solved, chain_bones[-1])
    residual = float(np.linalg.norm(actual_tip - target))
    # A weighted pose may intentionally retain residual even when the full solve converged.
    converged = bool(result.converged and residual <= max(1e-6, result.residual_m + 1e-6))
    return dict(pose=deepcopy(solved), applied=True, residual_m=residual,
                reachable=bool(result.reachable), converged=converged,
                iterations=int(result.iterations),
                constraints_applied=deepcopy(result.constraints_applied))
