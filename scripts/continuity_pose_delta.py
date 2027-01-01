"""Measure evaluated skeletal pose changes across a continuity cut."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from rig_errors import decode_json, require, safe_path
from rig_math import decompose, quaternion
from rig_contracts import validate_contract
from rig_models import load_rig
from rig_skeleton import evaluate_fk


MAX_CORRESPONDENCE = 4096
MAX_POSE_BYTES = 8 * 1024 * 1024


def _pose(state: dict, root: Path) -> dict:
    require(isinstance(state, dict) and isinstance(state.get('pose'), dict),
            'CONTINUITY_POSE_REFERENCE', 'Animation state needs a native pose reference.')
    require(isinstance(state.get('query'), dict), 'CONTINUITY_STATE', 'Animation state needs a query boundary.')
    ref = state['pose']
    require(set(ref) == {'id', 'version', 'path', 'sha256', 'kind'}
            and isinstance(ref['sha256'], str) and len(ref['sha256']) == 64,
            'CONTINUITY_POSE_REFERENCE', 'Pose reference is malformed.')
    path = safe_path(root, ref['path'], exists=True)
    require(path.is_file() and path.stat().st_size <= MAX_POSE_BYTES,
            'CONTINUITY_POSE_REFERENCE', 'Pose reference is not a bounded regular file.')
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == ref['sha256'],
            'CONTINUITY_POSE_STALE', 'Referenced pose bytes changed; measurement is stale.')
    pose = validate_contract(decode_json(data), 'Pose')
    require(pose.get('id') == ref['id'], 'CONTINUITY_POSE_REFERENCE', 'Pose identity differs from its reference.')
    return pose


def _local_transforms(skeleton: dict, pose: dict) -> tuple[dict, dict]:
    world = evaluate_fk(skeleton, pose)
    by_id = {bone['id']: bone for bone in skeleton['bones']}
    local = {}
    for name, matrix in world.items():
        parent = by_id[name]['parent']
        local[name] = matrix if parent is None else np.linalg.inv(world[parent]) @ matrix
    return world, local


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    qa, qb = decompose(a)['rotation'], decompose(b)['rotation']
    dot = min(1.0, abs(float(np.dot(quaternion(qa), quaternion(qb)))))
    return 2.0 * math.acos(dot)


def compare_pose_delta(outgoing_state: dict, incoming_state: dict,
                       outgoing_rig_root: str | Path, incoming_rig_root: str | Path,
                       correspondence) -> dict:
    """Compare referenced evaluated poses using an explicit bone-ID correspondence.

    Positions are measured in each rig's root-relative coordinates, so a change
    in the continuity state's world root placement does not create a pose delta.
    """
    require(isinstance(correspondence, (list, tuple)) and len(correspondence) <= MAX_CORRESPONDENCE,
            'CONTINUITY_JOINT_LIMIT', 'Bone correspondence exceeds the joint bound or has an invalid shape.')
    require(all(isinstance(name, str) and name for name in correspondence)
            and len(set(correspondence)) == len(correspondence),
            'CONTINUITY_CORRESPONDENCE', 'Bone correspondence must contain unique bone IDs.')
    outgoing_rig = load_rig(outgoing_rig_root)
    incoming_rig = load_rig(incoming_rig_root)
    require(outgoing_state.get('query', {}).get('boundary') == 'terminal'
            and incoming_state.get('query', {}).get('boundary') in ('after', 'before'),
            'CONTINUITY_STATE_BOUNDARY', 'Cut comparison requires outgoing terminal and incoming boundary state.')
    out_skeleton, in_skeleton = outgoing_rig.skeleton, incoming_rig.skeleton
    out_ids = {bone['id'] for bone in out_skeleton['bones']}
    in_ids = {bone['id'] for bone in in_skeleton['bones']}
    # A version or hierarchy mismatch means mapped local coordinates do not
    # describe the same rig. Never publish partial numbers as a measurement.
    out_parents = {bone['id']: bone['parent'] for bone in out_skeleton['bones']}
    in_parents = {bone['id']: bone['parent'] for bone in in_skeleton['bones']}
    common = [name for name in correspondence if name in out_ids and name in in_ids]
    compatible = (out_skeleton['version'] == in_skeleton['version']
                  and all(out_parents[name] == in_parents[name] for name in common))
    if not compatible:
        return dict(compatible=False, status='incompatible', incomplete_correspondence=False,
                    missing_bones=0, missing_bone_ids=[], worst_joint=None, joints=[])
    out_pose = _pose(outgoing_state, Path(outgoing_rig_root))
    in_pose = _pose(incoming_state, Path(incoming_rig_root))
    require(out_pose.get('rig_version') == out_skeleton['version']
            and in_pose.get('rig_version') == in_skeleton['version'],
            'CONTINUITY_POSE_STALE', 'Pose targets a different rig version.')
    supplied = set(correspondence)
    missing = sorted((out_ids | in_ids) - supplied) + [
        name for name in correspondence if name not in out_ids or name not in in_ids
    ]
    out_world, out_local = _local_transforms(out_skeleton, out_pose)
    in_world, in_local = _local_transforms(in_skeleton, in_pose)
    out_root = out_world[out_skeleton['root']]
    in_root = in_world[in_skeleton['root']]
    out_root_inverse, in_root_inverse = np.linalg.inv(out_root), np.linalg.inv(in_root)
    joints = []
    for name in correspondence:
        if name in missing:
            continue
        # Parent-relative orientation and root-relative position are separate
        # measurements by design.
        angle = _angle(out_local[name], in_local[name])
        out_position = (out_root_inverse @ out_world[name])[:3, 3]
        in_position = (in_root_inverse @ in_world[name])[:3, 3]
        position = float(np.linalg.norm(out_position - in_position))
        joints.append(dict(bone=name, angle_rad=angle, position_m=position))
    worst = max(joints, key=lambda row: (row['angle_rad'], row['position_m'])) if joints else None
    return dict(compatible=True, status='measured', incomplete_correspondence=bool(missing),
                missing_bones=len(missing), missing_bone_ids=missing, worst_joint=worst, joints=joints)
