"""Compose already sampled sparse Animation3D bone layers."""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from rig_animation import blend_poses
from rig_errors import require
from rig_math import qinverse, qmul, quaternion


def _descendants(bone_id, children):
    result = {bone_id}
    pending = list(children.get(bone_id, ()))
    while pending:
        current = pending.pop()
        if current not in result:
            result.add(current)
            pending.extend(children.get(current, ()))
    return result


def _mask_weights(rig, mask):
    bones = {bone['id']: bone for bone in rig.skeleton['bones']}
    if mask is None:
        return {bone_id: 1. for bone_id in bones}
    require(isinstance(mask, dict), 'RIG_LAYER_MASK', 'Bone mask must be an object.')
    children = {bone_id: [] for bone_id in bones}
    for bone in bones.values():
        if bone['parent'] in children:
            children[bone['parent']].append(bone['id'])
    included = mask.get('included_bones', [])
    excluded = mask.get('excluded_bones', [])
    per_bone = mask.get('per_bone_weights', {})
    require(isinstance(included, (list, tuple)) and isinstance(excluded, (list, tuple))
            and isinstance(per_bone, dict), 'RIG_LAYER_MASK', 'Bone mask entries have invalid types.')
    named = list(included) + list(excluded) + list(per_bone)
    require(all(name in bones for name in named), 'RIG_LAYER_MASK', 'Bone mask references an unknown bone.')
    for weight in per_bone.values():
        require(isinstance(weight, (int, float)) and not isinstance(weight, bool)
                and math.isfinite(weight) and 0 <= weight <= 1,
                'RIG_BLEND_WEIGHT', 'Per-bone layer weights must be within [0,1].')
    selected = set()
    for name in included:
        selected.update(_descendants(name, children) if mask.get('include_descendants', False) else (name,))
    removed = set()
    for name in excluded:
        removed.update(_descendants(name, children))
    selected.difference_update(removed)
    result = {}
    for name in selected:
        result[name] = float(per_bone.get(name, 1.))
    return result


def _reference_relative_overlay(rig, sampled, reference):
    """Express sampled absolute channels as deltas from reference for rig blending."""
    bones = {bone['id']: bone for bone in rig.skeleton['bones']}
    output = {'bones': {}}
    require(set(sampled.get('bones', {})) <= set(bones), 'RIG_POSE_REFERENCE', 'Layer pose targets a missing bone.')
    require(set(reference.get('bones', {})) <= set(bones), 'RIG_POSE_REFERENCE', 'Reference pose targets a missing bone.')
    for bone_id, channels in sampled.get('bones', {}).items():
        rest = bones[bone_id]['rest']
        ref_channels = reference.get('bones', {}).get(bone_id, {})
        converted = {}
        for path, value in channels.items():
            require(path in ('translation', 'rotation', 'scale'), 'RIG_LAYER_MODE', 'Layer channel is unsupported.')
            ref = ref_channels.get(path, rest[path])
            if path == 'rotation':
                converted[path] = quaternion(qmul(rest[path], qmul(qinverse(ref), value))).tolist()
            elif path == 'scale':
                reference_scale = np.asarray(ref, dtype=float)
                require(np.all(np.abs(reference_scale) > 1e-12), 'RIG_LAYER_REFERENCE',
                        'Reference scale cannot be zero for additive blending.')
                converted[path] = (np.asarray(rest[path]) * np.asarray(value) / reference_scale).tolist()
            else:
                converted[path] = (np.asarray(rest[path]) + np.asarray(value) - np.asarray(ref)).tolist()
        output['bones'][bone_id] = converted
    return output


def compose_layers(rig, base_pose: dict, layers, *, effective_weights=None, reference_poses=None) -> dict:
    """Blend sampled sparse bone poses over ``base_pose`` in stable priority order.

    Effective weights, when supplied by layer ID, replace each layer's authored
    static weight. Sampling and scheduling are intentionally outside this API.
    """
    require(isinstance(base_pose, dict) and isinstance(base_pose.get('bones', {}), dict),
            'RIG_POSE_REFERENCE', 'Base pose must contain sparse bone channels.')
    layers = list(layers)
    if effective_weights is None:
        effective_weights = {}
    if reference_poses is None:
        reference_poses = {}
    require(isinstance(effective_weights, dict) and isinstance(reference_poses, dict),
            'RIG_LAYER_REFERENCE', 'Layer weights and reference poses must be mappings.')
    bones = {bone['id']: bone for bone in rig.skeleton['bones']}
    require(set(base_pose.get('bones', {})) <= set(bones), 'RIG_POSE_REFERENCE', 'Base pose targets a missing bone.')
    for values in base_pose.get('bones', {}).values():
        require(set(values) <= {'translation', 'rotation', 'scale'}, 'RIG_LAYER_MODE',
                'Base pose contains an unsupported channel.')
    for item in layers:
        require(isinstance(item, dict), 'RIG_LAYER_REFERENCE', 'Each layer must be an object.')
        sampled = item.get('pose')
        require(isinstance(sampled, dict) and isinstance(sampled.get('bones', {}), dict),
                'RIG_LAYER_REFERENCE', 'Layer must contain an already sampled sparse pose.')
        require(set(sampled.get('bones', {})) <= set(bones), 'RIG_POSE_REFERENCE', 'Layer pose targets a missing bone.')
        for values in sampled.get('bones', {}).values():
            require(set(values) <= {'translation', 'rotation', 'scale'}, 'RIG_LAYER_MODE',
                    'Layer contains an unsupported channel.')
        mode = item.get('blend_mode', 'override')
        require(mode in ('override', 'additive'), 'RIG_LAYER_MODE', 'Layer blend mode is unsupported.')
        _mask_weights(rig, item.get('bone_mask'))
        if mode == 'additive':
            reference_id = item.get('reference_pose')
            require(isinstance(reference_id, str) and reference_id in reference_poses,
                    'RIG_LAYER_REFERENCE', 'Layer reference pose could not be resolved.')
    active_solo = any(item.get('solo', False) and not item.get('muted', False) for item in layers)
    result = deepcopy(base_pose)
    # Use a stable sort: equal priorities retain caller order.
    ordered = sorted(enumerate(layers), key=lambda pair: (pair[1].get('priority', 0), pair[0]))
    for _, item in ordered:
        if item.get('muted', False) or (active_solo and not item.get('solo', False)):
            continue
        identifier = item.get('id')
        weight = effective_weights.get(identifier, item.get('weight', 1.))
        require(isinstance(weight, (int, float)) and not isinstance(weight, bool)
                and math.isfinite(weight) and 0 <= weight <= 1,
                'RIG_BLEND_WEIGHT', 'Layer effective weight must be within [0,1].')
        if weight == 0:
            continue
        sampled = item['pose']
        mode = item.get('blend_mode', 'override')
        reference = reference_poses.get(item.get('reference_pose')) if mode == 'additive' else None
        if mode == 'additive':
            overlay = _reference_relative_overlay(rig, sampled, reference)
        else:
            overlay = sampled
        mask_weights = _mask_weights(rig, item.get('bone_mask'))
        for bone_id, channels in overlay.get('bones', {}).items():
            influence = float(weight) * mask_weights.get(bone_id, 0.)
            if influence == 0:
                continue
            one_bone = {'bones': {bone_id: channels}}
            result = blend_poses(rig, result, one_bone, influence, additive=(mode == 'additive'), include_morphs=False)
    return result
