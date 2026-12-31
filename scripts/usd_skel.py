"""Convert native rig data to UsdSkel-compatible arrays, without writing a stage.

Matrices are returned as NumPy arrays using USD's row-vector convention.
Joint indices refer to the returned skeleton-wide ``joints`` order. Bind
transforms are in skeleton space; rest transforms are local to each parent.
"""
from __future__ import annotations

import re
import numpy as np

from rig_errors import require
from rig_math import decompose, transform_matrix
from rig_animation import evaluate_animation, validate_animation
from rig_skeleton import evaluate_fk, hierarchy_order, validate_skeleton
from rig_skinning import validate_skin


def convert_rig(rig):
    """Return joints, rest/bind matrices and four-wide per-mesh skin arrays.

    Joint IDs must be unambiguous USD identifier components. All existing
    inverse binds must match the native rest skeleton. Nonzero influences are
    retained in their original order, with zero padding and normalized weights.
    """
    skeleton = rig.skeleton
    order, bones, paths = _joint_paths(skeleton)
    world = evaluate_fk(skeleton)
    rest = np.array([transform_matrix(bones[name]['rest']).T for name in order])
    bind = np.array([world[name].T for name in order])
    meshes = rig.geometry.by_id()
    require(len(meshes) == len(rig.geometry.meshes) and set(rig.weights) == set(meshes),
            'RIG_MISSING_SKIN', 'Every mesh must have one unambiguous skin binding.')
    lookup = {name: i for i, name in enumerate(order)}
    skins = {}
    for mesh_id, skin in rig.weights.items():
        require(skin.mesh == mesh_id, 'RIG_SKIN_MESH', 'Skin mesh ID must match its binding.')
        require(skin.weights.ndim == 2 and np.all(np.count_nonzero(skin.weights > 0, axis=1) <= 4),
                'RIG_USD_INFLUENCES', 'UsdSkel conversion supports at most four active influences per vertex.')
        validate_skin(skin, meshes[mesh_id], skeleton, limits={'influences': 8})
        palette = np.array([lookup[name] for name in skin.joints], dtype=np.int32)
        indices = np.zeros((len(skin.weights), 4), dtype=np.int32)
        weights = np.zeros((len(skin.weights), 4), dtype=np.float64)
        for row in range(len(weights)):
            active = np.flatnonzero(skin.weights[row] > 0)
            indices[row, :len(active)] = palette[skin.indices[row, active]]
            weights[row, :len(active)] = skin.weights[row, active] / skin.weights[row, active].sum()
        skins[mesh_id] = dict(joint_indices=indices, joint_weights=weights)
    return dict(joints=[paths[name] for name in order], rest_transforms=rest,
                bind_transforms=bind, skins=skins)


def _joint_paths(skeleton):
    """Return the one canonical UsdSkel hierarchy order and token paths."""
    bones = {bone['id']: bone for bone in skeleton['bones']}
    order = hierarchy_order(skeleton)
    require(all(isinstance(name, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name)
                for name in order), 'RIG_USD_JOINT_PATH',
            'Joint IDs must be unambiguous USD identifier components.')
    validate_skeleton(skeleton)
    paths = {}
    for name in order:
        parent = bones[name]['parent']
        paths[name] = paths[parent] + '/' + name if parent is not None else name
    require(len(set(paths.values())) == len(order), 'RIG_USD_JOINT_PATH', 'Joint paths must be unique.')
    return order, bones, paths


def convert_clip(rig, clip, time_codes, *, time_codes_per_second=24, max_samples=1_000_000):
    """Sample a native clip into local UsdSkel animation arrays.

    ``time_codes`` are stage time codes; clip evaluator inputs and returned
    ``times_seconds`` are seconds. Authored channel keys and the clip's end
    boundary are always included. ``max_samples`` bounds samples * joints
    before allocating the three output arrays.
    """
    validate_animation(rig, clip)
    require(np.isfinite(time_codes_per_second) and time_codes_per_second > 0,
            'RIG_USD_TIME_CODES', 'Time codes per second must be positive and finite.')
    require(isinstance(max_samples, int) and not isinstance(max_samples, bool) and max_samples > 0,
            'RIG_USD_SAMPLE_BUDGET', 'Sample budget must be a positive integer.')
    requested = np.asarray(time_codes, dtype=np.float64)
    require(requested.ndim == 1 and np.isfinite(requested).all() and np.all(requested >= 0),
            'RIG_USD_TIME_CODES', 'Requested time codes must be a finite nonnegative sequence.')
    # Convert each authored second to a time code, retaining fractional codes.
    seconds = set((requested / float(time_codes_per_second)).tolist())
    seconds.add(float(clip['duration']))
    seconds.update(float(t) for track in clip['tracks'] if track['path'] != 'weights'
                   for t in track['times'])
    order, bones, paths = _joint_paths(rig.skeleton)
    joints = [paths[name] for name in order]
    ordered_seconds_list = sorted(seconds)
    require(len(ordered_seconds_list) * len(joints) <= max_samples,
            'RIG_USD_SAMPLE_BUDGET', 'Clip sample and joint product exceeds the conversion budget.')
    ordered_seconds = np.asarray(ordered_seconds_list, dtype=np.float64)

    local_rest = {name: decompose(transform_matrix(bones[name]['rest'])) for name in bones}
    translations = np.empty((len(ordered_seconds), len(joints), 3), dtype=np.float64)
    rotations = np.empty((len(ordered_seconds), len(joints), 4), dtype=np.float64)
    scales = np.empty((len(ordered_seconds), len(joints), 3), dtype=np.float64)
    for sample_index, second in enumerate(ordered_seconds):
        pose = evaluate_animation(rig, clip, float(second))['pose']['bones']
        for joint_index, path in enumerate(joints):
            name = path.rsplit('/', 1)[-1]
            value = local_rest[name].copy()
            value.update(pose.get(name, {}))
            translations[sample_index, joint_index] = value['translation']
            # Native rig quaternions are XYZW; UsdSkel's scalar-first order is WXYZ.
            rotations[sample_index, joint_index] = np.asarray(value['rotation'])[[3, 0, 1, 2]]
            scales[sample_index, joint_index] = value['scale']
    losses = []
    if clip['contacts']:
        losses.append('contacts are sampled as poses; contact targets and editing semantics are not preserved')
    if rig.manifest.get('controllers', {}).get('constraints'):
        losses.append('constraints are sampled as poses; constraint editing semantics are not preserved')
    if any(track['interpolation'] != 'LINEAR' for track in clip['tracks'] if track['path'] != 'weights'):
        losses.append('STEP or CUBICSPLINE interpolation is sampled and cannot retain its source interpolation semantics')
    return dict(time_codes=ordered_seconds * float(time_codes_per_second),
                times_seconds=ordered_seconds, joints=joints,
                translations=translations, rotations=rotations, scales=scales,
                losses=losses)
