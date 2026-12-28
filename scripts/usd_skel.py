"""Convert native rig data to UsdSkel-compatible arrays, without writing a stage.

Matrices are returned as NumPy arrays using USD's row-vector convention.
Joint indices refer to the returned skeleton-wide ``joints`` order. Bind
transforms are in skeleton space; rest transforms are local to each parent.
"""
from __future__ import annotations

import re
import numpy as np

from rig_errors import require
from rig_math import transform_matrix
from rig_skeleton import evaluate_fk, hierarchy_order, validate_skeleton
from rig_skinning import validate_skin


def convert_rig(rig):
    """Return joints, rest/bind matrices and four-wide per-mesh skin arrays.

    Joint IDs must be unambiguous USD identifier components. All existing
    inverse binds must match the native rest skeleton. Nonzero influences are
    retained in their original order, with zero padding and normalized weights.
    """
    skeleton = rig.skeleton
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
