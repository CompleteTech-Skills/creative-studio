"""Pose links: hold one saved rig pose on a Scene3D character.

A node names a rig and a ``hatch-3d-pose`` file. The link reaches each asset at
or below the node that uses exactly that rig. The rig modules own the pose
format, the joint constraints and the skeleton; this module only connects them.
"""
from __future__ import annotations

from functools import partial

from rig_errors import decode_json, require as rig_require

require = partial(rig_require, stage='scene3d')


def pose_links(nodes, documents):
    """Return the pose link of each posed asset node, by node ID.

    ``nodes`` are the nodes of one expanded scene by ID, ``documents`` the
    project documents by path. A link that reaches no asset is an error, and so
    are two links that reach the same one.
    """
    links = {identifier: node['pose_binding'] for identifier, node in nodes.items() if 'pose_binding' in node}
    found = {}
    if not links:
        return found
    for identifier, node in nodes.items():
        asset = documents.get(node['asset']['path']) if 'asset' in node else None
        if asset is None:
            continue
        cursor = identifier
        while cursor is not None:
            if cursor in links and links[cursor]['rig'] == asset['skeleton']:
                require(identifier not in found, 'SCENE3D_POSE', 'Two pose links reach the same asset.', asset=identifier)
                found[identifier] = cursor
            cursor = nodes[cursor]['parent']
    idle = sorted(set(links) - set(found.values()))
    require(not idle, 'SCENE3D_POSE', 'A pose link reaches no asset that uses its exact rig.', asset=', '.join(idle[:8]))
    return {identifier: links[target] for identifier, target in found.items()}


def pose_state(rig, link, payload):
    """Check a linked pose file against its rig and solve the joint constraints.

    Return the solved pose with its bones, sockets and morph weights, all in the
    space of the rig, and the number of entries that they hold together.
    """
    from rig_attachments import socket_world
    from rig_contracts import validate_contract
    from rig_operations import pose_operation
    from rig_skeleton import evaluate_fk
    require(rig.manifest['skeleton'] is not None, 'SCENE3D_POSE', 'A pose link needs a rig with a skeleton.')
    pose = validate_contract(decode_json(payload), 'Pose')
    require((pose['id'], pose['rig_version']) == (link['id'], link['rig_version']), 'SCENE3D_POSE',
            'The pose file holds another pose than its link names.', asset=link['file']['path'])
    pose = pose_operation(rig, {'pose': pose})
    meshes = rig.geometry.by_id()
    require(set(pose['morphs']) <= set(meshes), 'RIG_MORPH_REFERENCE', 'The pose names a missing mesh.')
    for mesh, weights in pose['morphs'].items():
        require(set(weights) <= set(meshes[mesh].morphs), 'RIG_MORPH_REFERENCE', 'The pose names a missing morph.', asset=mesh)
        require(all(-2 <= weight <= 2 for weight in weights.values()), 'RIG_MORPH_RANGE',
                'Morph weights must be within [-2, 2].', asset=mesh)
    bones = evaluate_fk(rig.skeleton, pose)
    sockets = {socket['id']: socket_world(rig, pose, socket['id']) for socket in rig.manifest['attachments']}
    morphs = {name: {morph: pose['morphs'].get(name, {}).get(morph, mesh.morph_defaults.get(morph, 0.))
                     for morph in mesh.morphs} for name, mesh in meshes.items()}
    state = dict(pose=pose, bone_matrices={bone: matrix.tolist() for bone, matrix in bones.items()},
                 socket_matrices={socket: matrix.tolist() for socket, matrix in sockets.items()}, morph_weights=morphs)
    return state, len(bones) + len(sockets) + sum(map(len, morphs.values()))
