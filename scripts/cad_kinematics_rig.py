"""Compile explicitly mapped CAD revolute joints into native hinge constraints.

The mapping is a bijection from assembly link IDs to skeleton bone IDs. CAD
origins and axes are in the mapped parent bone's rest frame, in meters. This
compiler requires rigid, unscaled rest frames and does not infer a mapping.
"""
import numpy as np

from cad_kinematics_contracts import validate_contract
from rig_constraints import constraint_order
from rig_errors import require
from rig_math import transform_matrix
from rig_skeleton import validate_skeleton


def compile_revolute_constraints(assembly: dict, skeleton: dict, link_to_bone: dict) -> list[dict]:
    """Validate matching trees and return ordered, native motion constraints.

    Pivot matching uses an absolute tolerance of one micrometer. The native
    hinges lock local translation and scale to rest as well as limiting rotation;
    the root scale is locked while its translation and rotation remain free.
    Authoring angles are passed unchanged to the native constraint validator.
    """
    validate_contract(assembly, 'cad-assembly')
    validate_skeleton(skeleton)
    links = {link['id'] for link in assembly['links']}
    bones = {bone['id']: bone for bone in skeleton['bones']}
    require(isinstance(link_to_bone, dict) and set(link_to_bone) == links
            and all(isinstance(value, str) for value in link_to_bone.values())
            and len(set(link_to_bone.values())) == len(links)
            and set(link_to_bone.values()) == set(bones),
            'RIG_CAD_MAPPING', 'Link-to-bone assignments must be a complete bijection.')
    require(not assembly['couplers'], 'RIG_CAD_COUPLER', 'Couplers are not supported by this compiler.')
    for bone in bones.values():
        require(np.allclose(bone['rest']['scale'], [1, 1, 1], rtol=0, atol=1e-9),
                'RIG_CAD_SCALE', 'CAD rest frames must have unit scale.', asset=bone['id'])
    children = {joint['child'] for joint in assembly['joints']}
    root = next(iter(links - children))
    require(link_to_bone[root] == skeleton['root'], 'RIG_CAD_HIERARCHY', 'Assembly and skeleton roots must match.')
    used_ids = {joint['id'] for joint in assembly['joints']}
    root_id = 'cad-root-scale'
    suffix = 1
    while root_id in used_ids:
        root_id = f'cad-root-scale-{suffix}'
        suffix += 1
    constraints = [dict(schema_version=1, id=root_id, bone=skeleton['root'], type='scale')]
    for joint in assembly['joints']:
        require(joint['type'] == 'revolute', 'RIG_CAD_JOINT', 'Only revolute joints are supported.', asset=joint['id'])
        bone = bones[link_to_bone[joint['child']]]
        require(bone['parent'] == link_to_bone[joint['parent']], 'RIG_CAD_HIERARCHY',
                'Assembly and skeleton parent links must match.', asset=joint['id'])
        require(np.allclose(bone['rest']['translation'], joint['origin_m'], rtol=0, atol=1e-6),
                'RIG_CAD_PIVOT', 'Joint origin must match the driven bone pivot.', asset=joint['id'])
        # Local rest rotation maps the driven bone frame into the parent frame.
        rotation = transform_matrix(bone['rest'])[:3, :3]
        axis = rotation.T @ np.asarray(joint['axis'], dtype=float)
        lower, upper = joint['limits']['angular_rad']
        constraints.append(dict(schema_version=1, id=joint['id'], bone=bone['id'], type='hinge',
                                axis=axis.tolist(), minimum=lower, maximum=upper,
                                lock_translation_scale=True))
    return constraint_order(skeleton, constraints)
