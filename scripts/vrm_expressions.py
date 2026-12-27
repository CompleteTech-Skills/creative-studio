"""Convert authored facial controls into a VRM 1.0 expressions fragment.

The caller supplies the exported glTF dictionary and a mapping from each rig
mesh ID to its glTF mesh index. Mesh extras.targetNames identify morph indices;
every mapped mesh must have exactly one owning glTF node. This function neither
modifies glTF nor validates the complete document or creates missing geometry.
"""
from __future__ import annotations

import math

_PRESETS = frozenset(('happy', 'angry', 'sad', 'relaxed', 'surprised', 'aa',
                      'ih', 'ou', 'ee', 'oh', 'blink', 'blinkLeft',
                      'blinkRight', 'lookUp', 'lookDown', 'lookLeft',
                      'lookRight', 'neutral'))
_ALIASES = {'smile': 'happy', 'sadness': 'sad', 'anger': 'angry',
            'surprise': 'surprised', 'wink-left': 'blinkLeft',
            'wink-right': 'blinkRight', 'viseme-aa': 'aa', 'viseme-ih': 'ih',
            'viseme-ou': 'ou', 'viseme-E': 'ee', 'E': 'ee',
            'viseme-oh': 'oh'}
_OPTIONS = ('isBinary', 'overrideBlink', 'overrideLookAt', 'overrideMouth')


def export_expressions(controls: dict, gltf: dict, mesh_indices: dict) -> dict:
    """Return ``{'preset': ..., 'custom': ...}`` or raise ValueError.

    Unqualified names bind every mapped mesh that has that name, like
    apply_expressions; ``mesh-id::name`` limits the match to one rig mesh.
    Explicit VRM options may appear directly on each control. Bone controls
    cannot be represented by morph binds and are rejected, even when mixed.
    """
    if not isinstance(controls, dict) or not isinstance(gltf, dict) or not isinstance(mesh_indices, dict):
        raise ValueError('Controls, glTF and mesh mapping must be dictionaries')
    meshes, nodes = gltf.get('meshes', []), gltf.get('nodes', [])
    if not isinstance(meshes, list) or not isinstance(nodes, list):
        raise ValueError('glTF meshes and nodes must be arrays')
    if len(set(mesh_indices.values())) != len(mesh_indices):
        raise ValueError('Rig mesh IDs must map to distinct glTF meshes')
    inventory = {}
    for mesh_id, index in mesh_indices.items():
        if not isinstance(mesh_id, str) or not mesh_id or type(index) is not int or not 0 <= index < len(meshes):
            raise ValueError('Invalid rig mesh mapping')
        mesh = meshes[index]
        if not isinstance(mesh, dict):
            raise ValueError('Invalid glTF mesh')
        owners = [i for i, node in enumerate(nodes) if isinstance(node, dict) and type(node.get('mesh')) is int and node['mesh'] == index]
        if len(owners) != 1:
            raise ValueError(f'Mesh {mesh_id!r} must have exactly one owning node')
        extras = mesh.get('extras', {})
        names = extras.get('targetNames', []) if isinstance(extras, dict) else []
        if not isinstance(names, list) or any(not isinstance(n, str) or not n for n in names):
            raise ValueError(f'Invalid target names on {mesh_id!r}')
        inventory[mesh_id] = (mesh, owners[0], names)

    result = {'preset': {}, 'custom': {}}
    for name, control in controls.items():
        if not isinstance(name, str) or not name or not isinstance(control, dict):
            raise ValueError('Invalid expression control')
        if control.get('bones'):
            raise ValueError(f'Expression {name!r} has unsupported bone controls')
        morphs = control.get('morphs', {})
        if not isinstance(morphs, dict):
            raise ValueError(f'Invalid morphs for {name!r}')
        translated = _ALIASES.get(name, name)
        group = 'preset' if translated in _PRESETS else 'custom'
        if translated in result[group]:
            raise ValueError(f'Multiple controls map to {translated!r}')
        expression = {}
        for option in _OPTIONS:
            if option in control:
                value = control[option]
                if (option == 'isBinary' and type(value) is not bool or
                    option != 'isBinary' and value not in ('none', 'block', 'blend')):
                    raise ValueError(f'Invalid {option} for {name!r}')
                expression[option] = value
        binds, used = [], set()
        for target, weight in morphs.items():
            if not isinstance(target, str) or not target:
                raise ValueError('Invalid morph name')
            if type(weight) not in (int, float) or not math.isfinite(weight):
                raise ValueError(f'Invalid morph weight for {target!r}')
            qualifier, morph = target.split('::', 1) if '::' in target else (None, target)
            matches = [(mesh_id, data) for mesh_id, data in inventory.items()
                       if (qualifier is None or qualifier == mesh_id) and morph in data[2]]
            if not matches:
                raise ValueError(f'Missing morph target {target!r}')
            for mesh_id, (mesh, node, names) in matches:
                if names.count(morph) != 1:
                    raise ValueError(f'Ambiguous morph target {target!r} on {mesh_id!r}')
                index = names.index(morph)
                primitives = mesh.get('primitives')
                if not isinstance(primitives, list) or not primitives or any(
                    not isinstance(p, dict) or not isinstance(p.get('targets'), list)
                    or index >= len(p['targets']) or not isinstance(p['targets'][index], dict)
                    for p in primitives
                ):
                    raise ValueError(f'Morph target {target!r} missing on a primitive of {mesh_id!r}')
                if (node, index) in used:
                    raise ValueError(f'Duplicate morph binding for {target!r}')
                used.add((node, index))
                binds.append({'node': node, 'index': index, 'weight': max(0., min(1., weight))})
        if binds:
            expression['morphTargetBinds'] = binds
        result[group][translated] = expression
    return result
