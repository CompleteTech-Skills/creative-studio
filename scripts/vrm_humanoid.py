"""Resolve rig template roles to VRM 1.0 humanBones using exported nodes.

The caller supplies a loaded template, an explicit bone-ID-to-node-index map,
 and the glTF nodes array. This checks hierarchy, not pose or VRM metadata.
"""
from __future__ import annotations


# Values are (template role, canonical VRM parent). Optional ancestors may be
# omitted where VRM permits it; the closest present ancestor is then used.
_ROLES = {
    'hips': ('pelvis', None), 'spine': ('spine', 'hips'),
    'chest': ('chest', 'spine'), 'upperChest': ('upper-chest', 'chest'),
    'neck': ('neck', 'upperChest'), 'head': ('head', 'neck'),
    'jaw': ('jaw', 'head'),
}
_NEEDS_PARENT = {'upperChest'}
for _side in ('left', 'right'):
    _prefix = _side
    for _name, _role, _parent in (
        ('Shoulder', 'clavicle', 'upperChest'),
        ('UpperArm', 'upper-arm', _prefix + 'Shoulder'),
        ('LowerArm', 'forearm', _prefix + 'UpperArm'),
        ('Hand', 'hand', _prefix + 'LowerArm'),
        ('UpperLeg', 'thigh', 'hips'), ('LowerLeg', 'shin', _prefix + 'UpperLeg'),
        ('Foot', 'foot', _prefix + 'LowerLeg'), ('Toes', 'toe', _prefix + 'Foot'),
        ('Eye', 'eye', 'head'),
    ):
        _ROLES[_prefix + _name] = (f'{_role}.{_side}', _parent)
    for _finger, _label in (('thumb', 'Thumb'), ('index', 'Index'),
                            ('middle', 'Middle'), ('ring', 'Ring'), ('pinky', 'Little')):
        _segments = ('Metacarpal', 'Proximal', 'Distal') if _finger == 'thumb' else ('Proximal', 'Intermediate', 'Distal')
        _parent = _prefix + 'Hand'
        for _number, _segment in enumerate(_segments, 1):
            _name = _prefix + _label + _segment
            _ROLES[_name] = (f'{_finger}.{_number}.{_side}', _parent)
            if _number > 1:
                _NEEDS_PARENT.add(_name)
            _parent = _name

_REQUIRED = {'hips', 'spine', 'head'} | {
    side + part for side in ('left', 'right')
    for part in ('UpperArm', 'LowerArm', 'Hand', 'UpperLeg', 'LowerLeg', 'Foot')
}


def resolve_human_bones(template, bone_nodes, nodes):
    """Return VRM humanBones; raise ValueError with names for invalid input.

    Unmapped optional roles are omitted. Hierarchy is checked against the
    exported glTF nodes, traversing any unmapped intermediate helper nodes.
    """
    by_role = {}
    ids = set()
    reverse_roles = {role: name for name, (role, _) in _ROLES.items()}
    for bone in template['bones']:
        bone_id, role = bone['id'], bone['role']
        if bone_id in ids:
            raise ValueError(f'duplicate bone ID {bone_id}')
        ids.add(bone_id)
        if role in reverse_roles:
            name = reverse_roles[role]
            if name in by_role:
                raise ValueError(f'ambiguous role {name}: {by_role[name]} and {bone_id}')
            by_role[name] = bone_id

    if not isinstance(nodes, list) or not isinstance(bone_nodes, dict):
        raise ValueError('nodes must be a list and bone_nodes must be a mapping')
    owners = {}
    for bone_id, index in bone_nodes.items():
        if bone_id not in ids:
            raise ValueError(f'unknown bone ID {bone_id}')
        if type(index) is not int or not 0 <= index < len(nodes):
            raise ValueError(f'invalid node index for {bone_id}: {index!r}')
        if index in owners:
            raise ValueError(f'ambiguous node {index}: {owners[index]} and {bone_id}')
        owners[index] = bone_id

    result = {name: {'node': bone_nodes[bone_id]} for name, bone_id in by_role.items() if bone_id in bone_nodes}
    missing = sorted(_REQUIRED - result.keys())
    if missing:
        raise ValueError('missing required human bones: ' + ', '.join(missing))

    for name in sorted(_NEEDS_PARENT & result.keys()):
        parent = _ROLES[name][1]
        if parent not in result:
            raise ValueError(f'{name} requires parent human bone {parent}')

    parents = {}
    for index, node in enumerate(nodes):
        if not isinstance(node, dict) or not isinstance(node.get('children', []), list):
            raise ValueError(f'invalid glTF node {index}')
        for child in node.get('children', []):
            if type(child) is not int or not 0 <= child < len(nodes):
                raise ValueError(f'invalid child node {child!r} of node {index}')
            if child in parents:
                raise ValueError(f'ambiguous parent for node {child}')
            parents[child] = index
    for index in range(len(nodes)):
        seen = set()
        cursor = index
        while cursor in parents:
            if cursor in seen:
                raise ValueError(f'cycle in glTF nodes at node {cursor}')
            seen.add(cursor)
            cursor = parents[cursor]

    mapped = {value['node']: name for name, value in result.items()}
    for name, value in result.items():
        expected = _ROLES[name][1]
        while expected is not None and expected not in result:
            expected = _ROLES[expected][1]
        cursor = parents.get(value['node'])
        while cursor is not None and cursor not in mapped:
            cursor = parents.get(cursor)
        actual = mapped.get(cursor)
        if actual != expected:
            raise ValueError(f'impossible parent for {name}: expected {expected}, found {actual}')
    return result
