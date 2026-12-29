"""Extract native humanoid roles from an already decoded VRM glTF document.

This stage does not load files, validate skeleton hierarchy, or publish a rig.
"""
from __future__ import annotations

from vrm_humanoid import _REQUIRED, _ROLES


# VRM 0.x numbers the thumb segments proximal/intermediate/distal, while
# VRM 1.0 calls the same segments metacarpal/proximal/distal.
_LEGACY_THUMBS = {
    side + 'Thumb' + old: side + 'Thumb' + new
    for side in ('left', 'right')
    for old, new in (('Proximal', 'Metacarpal'),
                     ('Intermediate', 'Proximal'), ('Distal', 'Distal'))
}


def extract_humanoid(gltf):
    """Return (role-to-node mapping, sorted unsupported names); do not mutate input.

    Node indices refer to the supplied glTF nodes array. Unsupported names are
    reported, not mapped. Malformed or ambiguous assignments raise ValueError.
    """
    if not isinstance(gltf, dict) or not isinstance(gltf.get('nodes'), list):
        raise ValueError('glTF must contain a nodes array')
    nodes = gltf['nodes']
    extensions = gltf.get('extensions')
    if not isinstance(extensions, dict):
        raise ValueError('glTF must contain VRM extensions')
    present = [name for name in ('VRM', 'VRMC_vrm') if name in extensions]
    if len(present) != 1:
        raise ValueError('expected exactly one VRM extension')
    legacy = present[0] == 'VRM'
    extension = extensions[present[0]]
    humanoid = extension.get('humanoid') if isinstance(extension, dict) else None
    bones = humanoid.get('humanBones') if isinstance(humanoid, dict) else None
    if legacy:
        if not isinstance(bones, list):
            raise ValueError('legacy humanBones must be an array')
        entries = []
        for bone in bones:
            if not isinstance(bone, dict):
                raise ValueError('invalid human bone assignment')
            entries.append((bone.get('bone'), bone))
    else:
        if not isinstance(bones, dict):
            raise ValueError('modern humanBones must be an object')
        entries = bones.items()

    roles, unsupported, names, owners, mapped = {}, [], set(), {}, set()
    for name, assignment in entries:
        if not isinstance(name, str) or not name or not isinstance(assignment, dict):
            raise ValueError('invalid human bone assignment')
        if name in names:
            raise ValueError(f'duplicate human bone {name}')
        names.add(name)
        index = assignment.get('node')
        if type(index) is not int or not 0 <= index < len(nodes):
            raise ValueError(f'invalid node index for {name}: {index!r}')
        if index in owners:
            raise ValueError(f'duplicate node {index}: {owners[index]} and {name}')
        owners[index] = name
        # Legacy ThumbMetacarpal is not a valid 0.x spelling; do not silently
        # accept a modern name with a different meaning in the legacy format.
        if legacy and name.endswith('ThumbMetacarpal'):
            canonical = None
        else:
            canonical = _LEGACY_THUMBS.get(name, name) if legacy else name
        if canonical not in _ROLES:
            unsupported.append(name)
            continue
        mapped.add(canonical)
        roles[_ROLES[canonical][0]] = index
    missing = sorted(_REQUIRED - mapped)
    if missing:
        raise ValueError('missing required human bones: ' + ', '.join(missing))
    return roles, sorted(unsupported)
