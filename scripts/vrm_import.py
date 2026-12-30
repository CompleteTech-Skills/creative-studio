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

_LEGACY_PRESETS = {'A': 'aa', 'I': 'ih', 'U': 'ou', 'E': 'ee', 'e': 'ee', 'O': 'oh', 'Blink': 'blink', 'Blink_L': 'blinkLeft', 'Blink_R': 'blinkRight', 'LookUp': 'lookUp', 'LookDown': 'lookDown', 'LookLeft': 'lookLeft', 'LookRight': 'lookRight', 'Joy': 'happy', 'Angry': 'angry', 'Sorrow': 'sad', 'Fun': 'relaxed'}
_EXPRESSION_OPTIONS = ('isBinary', 'overrideBlink', 'overrideLookAt', 'overrideMouth')


def extract_expressions(gltf, mesh_ids):
    """Recover VRM morph controls using an explicit native-ID to glTF-mesh map.

    Returns ``(controls, losses)``. Controls use native facial-control dictionaries
    (``morphs``) and qualify names as ``mesh-id::targetName``. VRM-only options
    are recorded as losses.
    Losses are sorted stable strings. Unresolvable bindings are omitted, never
    redirected to another mesh.
    """
    import math

    if not isinstance(gltf, dict) or not isinstance(gltf.get('nodes'), list):
        raise ValueError('glTF must contain a nodes array')
    meshes, nodes = gltf.get('meshes'), gltf['nodes']
    if not isinstance(meshes, list) or not isinstance(mesh_ids, dict):
        raise ValueError('glTF meshes and native mesh mapping are required')
    if any(not isinstance(mid, str) or not mid or type(idx) is not int or not 0 <= idx < len(meshes)
           for mid, idx in mesh_ids.items()):
        raise ValueError('Invalid native mesh mapping')
    by_index = {}
    for mid, idx in mesh_ids.items():
        by_index.setdefault(idx, []).append(mid)
    losses, controls = set(), {}
    ext = gltf.get('extensions')
    if not isinstance(ext, dict):
        raise ValueError('glTF must contain VRM extensions')
    has_legacy, has_modern = 'VRM' in ext, 'VRMC_vrm' in ext
    if has_legacy == has_modern:
        raise ValueError('expected exactly one VRM extension')
    legacy = has_legacy
    vrm = ext['VRM' if legacy else 'VRMC_vrm']
    if not isinstance(vrm, dict):
        raise ValueError('invalid VRM extension')

    def add_control(name, entry, binds, legacy_bind=False):
        if not isinstance(name, str) or not name:
            losses.add('expression with invalid or missing name was skipped')
            return
        if name in controls:
            losses.add(f'duplicate expression name {name!r} was skipped')
            return
        control = {'schema_version': 1, 'morphs': {}, 'bones': {}, 'incompatible': []}
        if isinstance(entry, dict):
            for option in _EXPRESSION_OPTIONS:
                if option in entry:
                    value = entry[option]
                    valid = type(value) is bool if option == 'isBinary' else value in ('none', 'block', 'blend')
                    if valid:
                        losses.add(f'{name}: {option} behavior is unsupported and was omitted')
                    else:
                        losses.add(f'{name}: invalid {option} was ignored')
        empty_binding_list = isinstance(binds, list) and not binds
        if not isinstance(binds, list):
            losses.add(f'{name}: malformed morph binds were skipped')
            binds = []
        seen = set()
        for bind in binds:
            if not isinstance(bind, dict):
                losses.add(f'{name}: malformed morph bind was skipped')
                continue
            if legacy_bind:
                mesh_index = bind.get('mesh')
            else:
                node_index = bind.get('node')
                if type(node_index) is not int or not 0 <= node_index < len(nodes) or not isinstance(nodes[node_index], dict):
                    losses.add(f'{name}: invalid node reference was skipped')
                    continue
                mesh_index = nodes[node_index].get('mesh')
            if type(mesh_index) is not int or not 0 <= mesh_index < len(meshes):
                losses.add(f'{name}: invalid mesh reference was skipped')
                continue
            ids = by_index.get(mesh_index, [])
            if len(ids) != 1:
                losses.add(f'{name}: mesh {mesh_index} has no unique native mesh mapping')
                continue
            native_id = ids[0]
            mesh = meshes[mesh_index]
            index = bind.get('index')
            if type(index) is not int or index < 0:
                losses.add(f'{name}: invalid morph target index was skipped')
                continue
            primitives = mesh.get('primitives') if isinstance(mesh, dict) else None
            if not isinstance(primitives, list) or not primitives or any(
                not isinstance(p, dict) or not isinstance(p.get('targets'), list) or index >= len(p['targets'])
                for p in primitives
            ):
                losses.add(f'{name}: target index {index} is missing on mesh {mesh_index}')
                continue
            extras = mesh.get('extras', {}) if isinstance(mesh, dict) else {}
            target_names = extras.get('targetNames') if isinstance(extras, dict) else None
            if not isinstance(target_names, list) or index >= len(target_names) or not isinstance(target_names[index], str) or not target_names[index]:
                losses.add(f'{name}: target index {index} has no usable target name')
                continue
            target_name = target_names[index]
            if target_names.count(target_name) != 1:
                losses.add(f'{name}: target name {target_name!r} is ambiguous on mesh {mesh_index}')
                continue
            weight = bind.get('weight')
            if (type(weight) not in (int, float) or not math.isfinite(weight) or
                (legacy_bind and not 0 <= weight <= 100) or (not legacy_bind and not 0 <= weight <= 1)):
                losses.add(f'{name}: invalid weight was skipped')
                continue
            if legacy_bind:
                weight = weight / 100.0
            key = (native_id, target_name)
            if key in seen:
                losses.add(f'{name}: duplicate binding for {native_id}::{target_name} was combined')
            seen.add(key)
            qualified = native_id + '::' + target_name
            control['morphs'][qualified] = control['morphs'].get(qualified, 0.0) + weight
        control['morphs'] = {key: max(0.0, min(1.0, value)) for key, value in sorted(control['morphs'].items())}
        if control['morphs'] or empty_binding_list:
            controls[name] = control

    if legacy:
        master = vrm.get('blendShapeMaster')
        groups = master.get('blendShapeGroups') if isinstance(master, dict) else []
        if groups is not None and not isinstance(groups, list):
            raise ValueError('legacy blendShapeGroups must be an array')
        for group in groups or []:
            if not isinstance(group, dict):
                losses.add('malformed legacy expression group was skipped')
                continue
            preset = group.get('presetName')
            name = _LEGACY_PRESETS.get(preset, group.get('name'))
            if group.get('materialValues'):
                losses.add(f'{name or "legacy expression"}: material binds are unsupported')
            add_control(name, {}, group.get('binds', []), True)
    else:
        expressions = vrm.get('expressions')
        if expressions is not None and not isinstance(expressions, dict):
            raise ValueError('modern expressions must be an object')
        expressions = expressions or {}
        for category in ('preset', 'custom'):
            table = expressions.get(category, {})
            if not isinstance(table, dict):
                losses.add(f'malformed {category} expression table was skipped')
                continue
            for key, entry in table.items():
                if not isinstance(entry, dict):
                    losses.add(f'{category} expression {key!r} was skipped')
                    continue
                name = key
                if entry.get('materialColorBinds') or entry.get('textureTransformBinds'):
                    losses.add(f'{name}: material binds are unsupported')
                add_control(name, entry, entry.get('morphTargetBinds', []))
    return controls, sorted(losses)
