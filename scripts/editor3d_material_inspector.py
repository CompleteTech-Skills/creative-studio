"""Inspect pinned LookDev materials and create isolated validated candidates."""
from copy import deepcopy
import hashlib
import json
from editor3d_adapters import verify_native_reference
from lookdev_contracts import Registry, _references
from rig_errors import require


def _pin(reference, root, registry):
    admitted = verify_native_reference(reference, root)
    require(admitted['owner'] == 'lookdev' and reference.get('native_kind') in
            ('material3d', 'material-instance3d', 'material-variant3d'),
            'EDITOR3D_MATERIAL', 'Pin a LookDev material, instance or variant.')
    result = registry.reference(reference['id'], reference['version'])
    require(result['kind'] == reference['native_kind'] and result['path'] == reference['file']['path'] and result['sha256'] == reference['file']['sha256'], 'EDITOR3D_MATERIAL', 'Pinned bytes or kind differ from the exact registry resource.')
    return result


def inspect_material(reference, root, registry: Registry, supported_features):
    """Resolve a pin and report inherited values, slots and editable controls."""
    pinned = _pin(reference, root, registry)
    effective = registry.effective_material(pinned)
    compatibility = registry.check_material_compatibility(pinned, supported_features)
    supported = effective['graph'] is None and 'metallic-roughness' in supported_features
    slots_supported = supported and 'texture-slots' in supported_features
    source = registry.get(pinned)
    inherited = {'surface': deepcopy(effective['surface'])}
    if source['kind'] in ('material-instance3d', 'material-variant3d'):
        inherited['base_material'] = deepcopy(source['base_material'])
    return {'reference': deepcopy(pinned), 'effective': effective,
            'inherited': inherited,
            'assigned_texture_slots': deepcopy(effective['texture_slots']),
            'editable': {'roughness': supported, 'metallic': supported,
                         'base_color': supported, 'texture_slots': slots_supported},
            'compatibility': compatibility, 'graph_supported': effective['graph'] is None}


def _validate_edits(edits):
    require(isinstance(edits, dict) and bool(edits), 'EDITOR3D_EDIT', 'Provide at least one edit.')
    require(set(edits) <= {'roughness', 'metallic', 'base_color', 'texture_slots'},
            'EDITOR3D_EDIT', 'Unsupported material edit.')
    for key in ('roughness', 'metallic'):
        if key in edits:
            value = edits[key]
            require(type(value) in (int, float) and 0 <= value <= 1,
                    'EDITOR3D_VALUE', key + ' must be in [0, 1].')
    if 'base_color' in edits:
        color = edits['base_color']
        require(isinstance(color, (list, tuple)) and len(color) == 4 and
                all(type(c) in (int, float) and 0 <= c <= 1 for c in color),
                'EDITOR3D_VALUE', 'Base color must contain four values in [0, 1].')
    if 'texture_slots' in edits:
        slots = edits['texture_slots']
        require(isinstance(slots, dict) and set(slots) <= {'base_color', 'metallic', 'roughness'},
                'EDITOR3D_TEXTURE', 'Unsupported texture slot.')
        require(all(x is None or isinstance(x, dict) for x in slots.values()),
                'EDITOR3D_TEXTURE', 'Texture assignments must be references or null.')


def create_candidate(reference, root, registry: Registry, entries, payloads, edits, supported_features):
    """Return candidate resource/registry and effective before/after values."""
    _validate_edits(edits)
    info = inspect_material(reference, root, registry, supported_features)
    require(info['graph_supported'], 'EDITOR3D_GRAPH', 'Editing material graphs is unsupported.')
    effective = deepcopy(info['effective'])
    surface, slots = effective['surface'], effective['texture_slots']
    for key in ('roughness', 'metallic', 'base_color'):
        if key in edits:
            surface[key] = list(edits[key]) if key == 'base_color' else edits[key]
    require(not edits.get('texture_slots') or 'texture-slots' in supported_features,
            'EDITOR3D_CAPABILITY', 'Texture-slot edits are not supported by this capability profile.')
    for slot, ref in edits.get('texture_slots', {}).items():
        if ref is None:
            slots.pop(slot, None)
            continue
        texture = registry.get(ref)
        role = {'base_color': 'base-color', 'metallic': 'metallic', 'roughness': 'roughness'}[slot]
        require(texture['kind'] == 'texture3d' and texture['role'] == role,
                'EDITOR3D_TEXTURE_ROLE', 'Texture role conflicts with selected slot.')
        slots[slot] = {'texture': deepcopy(ref), 'texcoord': 0, 'channels': 'rgb' if slot == 'base_color' else 'r', 'scale': [1, 1, 1], 'offset': [0, 0, 0], 'rotation_radians': 0, 'strength': 1}
    base = registry.get(info['reference'])
    while base['kind'] in ('material-instance3d', 'material-variant3d'):
        base = registry.get(base['base_material'])
    candidate = deepcopy(base)
    candidate['id'] = reference['id'] + '-candidate'
    candidate['surface'], candidate['texture_slots'] = surface, slots
    candidate['variants'] = {}
    candidate.pop('graph', None)
    candidate['dependencies'] = list({json.dumps(r, sort_keys=True): r for r in
        list(_references(surface)) + list(_references(slots))}.values())
    candidate['provenance'] = deepcopy(base['provenance'])
    candidate['provenance']['origin'] = 'derived'
    candidate['provenance']['tool'] = 'editor3d-material-inspector'
    candidate['validation_status'] = 'unvalidated'
    raw = json.dumps(candidate, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    candidate_ref = {'id': candidate['id'], 'version': candidate['version'], 'kind': 'material3d',
                     'path': 'candidates/' + candidate['id'] + '.json',
                     'sha256': hashlib.sha256(raw).hexdigest()}
    next_registry = Registry(list(entries) + [(candidate_ref['path'], raw)], payloads=payloads)
    after = next_registry.effective_material(candidate_ref)
    return {'registry': next_registry, 'reference': candidate_ref, 'candidate': candidate,
            'before': deepcopy(info['effective']), 'after': after,
            'original_reference': deepcopy(info['reference'])}
