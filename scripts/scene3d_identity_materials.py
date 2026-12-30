"""Check evaluated Scene3D material pins against character identity targets."""
from __future__ import annotations

from copy import deepcopy

from rig_errors import RigError, require

def _require(condition, message):
    require(condition, 'SCENE3D_IDENTITY_MATERIAL', message)

from scene3d_materials import project_material_slots
from scene3d_evaluate import resolve_materials
from lookdev_styles import validate_binding, validate_identity_material


def _frame_position(frame):
    value = frame.get('frame') if isinstance(frame, dict) else None
    _require(isinstance(value, dict) and set(value) == {'numerator', 'denominator'} and
            type(value['numerator']) is int and type(value['denominator']) is int and value['denominator'] > 0,
            'Expected an evaluated Scene3D frame with an exact rational frame position.')
    return value['numerator'] if value['denominator'] == 1 else deepcopy(value)


def check_identity_materials(frame, character, target_mapping, binding, registry):
    """Check explicit object mappings against one evaluated Scene3D frame.

    Each mapping record contains ``object_id``, ``node_id``, the exact asset
    document as ``asset``, and an exact ``baseline_material`` reference. The
    baseline reference is required when the projected primitive has no frame
    override. Shared resources are resolved read-only through the LookDev
    Registry.
    """
    _require(isinstance(frame, dict) and isinstance(frame.get('nodes'), dict),
            'Expected a Scene3D evaluation result.')
    frame_position = _frame_position(frame)
    _require(isinstance(character, dict) and set(character) == {'id', 'version', 'sha256'},
            'Expected exact character identity.')
    binding = validate_binding(binding)
    _require(character == binding['character'], 'Character identity does not exactly match the LookDev binding.')
    _require(isinstance(target_mapping, (list, tuple)) and len(target_mapping) <= 4096,
            'Expected a bounded explicit target mapping.')
    mapped = {}
    for item in target_mapping:
        _require(isinstance(item, dict) and set(item) ==
                {'object_id', 'node_id', 'asset', 'baseline_material'},
                'Target mapping needs object_id, node_id, asset and baseline_material.')
        _require(all(isinstance(item[key], str) and item[key] for key in ('object_id', 'node_id')),
                'Target mapping IDs must be nonempty strings.')
        _require(item['object_id'] not in mapped, 'Target mapping repeats an object ID.')
        mapped[item['object_id']] = item

    bound = {}
    for semantic, slot in binding['slots'].items():
        for target in slot['targets']:
            bound[(target['object_id'], target['slot_id'])] = (semantic, slot)
    # Let the canonical resolver validate every evaluated exact pin. A stale
    # reference is an input error, not a verified identity result.
    resolve_materials(frame, registry)

    records, seen = [], set()
    for object_id, item in mapped.items():
        node_id = item['node_id']
        candidates = [(slot_id, semantic, slot) for (obj, slot_id), (semantic, slot) in bound.items()
                      if obj == object_id]
        if not candidates:
            records.append(dict(object_id=object_id, node_id=node_id, status='unbound'))
            continue
        state = frame['nodes'].get(node_id)
        if state is None:
            for slot_id, semantic, _ in candidates:
                records.append(dict(object_id=object_id, node_id=node_id, slot_id=slot_id,
                                    semantic=semantic, status='missing_target'))
            continue
        projection = project_material_slots(item['asset'], overrides=state.get('material_overrides', ()))
        for slot_id, semantic, identity_slot in candidates:
            key = (object_id, slot_id)
            if key in seen:
                continue
            seen.add(key)
            base = dict(object_id=object_id, node_id=node_id, slot_id=slot_id, semantic=semantic)
            primitive = next((p for p in projection if p['mesh'] == object_id and p['slot'] == slot_id), None)
            if primitive is None:
                records.append(dict(**base, status='missing_target'))
                continue
            if primitive['override'] is None:
                reference = item['baseline_material']
                _require(isinstance(reference, dict) and reference == identity_slot['material'],
                        'Missing or mismatched evidence for the baseline material slot.')
                native = registry.reference(reference['id'], reference['version'])
                _require(native['kind'] in ('material3d', 'material-instance3d', 'material-variant3d') and
                        all(native[k] == reference[k] for k in ('id', 'version', 'path', 'sha256')),
                        'Baseline material pin differs from canonical LookDev resource.')
                effective_ref = native
            else:
                effective_ref = registry.reference(primitive['override']['id'], primitive['override']['version'])
                _require(effective_ref['kind'] in ('material3d', 'material-instance3d', 'material-variant3d') and
                         all(effective_ref[k] == primitive['override'][k] for k in ('id', 'version', 'path', 'sha256')),
                         'Frame material pin differs from canonical LookDev resource.')
            material_identity = {k: deepcopy(effective_ref.get(k)) for k in ('id', 'version', 'path', 'sha256')}
            try:
                effective = validate_identity_material(binding, semantic, registry, effective_ref)
            except RigError as exc:
                if exc.report['code'] != 'LOOKDEV_IDENTITY_PROTECTED':
                    raise
                records.append(dict(**base, status='protected_change', frame=deepcopy(frame_position),
                    baseline_material=deepcopy(identity_slot['material']), resolved_material=material_identity,
                    detail=exc.report['code']))
                continue
            records.append(dict(**base, status='verified', baseline_material=deepcopy(identity_slot['material']),
                                resolved_material=material_identity, effective_sha256=effective['sha256']))

    for (object_id, slot_id), (semantic, _) in bound.items():
        if object_id not in mapped:
            records.append(dict(object_id=object_id, slot_id=slot_id, semantic=semantic,
                                status='missing_target'))
    return dict(frame=frame_position, status='verified' if records and
                all(record['status'] == 'verified' for record in records) else 'incomplete', targets=records)
