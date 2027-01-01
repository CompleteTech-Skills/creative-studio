"""Deterministic mapping from continuity entities to evaluated Scene3D nodes."""
from collections import Counter
import math

import numpy as np

from continuity_contracts import validate_document, definitions
from scene3d_contracts import COORDINATES, validate_document as validate_scene
from scene3d_math import evaluate_transforms, local_matrix
from rig_math import decompose


def _reference(value, label):
    from jsonschema import Draft202012Validator
    if not Draft202012Validator({'$defs': definitions(), '$ref': '#/$defs/ref'}).is_valid(value):
        raise ValueError(f'CONTINUITY_MAPPING_REFERENCE: invalid {label} source reference')
    result = dict(value)
    if result['kind'] != 'scene3d-scene':
        raise ValueError(f'CONTINUITY_MAPPING_REFERENCE: {label} must pin a Scene3D scene')
    return result


def _mapping_matrix(transform):
    try:
        matrix = local_matrix(transform)
        # TRS decomposition rejects shear and transforms outside the continuity contract.
        decompose(matrix)
    except Exception as exc:
        raise ValueError('CONTINUITY_MAPPING_TRANSFORM: scene mapping is not faithfully representable') from exc
    return matrix


def _point(matrix, position):
    value = matrix @ np.array([*position, 1.0], dtype=np.float64)
    if not np.isfinite(value).all() or abs(value[3]) < 1e-12:
        raise ValueError('CONTINUITY_MAPPING_TRANSFORM: mapped point is not finite')
    return [float(x / value[3]) for x in value[:3]]


def _scene(value):
    if not isinstance(value, dict):
        raise ValueError('CONTINUITY_MAPPING_COORDINATES: expected a Scene3D document')
    scene = validate_scene(value, 'scene')
    if scene['coordinate_system'] != COORDINATES or scene['world']['coordinate_system'] != COORDINATES:
        raise ValueError('CONTINUITY_MAPPING_COORDINATES: only canonical meter scene coordinates are supported')
    evaluated = evaluate_transforms(scene)
    return scene, evaluated


def _entities(values):
    if not isinstance(values, (list, tuple)):
        raise ValueError('CONTINUITY_MAPPING_ENTITY: entity records must be a sequence')
    result = {}
    for raw in values:
        item = validate_document(raw, 'entity')
        if item['entity_id'] in result:
            raise ValueError('CONTINUITY_MAPPING_ENTITY: duplicate persistent entity ID')
        result[item['entity_id']] = item
    return result


def _side(bindings, entities, allowed_ids, shot_id, scene, evaluated, source, transform):
    if not isinstance(bindings, (list, tuple)):
        raise ValueError('CONTINUITY_MAPPING_INSTANCE: bindings must be a sequence')
    rows = []
    ids = Counter()
    for binding in bindings:
        if not isinstance(binding, dict) or set(binding) != {'entity_id', 'instance_id', 'shot_id', 'node_id', 'physically_present'}:
            raise ValueError('CONTINUITY_MAPPING_INSTANCE: malformed concrete instance binding')
        if binding['shot_id'] != shot_id:
            continue
        entity = entities.get(binding['entity_id'])
        if binding['entity_id'] not in allowed_ids or entity is None:
            continue
        if binding['instance_id'] not in entity['shot_instance_ids']:
            continue
        ids[binding['instance_id']] += 1
        if binding['node_id'] not in evaluated:
            continue
        node = evaluated[binding['node_id']]
        rows.append((binding, entity, node))
    by_entity = {}
    for binding, entity, node in rows:
        by_entity.setdefault(entity['entity_id'], []).append((binding, node))
    result = {}
    for entity_id, items in by_entity.items():
        if len(items) != 1:
            continue
        binding, node = items[0]
        pos = _point(transform, node['world_position'])
        source_info = dict(source)
        source_info.update(node_id=binding['node_id'], instance_id=binding['instance_id'], entity_id=entity_id)
        result[entity_id] = dict(position=pos, physically_present=bool(binding['physically_present']),
                                 visible=bool(node['visible']), source=source_info)
    return result, ids


def map_link_world(out_entities, link, outgoing_scene, incoming_scene, outgoing_bindings, incoming_bindings,
                   *, outgoing_source, incoming_source, tolerance=1e-6):
    """Map link endpoints into canonical world placements and report discrepancies.

    Bindings explicitly associate persistent entity and concrete shot-instance IDs with
    node IDs. Node names are deliberately ignored. The link scene mapping converts the
    incoming scene coordinates into outgoing/world coordinates.
    """
    link = validate_document(link, 'link')
    out_entities = _entities(out_entities)
    # The supplied registry records include both endpoints, distinguished by the link map.
    incoming_scene, incoming_eval = _scene(incoming_scene)
    outgoing_scene, outgoing_eval = _scene(outgoing_scene)
    out_ref, in_ref = _reference(outgoing_source, 'outgoing scene'), _reference(incoming_source, 'incoming scene')
    if (out_ref['id'], out_ref['version']) != (outgoing_scene['id'], outgoing_scene['version']):
        raise ValueError('CONTINUITY_MAPPING_REFERENCE: outgoing source does not identify the supplied scene')
    if (in_ref['id'], in_ref['version']) != (incoming_scene['id'], incoming_scene['version']):
        raise ValueError('CONTINUITY_MAPPING_REFERENCE: incoming source does not identify the supplied scene')
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('CONTINUITY_MAPPING_TOLERANCE: expected a finite nonnegative tolerance')
    entity_mapping = link['entity_mapping']
    if len(set(entity_mapping.values())) != len(entity_mapping):
        raise ValueError('CONTINUITY_MAPPING_INSTANCE: multiple outgoing entities map to one incoming entity')
    for entity_id in set(entity_mapping) | set(entity_mapping.values()):
        if entity_id not in out_entities:
            raise ValueError('CONTINUITY_MAPPING_ENTITY: entity mapping references an absent entity')
    worlds = {out_entities[key]['world_id'] for key in set(entity_mapping) | set(entity_mapping.values())}
    if len(worlds) > 1:
        raise ValueError('CONTINUITY_MAPPING_WORLD: mapped entities belong to incompatible worlds')
    if worlds and (link['outgoing']['world_id'] not in worlds or link['incoming']['world_id'] not in worlds):
        raise ValueError('CONTINUITY_MAPPING_WORLD: link endpoint world disagrees with mapped entities')
    transform = _mapping_matrix(link['scene_mapping'])
    out, out_ids = _side(outgoing_bindings, out_entities, set(entity_mapping), link['outgoing_shot_id'], outgoing_scene, outgoing_eval, out_ref, np.eye(4))
    inc, in_ids = _side(incoming_bindings, out_entities, set(entity_mapping.values()), link['incoming_shot_id'], incoming_scene, incoming_eval, in_ref, transform)
    diagnostics = []
    if any(count > 1 for count in out_ids.values()) or any(count > 1 for count in in_ids.values()):
        diagnostics.append(dict(code='duplicate_instance_assignment', sources=[out_ref, in_ref],
                                message='A concrete shot instance is assigned more than once.'))
    ambiguous = sorted(entity_id for entity_id in set(entity_mapping)
                       if sum(1 for binding in outgoing_bindings
                              if binding.get('entity_id') == entity_id and
                              binding.get('shot_id') == link['outgoing_shot_id']) > 1)
    ambiguous.extend(sorted(entity_id for entity_id in set(entity_mapping.values())
                            if sum(1 for binding in incoming_bindings
                                   if binding.get('entity_id') == entity_id and
                                   binding.get('shot_id') == link['incoming_shot_id']) > 1))
    if ambiguous:
        diagnostics.append(dict(code='ambiguous_instance_assignment', entity_ids=sorted(ambiguous),
                                sources=[out_ref, in_ref],
                                message='An entity has multiple concrete instance or node assignments for the shot.'))
    if not entity_mapping:
        diagnostics.append(dict(code='unmapped_location', sources=[out_ref, in_ref],
                                message='The link contains no persistent entity location mapping.'))
    placements = []
    for entity_id in sorted(entity_mapping):
        incoming_id = entity_mapping[entity_id]
        if entity_id not in out or incoming_id not in inc:
            diagnostics.append(dict(code='unmapped_location', entity_id=entity_id,
                                    sources=[out_ref, in_ref],
                                    message='A mapped entity has no unique evaluated node assignment.'))
            continue
        left, right = out[entity_id], inc[incoming_id]
        distance = math.dist(left['position'], right['position'])
        if distance > tolerance:
            diagnostics.append(dict(code='unexplained_displacement', entity_id=entity_id,
                                    distance=distance, tolerance=float(tolerance),
                                    sources=[left['source'], right['source']],
                                    message='Mapped world placements differ beyond tolerance.'))
        placements.append(dict(entity_id=entity_id, incoming_entity_id=incoming_id,
                               outgoing=left, incoming=right))
    diagnostics.sort(key=lambda item: (item['code'], item.get('entity_id', '')))
    return dict(world_id=next(iter(worlds), None), placements=placements, diagnostics=diagnostics,
                source=dict(link_id=link['link_id'], outgoing_scene=out_ref, incoming_scene=in_ref))
