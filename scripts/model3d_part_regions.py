"""Reversibly assign measured mesh faces to semantic Model3D parts.

These operations only edit semantic ownership metadata. They never alter mesh
positions, triangles, materials, source records, or native payloads.
"""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
import math

from model3d_contracts import validate_contract
from rig_errors import require


def _asset_and_mesh(document, measured_geometry, mesh_id, source_revision):
    """Check the supplied asset structure and bind work to measured geometry."""
    validate_contract(document)
    require(document.get('kind') == 'model3d-asset', 'MODEL3D_SCHEMA',
            'Part-region edits require a Model3D asset document.')
    require(isinstance(source_revision, str) and source_revision == document['version'] ==
            document['generation_revision'], 'MODEL3D_STALE',
            'Source revision must match the validated asset version and generation revision.')
    require(hasattr(measured_geometry, 'by_id') and callable(measured_geometry.by_id),
            'MODEL3D_MEASUREMENTS', 'Supply measured native Geometry from the existing importer.')
    mesh = measured_geometry.by_id().get(mesh_id)
    require(mesh is not None, 'MODEL3D_REFERENCE', 'Requested mesh is absent from measured geometry.')
    details = [item for item in document['mesh_details'] if item['mesh_id'] == mesh_id and item['lod'] == 0]
    require(len(details) == 1 and details[0]['triangles'] == len(mesh.triangles)
            and details[0]['vertices'] == len(mesh.positions)
            and details[0]['material_slot'] == mesh.material,
            'MODEL3D_MEASUREMENTS', 'Measured mesh counts or material slot do not match the asset base-mesh record.')
    require(measured_geometry.triangle_count == document['measurements']['triangles']
            and measured_geometry.vertex_count == document['measurements']['vertices'],
            'MODEL3D_MEASUREMENTS', 'Measured geometry totals do not match the asset document.')
    # Bounds and triangle/vertex totals bind the supplied measured geometry to
    # the asset's recorded inspection summary; the native payload hash remains
    # authoritative and callers must obtain Geometry from that validated file.
    minimum, maximum = [math.inf] * 3, [-math.inf] * 3
    for item in measured_geometry.meshes:
        for point in item.positions:
            for axis in range(3):
                coordinate = float(point[axis])
                require(math.isfinite(coordinate), 'MODEL3D_MEASUREMENTS',
                        'Measured geometry coordinates must be finite.')
                minimum[axis] = min(minimum[axis], coordinate)
                maximum[axis] = max(maximum[axis], coordinate)
    require(all(math.isfinite(value) for value in minimum + maximum), 'MODEL3D_MEASUREMENTS',
            'Measured geometry has no vertices.')
    measured_bounds = document['measurements']['bounds']
    require(all(abs(a-b) <= 1e-6 * max(1., abs(a), abs(b))
                for a, b in zip(minimum, measured_bounds['minimum']))
            and all(abs(a-b) <= 1e-6 * max(1., abs(a), abs(b))
                    for a, b in zip(maximum, measured_bounds['maximum'])),
            'MODEL3D_MEASUREMENTS', 'Measured geometry bounds do not match the asset inspection summary.')
    return mesh


def _indices(values, count):
    require(isinstance(values, (list, tuple)) and bool(values), 'MODEL3D_REGION',
            'Every named region needs a nonempty face selection.')
    result = list(values)
    require(all(not isinstance(value, bool) and isinstance(value, int) and 0 <= value < count
                for value in result), 'MODEL3D_REGION',
            'Face selections must contain valid measured triangle indices.')
    require(len(set(result)) == len(result), 'MODEL3D_REGION',
            'A face selection cannot repeat a triangle.')
    return result


def _face_uncertainties(document, mesh_id):
    return [item for item in document.get('uncertainties', [])
            if item.get('scope', {}).get('level') in ('faces', 'vertices')
            and item.get('scope', {}).get('target') == mesh_id]


def _child_parts(document, part_ids):
    return [part for part in document['parts'] if part.get('parent') in part_ids]


def split_regions(document, measured_geometry, *, mesh_id, selections, source_revision):
    """Split a whole-mesh owner into named, exact-cover face regions.

    `selections` maps part IDs to nonempty triangle-index lists. The current
    whole-mesh owner's ID must occur in the mapping and remains the first owner.
    New region owners copy its semantic metadata, including visible evidence.
    """
    mesh = _asset_and_mesh(document, measured_geometry, mesh_id, source_revision)
    require(isinstance(selections, Mapping) and len(selections) >= 2,
            'MODEL3D_REGION', 'A split needs at least two named regions.')
    parts = document['parts']
    owners = [part for part in parts if mesh_id in part['mesh_ids']]
    region_owners = [part for part in parts
                     if any(region['mesh_id'] == mesh_id for region in part['mesh_regions'])]
    require(len(owners) == 1 and not region_owners, 'MODEL3D_REGION',
            'Splitting requires one existing whole-mesh owner and no prior regional owners.')
    owner = owners[0]
    owner_id = owner['id']
    require(owner_id in selections, 'MODEL3D_REGION',
            'The existing whole-mesh owner must retain one named region.')
    require(not owner['attachments'], 'MODEL3D_ATTACHMENT',
            'Attachments need explicit rebinding before splitting this owner.')
    require(owner['rig_association'] is None, 'MODEL3D_RIG',
            'Rig associations need explicit rebinding before splitting this owner.')
    require(not _face_uncertainties(document, mesh_id), 'MODEL3D_UNCERTAINTY',
            'Scoped mesh uncertainties need explicit rebinding before splitting.')
    child_ids = {part['id'] for part in _child_parts(document, {owner_id})}
    require(not child_ids, 'MODEL3D_HIERARCHY',
            'Child hierarchy links need explicit rebinding before splitting this owner.')
    require(all(isinstance(part_id, str) and part_id for part_id in selections) and
            len(set(selections)) == len(selections), 'MODEL3D_REGION',
            'Region owner IDs must be unique nonempty strings.')
    existing_ids = {part['id'] for part in parts}
    require(set(selections) - {owner_id} <= set(selections) - existing_ids,
            'MODEL3D_REGION', 'New region IDs must not collide with existing part IDs.')
    normalized = {part_id: _indices(indices, len(mesh.triangles))
                  for part_id, indices in selections.items()}
    flattened = [index for indices in normalized.values() for index in indices]
    require(len(flattened) == len(set(flattened)) and
            set(flattened) == set(range(len(mesh.triangles))), 'MODEL3D_REGION',
            'Named regions must own every measured triangle exactly once.')

    result = deepcopy(document)
    result_parts = result['parts']
    result_owner = next(part for part in result_parts if part['id'] == owner_id)
    result_owner['mesh_ids'] = []
    result_owner['mesh_regions'] = [dict(mesh_id=mesh_id, face_indices=normalized[owner_id])]
    for part_id, face_indices in normalized.items():
        if part_id == owner_id:
            continue
        added = deepcopy(result_owner)
        added.update(id=part_id, name=part_id, mesh_ids=[],
                     mesh_regions=[dict(mesh_id=mesh_id, face_indices=face_indices)],
                     attachments=[], uncertainty_ids=[], edit_history=[], parent=result_owner['parent'])
        result_parts.append(added)
    validate_contract(result)
    return result


def combine_regions(document, measured_geometry, *, part_ids, new_part, source_revision):
    """Combine exact-cover compatible regions into one whole-mesh owner."""
    validate_contract(document)
    require(isinstance(part_ids, (list, tuple)) and len(part_ids) >= 2 and
            all(isinstance(part_id, str) and part_id for part_id in part_ids) and
            len(set(part_ids)) == len(part_ids), 'MODEL3D_REGION',
            'Combine needs at least two distinct regional part IDs.')
    by_part = {part['id']: part for part in document.get('parts', [])}
    require(new_part in part_ids and all(part_id in by_part for part_id in part_ids),
            'MODEL3D_REFERENCE', 'Combined parts and surviving owner must exist.')
    selected = [by_part[part_id] for part_id in part_ids]
    meshes = {region['mesh_id'] for part in selected for region in part['mesh_regions']}
    require(len(meshes) == 1, 'MODEL3D_REGION', 'Combined regions must reference exactly one mesh.')
    mesh_id = next(iter(meshes))
    mesh = _asset_and_mesh(document, measured_geometry, mesh_id, source_revision)
    require(all(not part['mesh_ids'] and len(part['mesh_regions']) == 1 and
                part['mesh_regions'][0]['mesh_id'] == mesh_id for part in selected),
            'MODEL3D_REGION', 'Combine accepts only single-mesh regional owners.')
    all_region_owners = {part['id'] for part in document['parts']
                         if any(region['mesh_id'] == mesh_id for region in part['mesh_regions'])}
    require(all_region_owners == set(part_ids)
            and not any(mesh_id in part['mesh_ids'] for part in document['parts']),
            'MODEL3D_REGION', 'Combine must include every regional owner and cannot leave a whole-mesh owner behind.')
    require(not any(part['attachments'] for part in selected), 'MODEL3D_ATTACHMENT',
            'Attachments need explicit rebinding before combining owners.')
    require(not _child_parts(document, set(part_ids)), 'MODEL3D_HIERARCHY',
            'Child hierarchy links need explicit rebinding before combining owners.')
    require(not _face_uncertainties(document, mesh_id), 'MODEL3D_UNCERTAINTY',
            'Scoped mesh uncertainties need explicit review before combining owners.')
    removed_ids = set(part_ids) - {new_part}
    require(not any(item.get('target') in removed_ids for item in document.get('uncertainties', [])),
            'MODEL3D_UNCERTAINTY', 'Part-targeted uncertainties need explicit rebinding before combining owners.')
    reference = by_part[new_part]
    for part in selected:
        require(all(part[field] == reference[field] for field in
                    ('parent', 'local_transform', 'material_ids', 'source_ids', 'version',
                     'category', 'pivot_m', 'anatomical_side', 'confidence',
                     'confidence_method', 'rig_association', 'review_state')),
                'MODEL3D_REGION', 'Combined regions must have compatible hierarchy, material, source and transform metadata.')
    all_faces = [index for part in selected for index in part['mesh_regions'][0]['face_indices']]
    require(len(all_faces) == len(set(all_faces)) and set(all_faces) == set(range(len(mesh.triangles))),
            'MODEL3D_REGION', 'Combined regions must cover every measured triangle exactly once.')
    result = deepcopy(document)
    keep = next(part for part in result['parts'] if part['id'] == new_part)
    keep['mesh_ids'] = [mesh_id]
    keep['mesh_regions'] = []
    for field in ('uncertainty_ids', 'visible_evidence', 'inferred_geometry',
                  'decomposition_components', 'edit_history'):
        merged = []
        seen = set()
        for part in selected:
            for item in part[field]:
                marker = repr(item)
                if marker not in seen:
                    merged.append(deepcopy(item))
                    seen.add(marker)
        keep[field] = merged
    result['parts'] = [part for part in result['parts'] if part['id'] not in removed_ids]
    validate_contract(result)
    return result
