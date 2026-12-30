"""Bind verified character-decomposition components to existing Model3D parts.

Bindings are explicit provenance references. They do not reconstruct anatomy,
change geometry, or make a visual or semantic approval claim.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path

from rig_errors import object_hash, require
from model3d_validation import validate_document


def _file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def apply_binding(asset, decomposition_root, bindings, *, expected_prior_digest=None, asset_root=None):
    """Return a detached, validated asset revision with explicit bindings.

    ``decomposition_root`` is loaded by the decomposition owner. ``asset_root``
    contains the Model3D payloads and defaults to ``decomposition_root``. Each
    binding names a component, part and actual mesh; optional face indices are
    checked against decoded base geometry. Existing references may be corrected
    only with the current asset document digest.
    """
    from character_decomposition import load_decomposition

    require(isinstance(asset, dict), 'MODEL3D_BINDING', 'A Model3D asset document is required.')
    require(isinstance(bindings, (list, tuple)) and bindings,
            'MODEL3D_BINDING', 'At least one explicit component binding is required.')
    manifest = load_decomposition(decomposition_root, verify=True)
    components = {item['id']: item for item in manifest.get('components', [])}
    prior_digest = object_hash(asset)
    if expected_prior_digest is not None:
        require(expected_prior_digest == prior_digest, 'MODEL3D_BINDING_STALE',
                'Expected prior Model3D document digest is stale.')

    root = asset_root if asset_root is not None else decomposition_root
    report = validate_document(asset, root)
    require(report.get('geometry_inspected') is True, 'MODEL3D_BINDING',
            'Model3D payload geometry was not inspected.')
    parts = {item['id']: item for item in asset.get('parts', [])}
    normalized = []
    seen = set()
    details = {(item['lod'], item['mesh_id']): item for item in asset.get('mesh_details', [])}
    for binding in bindings:
        require(isinstance(binding, dict), 'MODEL3D_BINDING', 'Each binding must be an object.')
        component_id, part_id, mesh_id = (binding.get(key) for key in ('component_id', 'part_id', 'mesh_id'))
        require(all(isinstance(value, str) and value.strip() for value in (component_id, part_id, mesh_id)),
                'MODEL3D_BINDING', 'Explicit component, part and mesh IDs are required.')
        key = (component_id, part_id)
        require(key not in seen, 'MODEL3D_BINDING', 'Repeated component-to-part binding.')
        seen.add(key)
        require(component_id in components, 'MODEL3D_BINDING', 'Unknown decomposition component ID: ' + component_id)
        require(components[component_id].get('review', {}).get('status') != 'rejected',
                'MODEL3D_BINDING', 'A rejected decomposition component cannot be bound.')
        require(part_id in parts, 'MODEL3D_BINDING', 'Unknown Model3D part ID: ' + part_id)
        detail = details.get((0, mesh_id))
        require(detail is not None, 'MODEL3D_BINDING',
                'Selected mesh ID does not resolve to exactly one base geometry record.')
        part = parts[part_id]
        require(mesh_id in part.get('mesh_ids', []) or any(
            region.get('mesh_id') == mesh_id for region in part.get('mesh_regions', [])),
            'MODEL3D_BINDING', 'Selected mesh is not assigned to the explicitly selected Model3D part.')
        indices = binding.get('face_indices', [])
        require(isinstance(indices, (list, tuple)) and all(type(index) is int and index >= 0 for index in indices),
                'MODEL3D_BINDING', 'Face indices must be nonnegative integers.')
        require(len(indices) == len(set(indices)), 'MODEL3D_BINDING', 'Face indices must not repeat.')
        require(all(index < detail['triangles'] for index in indices), 'MODEL3D_BINDING',
                'A supplied face index is outside the selected mesh geometry.')
        old = any(ref.get('component_id') == component_id for ref in part.get('decomposition_components', []))
        require(not old or expected_prior_digest == prior_digest, 'MODEL3D_BINDING_STALE',
                'Correcting a binding requires the expected current Model3D document digest.')
        normalized.append((component_id, part_id, mesh_id))

    manifest_path = Path(decomposition_root).resolve() / 'decomposition.json'
    payload_root = Path(root).resolve()
    try:
        relative_manifest = manifest_path.relative_to(payload_root).as_posix()
    except ValueError as exc:
        raise ValueError('decomposition manifest must be inside the Model3D payload root to form a safe file reference') from exc
    require(not manifest_path.is_symlink() and manifest_path.is_file(), 'MODEL3D_BINDING',
            'Verified decomposition manifest must be a regular file.')
    identity_ref = {'path': relative_manifest, 'sha256': _file_digest(manifest_path),
                    'bytes': manifest_path.stat().st_size, 'media_type': 'application/json'}
    result = deepcopy(asset)
    parts = {item['id']: item for item in result['parts']}
    for component_id, part_id, _mesh_id in normalized:
        references = parts[part_id].setdefault('decomposition_components', [])
        replacement = {'component_id': component_id, 'manifest': deepcopy(identity_ref)}
        match = next((i for i, ref in enumerate(references) if ref.get('component_id') == component_id), None)
        if match is None:
            references.append(replacement)
        else:
            references[match] = replacement
        parts[part_id]['review_state'] = 'pending'
    result['review']['status'] = 'pending'
    checked = validate_document(result, root)
    require(checked.get('geometry_inspected') is True, 'MODEL3D_BINDING',
            'Bound Model3D revision did not pass geometry validation.')
    return {'asset': result, 'affected_ids': {
                'components': sorted({component for component, _, _ in normalized}),
                'parts': sorted({part for _, part, _ in normalized}),
                'meshes': sorted({mesh for _, _, mesh in normalized})},
            'review_status': 'pending', 'prior_digest': prior_digest,
            'revision_digest': object_hash(result), 'digest': object_hash(result),
            'decomposition_digest': identity_ref['sha256'], 'validation': checked}
