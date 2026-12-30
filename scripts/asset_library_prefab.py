"""Inspect and expand a registered Scene3D prefab from exact library bytes."""
from __future__ import annotations

import hashlib

from asset_library_contracts import portable_path
from rig_errors import RigError, decode_json
from scene3d_contracts import all_refs, validate_prefab_instances
from scene3d_graph import SceneGraph
from scene3d_prefabs import PrefabLibrary


def inspect_registered_prefab(library, asset_ref, root_manifest_path, scene, instance_id,
                              *, parent=None, transform=None, overrides=None, limits=None):
    """Instantiate and expand one exact prefab manifest stored in an AssetLibrary.

    ``asset_ref`` selects the exact asset version. ``root_manifest_path`` selects
    its root native manifest explicitly; nested native manifests must resolve by
    exact path, kind, identity, version, and digest within that same version.
    ``scene`` is the validated destination Scene3D document.
    """
    portable_path(root_manifest_path)
    limits = {} if limits is None else limits
    if not isinstance(limits, dict) or set(limits) - {'max_nodes', 'max_files', 'max_bytes'}:
        raise RigError('ASSET_PREFAB_LIMIT', 'Limits must be an object with supported node, file, and byte bounds.')
    bounds = {'max_nodes': 10_000, 'max_files': 4096, 'max_bytes': 1024 ** 3}
    for name, value in limits.items():
        if type(value) is not int or value < 0 or value > bounds[name]:
            raise RigError('ASSET_PREFAB_LIMIT', 'Prefab limits must be finite nonnegative bounded integers.')
        bounds[name] = value
    version = library.resolve(asset_ref)
    files = {item['path']: item for item in version['files']}
    root_record = files.get(root_manifest_path)
    if root_record is None:
        raise RigError('ASSET_PREFAB_ROOT_MISSING', 'Root manifest is not in the selected exact asset version.')

    catalog = PrefabLibrary()
    visiting = set()
    registered_refs = {}
    admitted = []
    admitted_bytes = 0

    def load(reference, path=None):
        nonlocal admitted_bytes
        identity = (reference.get('kind'), reference.get('id'), reference.get('version'))
        if identity in visiting:
            raise RigError('ASSET_PREFAB_CYCLE', 'Native prefab/animation dependency cycle.')
        if identity in registered_refs:
            if registered_refs[identity] != reference:
                raise RigError('ASSET_PREFAB_HASH', 'Conflicting exact native dependency reference.')
            return
        target_path = reference.get('path') if path is None else path
        portable_path(target_path)
        record = files.get(target_path)
        if record is None:
            raise RigError('ASSET_PREFAB_DEPENDENCY', 'Native dependency path is absent from the selected asset version.')
        if len(admitted) + len(visiting) >= bounds['max_files'] or admitted_bytes + record['bytes'] > bounds['max_bytes']:
            raise RigError('ASSET_PREFAB_LIMIT', 'Prefab dependency closure exceeds its file or byte limit.')
        admitted_bytes += record['bytes']
        payload = library.read_file(asset_ref, target_path)
        digest = hashlib.sha256(payload).hexdigest()
        if digest != record['sha256'] or digest != reference.get('sha256'):
            raise RigError('ASSET_PREFAB_HASH', 'Native dependency digest does not match its exact reference.')
        document = decode_json(payload)
        if (document.get('kind'), document.get('id'), document.get('version')) != identity:
            raise RigError('ASSET_PREFAB_IDENTITY', 'Native dependency identity differs from its exact reference.')
        visiting.add(identity)
        for child in all_refs(document):
            if child.get('kind') not in ('scene3d-prefab', 'scene3d-animation'):
                raise RigError('ASSET_PREFAB_UNSUPPORTED', 'External file or unsupported native dependency is not supported.')
            load(child)
        registered = catalog.register_bytes(payload, target_path)
        expected = dict(id=document['id'], version=document['version'], kind=document['kind'],
                        path=target_path, sha256=digest)
        if registered != expected:
            raise RigError('ASSET_PREFAB_REFERENCE', 'Native dependency reference changed during registration.')
        registered_refs[identity] = registered
        visiting.remove(identity)
        admitted.append((target_path, digest))

    root_payload = library.read_file(asset_ref, root_manifest_path)
    root_digest = hashlib.sha256(root_payload).hexdigest()
    if root_digest != root_record['sha256']:
        raise RigError('ASSET_PREFAB_HASH', 'Root manifest digest differs from the registered asset file record.')
    root_document = decode_json(root_payload)
    if root_document.get('kind') not in ('scene3d-prefab', 'scene3d-animation'):
        raise RigError('ASSET_PREFAB_KIND', 'Root manifest must be a Scene3D prefab or animation JSON document.')
    root_reference = dict(id=root_document['id'], version=root_document['version'],
                          kind=root_document['kind'], path=root_manifest_path, sha256=root_digest)
    load(root_reference, root_manifest_path)
    if root_document['kind'] != 'scene3d-prefab':
        raise RigError('ASSET_PREFAB_KIND', 'Only a Scene3D prefab can be instantiated.')

    graph = SceneGraph(scene)
    catalog.instantiate(graph, root_reference, instance_id, parent=parent,
                        transform=transform, overrides=overrides)
    evidence = validate_prefab_instances(graph.document(), catalog.resolve, max_nodes=bounds['max_nodes'])
    expanded = catalog.expand(graph.document())
    placement = SceneGraph(expanded['scene']).evaluate_base(instance_id)['world_matrix']
    return {
        'root': {'asset': dict(id=asset_ref['id'], version=asset_ref['version'], sha256=asset_ref['sha256']),
                 'path': root_manifest_path, 'id': root_document['id'], 'version': root_document['version'],
                 'sha256': root_digest},
        'dependencies': [{'path': path, 'sha256': digest} for path, digest in sorted(admitted)],
        'fixture': bool(evidence['fixture']),
        'expanded_nodes': evidence['expanded_nodes'],
        'expanded_animations': len(expanded['derived_documents']),
        'instance_world_matrix': placement,
        'scene': expanded['scene'],
    }
