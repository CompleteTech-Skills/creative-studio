"""Read-only technical verification for generated Scene3D environment assets."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile

from rig_errors import require
from scene3d_contracts import load_project
from scene3d_environment import load_meshes
from scene3d_graph import SceneGraph


def validate_environment(library, reference, *, max_bytes=256 * 1024 * 1024):
    """Verify one exact, self-contained generated environment from AssetLibrary.

    Only verified inventory bytes are copied into a private temporary project;
    the library is never modified. The report describes technical structure and
    deliberately leaves visual review pending.
    """
    require(type(max_bytes) is int and 0 < max_bytes <= 1024 * 1024 * 1024,
            'Environment byte budget must be a positive bounded integer.',
            'ASSET_ENVIRONMENT_LIMIT')
    manifest = library.resolve(reference)
    require(manifest['identity']['kind'] == 'environment',
            'Expected an environment AssetLibrary version.', 'ASSET_ENVIRONMENT_CATEGORY')
    require(not (manifest['dependencies'] or manifest['provenance']['parents'] or
                 manifest['metadata']['style_refs']),
            'Environment project must be self-contained.', 'ASSET_ENVIRONMENT_UNSUPPORTED')
    files = manifest['files']
    total = sum(f['bytes'] for f in files)
    require(total <= max_bytes, 'Environment inventory exceeds the byte budget.',
            'ASSET_ENVIRONMENT_LIMIT')
    require(any(f['path'] == 'project.json' for f in files),
            'Environment inventory must contain project.json.', 'ASSET_ENVIRONMENT_MANIFEST')

    hashes = {}
    with tempfile.TemporaryDirectory(prefix='asset-environment-') as temporary:
        root = Path(temporary)
        os.chmod(root, 0o700)
        for record in files:
            raw = library.read_own_file(reference, record['path'])
            require(len(raw) == record['bytes'] and hashlib.sha256(raw).hexdigest() == record['sha256'],
                    'Verified environment bytes changed during staging.',
                    'ASSET_ENVIRONMENT_INTEGRITY')
            target = root.joinpath(*record['path'].split('/'))
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            target.write_bytes(raw)
            hashes[record['path']] = record['sha256']

        bundle = load_project(root)
        require(set(bundle['inventory']) == set(hashes),
                'Environment inventory must be the exact Scene3D project closure.',
                'ASSET_ENVIRONMENT_UNSUPPORTED')
        scenes = [(path, document) for path, document in bundle['documents'].items()
                  if document['kind'] == 'scene3d-scene'
                  and any('generator_id' in node['metadata'] for node in document['nodes'])]
        require(bool(scenes), 'Environment project contains no scene.',
                'ASSET_ENVIRONMENT_GEOMETRY')
        node_count = vertex_count = triangle_count = 0
        measured_bounds = []
        for scene_path, scene in scenes:
            meshes = load_meshes(root, scene_path)
            mesh_nodes = {node['id']: node for node in scene['nodes']
                          if node['type'] == 'mesh_instance'}
            generated = {identifier: node for identifier, node in mesh_nodes.items()
                         if 'generator_id' in node['metadata'] and 'asset' in node}
            require(bool(generated) and set(meshes) == set(generated),
                    'Generated scene geometry is unresolved or unsupported.',
                    'ASSET_ENVIRONMENT_GEOMETRY')
            graph = SceneGraph(scene)
            for identifier, mesh in meshes.items():
                require(bool(mesh['vertices']) and bool(mesh['triangles']),
                        'Generated mesh has no geometry.', 'ASSET_ENVIRONMENT_GEOMETRY')
                evaluated = graph.evaluate_base(identifier, aggregate_bounds=False)
                bounds = evaluated['own_world_bounds']
                require(bounds is not None, 'Generated mesh has no transformed bounds.',
                        'ASSET_ENVIRONMENT_GEOMETRY')
                measured_bounds.append(bounds)
                node_count += 1
                vertex_count += len(mesh['vertices'])
                triangle_count += len(mesh['triangles'])
        require(node_count > 0 and vertex_count > 0 and triangle_count > 0,
                'Environment project has no generated geometry.', 'ASSET_ENVIRONMENT_GEOMETRY')

    minimum = [min(b['minimum'][i] for b in measured_bounds) for i in range(3)]
    maximum = [max(b['maximum'][i] for b in measured_bounds) for i in range(3)]
    return {
        'schema_version': 1,
        'reference': dict(reference),
        'source_files': [{'path': path, 'bytes': next(f['bytes'] for f in files if f['path'] == path),
                          'sha256': digest} for path, digest in sorted(hashes.items())],
        'geometry': {'scene_count': len(scenes), 'mesh_node_count': node_count,
                     'vertex_count': vertex_count, 'triangle_count': triangle_count,
                     'bounds': {'minimum': minimum, 'maximum': maximum}},
        'review_status': 'unreviewed',
        'production_approved': False,
    }
