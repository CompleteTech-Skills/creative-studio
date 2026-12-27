"""Canonical imported-component geometry projection for the saved editor scene.

The native importer owns component membership, original-world transforms and
bind deformation. This adapter only expresses its verified world vertices in the
matching browser node's local coordinates; it never selects meshes by name.
"""
from __future__ import annotations
import base64
import hashlib
import json
import numpy as np
from pathlib import Path

from rig_contracts import DEFAULT_LIMITS
from rig_errors import decode_json, require, safe_path, RigError


def base64_size(size):
    return 4 * ((size + 2) // 3)


def preview_resources(geometry, remaining):
    """Count each texture reference, including repeats, before encoding images."""
    images = [geometry.images[texture['source']] for texture in geometry.textures]
    prefixes = ['data:' + image.mime_type + ';base64,' for image in images]
    size = len(json.dumps(dict(materials=geometry.materials, images=prefixes),
                          separators=(',', ':'), allow_nan=False))
    size += sum(base64_size(len(image.data)) for image in images)
    require(size <= remaining, 'EDITOR3D_VIEW_LIMIT', 'Material resources exceed the projected payload budget.')
    return [prefix + base64.b64encode(image.data).decode('ascii')
            for prefix, image in zip(prefixes, images)], size


def _require_projectable_material(material):
    """Reject material behavior the component renderer cannot reproduce exactly."""
    pbr = material.get('pbrMetallicRoughness', {})
    unsupported = [name for name in ('baseColorTexture', 'metallicRoughnessTexture') if name in pbr]
    unsupported += [name for name in ('normalTexture', 'occlusionTexture', 'emissiveTexture') if name in material]
    unsupported += ['extensions.' + name for name in material.get('extensions', {})]
    require(not unsupported, 'EDITOR3D_VIEW_MATERIAL',
            'Imported component material projection does not support: ' + ', '.join(unsupported))


def _node_component_eligible(node, reference, asset, source_world, by_id):
    """Return True when a node satisfies all per-node component requirements."""
    if node.get('asset') != reference:
        return False
    if node.get('pose_bindings') or node.get('pose_binding'):
        return False
    metadata = node.get('metadata')
    if not isinstance(metadata, dict):
        return False
    components = asset.get('components')
    binding = metadata.get('source_component')
    if not (isinstance(components, dict) and isinstance(binding, str) and binding in components):
        return False
    meshes = components[binding]
    if not isinstance(meshes, list) or not meshes:
        return False
    if metadata.get('source_asset_sha256') != reference['sha256']:
        return False
    source_node = metadata.get('source_node')
    if type(source_node) is not int or source_node not in source_world:
        return False
    return all(isinstance(mesh, str) and mesh in by_id and by_id[mesh].source_node == source_node
               for mesh in meshes)


def project_components(root, snapshot, *, max_vertices, max_resource_bytes, max_decoded_vertices):
    from scene3d_graph import SceneGraph
    from scene3d_import import ImportedScene, evaluate_imported_vertices
    from rig_models import load_rig
    from rig_math import transform_points
    nodes = [node for node in snapshot['scene']['nodes'] if 'source_component' in node.get('metadata', {})]
    projections, cache, used, resource_bytes = {}, {}, 0, 0
    decoded_vertices, sampled_vertices = 0, 0
    if not nodes:
        return projections, used
    graph = SceneGraph.from_bundle(snapshot, snapshot['scene_path'])
    for node in nodes:
        key = None
        try:
            reference = node['asset']
            require(isinstance(reference, dict) and isinstance(reference.get('path'), str)
                    and isinstance(reference.get('sha256'), str),
                    'EDITOR3D_VIEW_COMPONENT', 'Imported node has no exact native asset binding.')
            asset = snapshot['documents'][reference['path']]
            require(reference.get('id') == asset.get('id') and reference.get('version') == asset.get('version'),
                    'EDITOR3D_VIEW_COMPONENT', 'Imported asset manifest identity differs from the node binding.')
            metadata = node.get('metadata', {})
            component = metadata['source_component']
            components = asset.get('components')
            require(isinstance(components, dict) and isinstance(component, str)
                    and component in components and isinstance(components[component], list) and components[component],
                    'EDITOR3D_VIEW_COMPONENT', 'Imported node has no exact native component mapping.')
            require(not node.get('pose_bindings') and not node.get('pose_binding'),
                    'EDITOR3D_VIEW_COMPONENT', 'Pose-bound components require the canonical timeline geometry adapter.')
            require(metadata.get('source_asset_sha256') == reference['sha256'],
                    'EDITOR3D_VIEW_COMPONENT', 'Imported component identity is absent or stale.')
            source_node = metadata.get('source_node')
            require(type(source_node) is int,
                    'EDITOR3D_VIEW_COMPONENT', 'Missing original semantic node binding.')
            key = (reference['path'], reference['sha256'])
            if key not in cache:
                require(hashlib.sha256(safe_path(root, reference['path'], exists=True).read_bytes()).hexdigest() == reference['sha256'],
                        'EDITOR3D_VIEW_COMPONENT', 'Imported asset manifest identity differs from the node binding.')
                def evidence(suffix):
                    matches = [entry for entry in asset['dependencies'] if entry['path'].endswith(suffix)]
                    require(len(matches) == 1, 'EDITOR3D_VIEW_COMPONENT', 'Missing unique native '+suffix+' evidence.')
                    entry = matches[0]
                    path = safe_path(root, entry['path'], exists=True)
                    payload = path.read_bytes()
                    require(hashlib.sha256(payload).hexdigest() == entry['sha256'],
                            'EDITOR3D_VIEW_COMPONENT', 'Imported native evidence changed.')
                    return path, decode_json(payload.decode('utf-8', errors='strict'))
                manifest_path, manifest = evidence('/native/rig.json')
                _, hierarchy = evidence('/hierarchy.json')
                _, report = evidence('/import-report.json')
                require(decoded_vertices < max_decoded_vertices, 'EDITOR3D_VIEW_LIMIT', 'Imported decoded-vertex budget exceeded.')
                try:
                    rig = load_rig(manifest_path.parent, limits={'vertices': min(DEFAULT_LIMITS['vertices'], max_decoded_vertices - decoded_vertices)})
                except RigError as error:
                    if error.report['code'] == 'RIG_LIMIT_VERTICES':
                        raise RigError('EDITOR3D_VIEW_LIMIT', 'Imported decoded-vertex budget exceeded.') from error
                    raise
                require(rig.manifest == manifest, 'EDITOR3D_VIEW_COMPONENT', 'Native manifest interpretation differs.')
                require(decoded_vertices + rig.geometry.vertex_count <= max_decoded_vertices,
                        'EDITOR3D_VIEW_LIMIT', 'Imported decoded-vertex budget exceeded.')
                decoded_vertices += rig.geometry.vertex_count
                source_world = {entry['source_node'] for entry in hierarchy['nodes']}
                by_id = rig.geometry.by_id()
                # The native importer evaluates eligible imported components, not
                # independent whole-asset instances or invalid/pose-bound nodes.
                members = [member for member in nodes
                           if _node_component_eligible(member, reference, asset, source_world, by_id)]
                planned = sum(
                    len(by_id[mesh].positions)
                    for member in members
                    for mesh in asset['components'][member['metadata']['source_component']]
                )
                require(sampled_vertices + planned <= max_vertices, 'EDITOR3D_VIEW_LIMIT', 'Imported instances exceed the sampled vertex budget.')
                imported = ImportedScene({}, reference, asset, [], hierarchy['nodes'], report)
                class ComponentView:
                    def document(self):
                        return {'nodes': members}
                    def evaluate_base(self, identifier=None):
                        return graph.evaluate_base(identifier)
                sampled = evaluate_imported_vertices(ComponentView(), imported, manifest_path.parent)['nodes']
                sampled_vertices += planned
                images, encoded_resources = preview_resources(rig.geometry, max_resource_bytes - resource_bytes)
                cache[key] = (rig.geometry, sampled, images, encoded_resources, source_world)
            if isinstance(cache[key], dict):
                raise RigError('EDITOR3D_VIEW_COMPONENT', cache[key]['error'])
            geometry, sampled, images, encoded_resources, source_world = cache[key]
            require(source_node in source_world,
                    'EDITOR3D_VIEW_COMPONENT', 'Missing original semantic node binding.')
            source_meshes = geometry.by_id()
            require(all(isinstance(mesh, str) and mesh in source_meshes and source_meshes[mesh].source_node == source_node
                        for mesh in asset['components'][component]),
                    'EDITOR3D_VIEW_COMPONENT', 'Mesh component and source node mismatch.')
            require(node['id'] in sampled and set(sampled[node['id']]) == set(asset['components'][component]),
                    'EDITOR3D_VIEW_COMPONENT', 'Native evaluated component differs from its declared mesh membership.')
            require(resource_bytes + encoded_resources <= max_resource_bytes, 'EDITOR3D_VIEW_LIMIT',
                    'Imported component resources exceed the projected payload budget.')
            count = sum(len(points) for points in sampled[node['id']].values())
            require(used + count <= max_vertices, 'EDITOR3D_VIEW_LIMIT', 'Imported instances exceed the viewport budget.')
            matrix = np.asarray(graph.evaluate_base(node['id'])['world_matrix'], dtype=float)
            inverse = np.linalg.inv(matrix)
            require(np.isfinite(inverse).all(), 'EDITOR3D_VIEW_COMPONENT', 'Imported node transform cannot be inverted.')
            meshes = []
            for identifier, points in sampled[node['id']].items():
                mesh = source_meshes[identifier]
                _require_projectable_material(geometry.materials[mesh.material])
                positions = transform_points(inverse, points)
                require(len(positions) == len(mesh.positions), 'EDITOR3D_VIEW_COMPONENT', 'Native component topology differs.')
                meshes.append(dict(id=identifier, name=mesh.name, positions=positions.tolist(),
                    triangles=mesh.triangles.tolist(), material=mesh.material, normals=None,
                    uv=mesh.attributes['TEXCOORD_0'].tolist() if 'TEXCOORD_0' in mesh.attributes else None))
            projections[node['id']] = dict(format='geometry', meshes=meshes, materials=geometry.materials,
                images=images, asset_reference=dict(reference), source_component=component, mode='authored-bind-pose')
            used += count
            resource_bytes += encoded_resources
        except (RigError, ValueError, OSError, KeyError, TypeError, UnicodeError) as error:
            message = str(error)
            if isinstance(error, OSError) or '/' in message or '\\' in message:
                message = 'Could not load native component.'
            if key is not None and key not in cache:
                cache[key] = {'error': message}
            projections[node['id']] = dict(format='unavailable', message=message)
    return projections, used
