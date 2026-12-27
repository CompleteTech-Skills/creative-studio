"""Save, edit and independently verify named static Model3D parts with Blender."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile

import numpy as np

from atomic_publish import _rename_no_replace
from rig_blender import _run
from rig_errors import RigError, atomic_json, require, sha256
from rig_geometry import MIN_SCENE_EXTENT_M
from rig_gltf import GltfBuilder, build_static_gltf, read_gltf
from rig_import import load_character_model
from rig_mesh_precision import exact_coordinates
from rig_models import Geometry, validate_geometry


def _vector(value, size, lower, upper):
    require(isinstance(value, (list, tuple)) and len(value) == size
            and all(type(x) in (int, float) and lower <= x <= upper for x in value),
            'MODEL3D_BLENDER_EDIT', 'Expected a bounded numeric edit vector.')
    return np.array(value, dtype=np.float32)


def _names(values):
    require(all(isinstance(v, str) and v and v.isprintable() and v == v.strip()
                and len(v.encode('utf-8')) <= 63 for v in values)
            and len(set(values)) == len(values), 'MODEL3D_BLENDER_NAME',
            'Blender datablock names must be unique printable names of at most 63 UTF-8 bytes.')


def _oriented_areas(points, triangles):
    """Return exact area vectors for the profile's bounded interchange faces."""
    vertices = exact_coordinates(points)
    for i, j, k in triangles:
        a, b, c = vertices[i], vertices[j], vertices[k]
        left = [y - x for x, y in zip(a, b)]
        right = [y - x for x, y in zip(a, c)]
        yield tuple(left[u] * right[v] - left[v] * right[u] for u, v in ((1, 2), (2, 0), (0, 1)))


def _preserves_winding(before, after, triangles):
    return all(sum(x * y for x, y in zip(a, b)) > 0
               for a, b in zip(_oriented_areas(before, triangles), _oriented_areas(after, triangles)))


def _source_mesh(mesh, points):
    # Sum exact area vectors before rounding so small faces survive cancellation.
    sums = [[0, 0, 0] for _ in points]
    for triangle, area in zip(mesh.triangles, _oriented_areas(points, mesh.triangles)):
        for index in triangle:
            sums[index] = [a + b for a, b in zip(sums[index], area)]
    # Bounded float32 positions give nonzero areas of at least 2**-298,
    # so even their squared lengths fit in float64. Only exact zero is undefined.
    vectors = np.asarray(sums, dtype=np.float64)
    lengths = np.linalg.norm(vectors, axis=1)
    attributes = {}
    if np.all(lengths > 0):
        attributes['NORMAL'] = vectors / lengths[:, None]
    return replace(mesh, positions=points, attributes=attributes)


def _require_scene_extent(positions, stage):
    # Measure the float32 interchange coordinates in float64, like the reader.
    points = np.concatenate(tuple(positions), dtype=np.float64)
    require(np.ptp(points, axis=0).max() > MIN_SCENE_EXTENT_M, 'MODEL3D_BLENDER_PROFILE',
            f'The {stage} scene must span more than {MIN_SCENE_EXTENT_M:g} meters on at least one axis.')


def _all_vertices_referenced(mesh):
    # Geometry validation already bounds the indices. Count distinct indices
    # rather than positions because normal splits can share coordinates.
    return len(np.unique(mesh.triangles)) == len(mesh.positions)


def _profile(geometry, part, delta, color):
    require(isinstance(geometry, Geometry) and 1 <= len(geometry.meshes) <= 64
            and 1 <= len(geometry.materials) <= len(geometry.meshes)
            and geometry.vertex_count <= 16384 and geometry.triangle_count <= 32768,
            'MODEL3D_BLENDER_PROFILE', 'Expected at most 64 parts, 16384 vertices and 32768 triangles.')
    validate_geometry(geometry)
    _names([m.id for m in geometry.meshes])
    _names([m.name or m.id for m in geometry.meshes])
    _names([mat.get('name') for mat in geometry.materials])
    require(not (geometry.textures or geometry.images or geometry.samplers or geometry.extensions_used)
            and {m.material for m in geometry.meshes} == set(range(len(geometry.materials))),
            'MODEL3D_BLENDER_PROFILE', 'Only used, untextured material slots are supported.')
    source_positions = {}
    for mesh in geometry.meshes:
        positions = np.asarray(mesh.positions)
        require(not (mesh.attributes or mesh.morphs or mesh.morph_defaults)
                and isinstance(mesh.region, str) and len(mesh.region) <= 128
                and positions.dtype.kind in 'iuf' and positions.min() >= -10000 and positions.max() <= 10000
                and _all_vertices_referenced(mesh),
                'MODEL3D_BLENDER_PROFILE', 'Expected referenced static positions within 10000 meters and triangle indices only.')
        points = np.asarray(positions, dtype=np.float32)
        require(len(np.unique(points, axis=0)) == len(points), 'MODEL3D_BLENDER_PROFILE',
                'This geometry-only profile requires distinct vertex positions within each part.')
        require(_preserves_winding(positions, points, mesh.triangles), 'MODEL3D_BLENDER_PROFILE',
                'Float32 conversion must preserve face winding and nonzero area.', asset=mesh.id)
        source_positions[mesh.id] = points
    _require_scene_extent(source_positions.values(), 'source')
    for mat in geometry.materials:
        pbr = mat.get('pbrMetallicRoughness', {})
        require(not set(mat) - {'name', 'pbrMetallicRoughness'}
                and not set(pbr) - {'baseColorFactor', 'metallicFactor', 'roughnessFactor'}
                and pbr.get('baseColorFactor', [1]*4)[3] == 1,
                'MODEL3D_BLENDER_PROFILE', 'Expected opaque named base-color, metallic and roughness factors.')
    require(isinstance(part, str) and part in geometry.by_id(), 'MODEL3D_BLENDER_PART', 'Unknown target mesh ID.')
    target = geometry.by_id()[part]
    old = geometry.materials[target.material]
    positions = source_positions[part]
    moved = positions + delta
    require(np.any(positions != moved) and len(np.unique(moved, axis=0)) == len(positions)
            and not np.allclose(color, old.get('pbrMetallicRoughness', {}).get('baseColorFactor', [1]*4),
                                rtol=0, atol=1e-6),
            'MODEL3D_BLENDER_EDIT', 'Edit must move the mesh, preserve distinct positions and change its opaque color.')
    # Positive normal dot products across consecutive steps are not transitive.
    require(_preserves_winding(positions, moved, target.triangles)
            and _preserves_winding(np.asarray(target.positions), moved, target.triangles), 'MODEL3D_BLENDER_EDIT',
            'The float32 edit must preserve face winding and nonzero area.', asset=part)
    _require_scene_extent((moved if mesh_id == part else points for mesh_id, points in source_positions.items()),
                          'edited')
    shared = sum(m.material == target.material for m in geometry.meshes) > 1
    material_name = old['name']
    if shared:
        material_name = 'edited.' + part
        _names([m['name'] for m in geometry.materials] + [material_name])
    return shared, material_name, source_positions


def _faces(positions, indices):
    # Canonicalize face order and cyclic corner order, while preserving winding
    # and multiplicity. Blender can renumber vertices and split flat normals.
    faces = []
    for points in positions[indices]:
        a, b, c = map(tuple, points)
        faces.append(min((a, b, c), (b, c, a), (c, a, b)))
    return sorted(faces)


def _record_fixture(path, fixture):
    # Blender writes the object extras. Asset-level provenance is the host's
    # import contract, so add it to the native export before hashing the file.
    document = read_gltf(path)
    require(len(document.buffers) == 1 and 'uri' not in document.json['buffers'][0],
            'MODEL3D_BLENDER_VERIFY', 'Expected a Blender GLB with one embedded buffer.')
    builder = GltfBuilder()
    builder.json = document.json
    builder.binary.extend(document.buffers[0])
    builder.json['asset'].setdefault('extras', {}).setdefault('hatchSource', {})['fixture'] = fixture
    builder.write(path)


def _verify(path, geometry, part, delta, color, material_name, fixture):
    document = read_gltf(path).json
    extras = document['asset'].get('extras', {})
    provenance = extras.get('hatchSource') if isinstance(extras, dict) else None
    require(isinstance(provenance, dict) and provenance.get('fixture') is fixture,
            'MODEL3D_BLENDER_VERIFY', 'Exported asset fixture provenance changed.')
    nodes = document['nodes']
    by_id = geometry.by_id()
    require(len(nodes) == len(by_id) and {n.get('name') for n in nodes} == set(by_id)
            and all('mesh' in n and type(n.get('extras', {}).get('hatchFixture')) is bool
                    and n['extras']['hatchFixture'] == fixture for n in nodes),
            'MODEL3D_BLENDER_VERIFY', 'Exported node identity or fixture provenance changed.')
    # The rig reader counts a mesh once even if a viewer hides or instances it.
    for node in nodes:
        extensions = node.get('extensions', {})
        require(isinstance(extensions, dict), 'MODEL3D_BLENDER_VERIFY',
                'Expected a node extension object.', asset=node['name'])
        require('EXT_mesh_gpu_instancing' not in extensions, 'MODEL3D_BLENDER_VERIFY',
                'Named parts cannot use GPU instancing.', asset=node['name'])
        visibility = extensions.get('KHR_node_visibility', {})
        require(isinstance(visibility, dict) and visibility.get('visible', True) is True,
                'MODEL3D_BLENDER_VERIFY', 'Named parts must remain visible.', asset=node['name'])
    # Rest faces alone cannot reveal animation, skinning or morph deformation.
    require('animations' not in document and 'skins' not in document
            and all('skin' not in node for node in nodes)
            and all(not attribute.startswith(('JOINTS_', 'WEIGHTS_'))
                    for mesh in document['meshes'] for primitive in mesh['primitives']
                    for attribute in primitive['attributes']),
            'MODEL3D_BLENDER_VERIFY', 'Static exports cannot contain animations or skinning data.')
    require(all('weights' not in node for node in nodes)
            and all('weights' not in mesh and all('targets' not in primitive for primitive in mesh['primitives'])
                    for mesh in document['meshes']),
            'MODEL3D_BLENDER_VERIFY', 'Static exports cannot contain morph targets or weights.')
    imported = load_character_model(path)
    require(imported.report['fixture'] is fixture, 'MODEL3D_BLENDER_VERIFY',
            'The independent reader found different fixture provenance.')
    decoded = imported.geometry
    require(set(decoded.by_id()) == set(by_id), 'MODEL3D_BLENDER_VERIFY', 'Reopened mesh IDs changed.')
    # _profile guarantees unique expected names, including any copy for the edit.
    # Blender may reorder slots, but all users of a slot must share one index.
    material_indices = {}
    rgb_by_part = {}
    for actual in decoded.meshes:
        source = by_id[actual.id]
        require(_all_vertices_referenced(actual), 'MODEL3D_BLENDER_VERIFY',
                'Exported part contains unused vertices.', asset=source.id)
        positions = np.asarray(source.positions, dtype=np.float32)
        if source.id == part:
            positions = positions + delta
        require(actual.name == (source.name or source.id) and actual.region == source.region
                and nodes[actual.source_node]['name'] == source.id
                and _faces(positions, source.triangles) == _faces(actual.positions, actual.triangles),
                'MODEL3D_BLENDER_VERIFY', 'Exported part identity or oriented triangles changed.', asset=source.id)
        old = geometry.materials[source.material]
        expected = old.get('pbrMetallicRoughness', {})
        # Follow the raw primitive binding: factor/name equality alone does not
        # establish appearance when vertex colors, textures, sidedness or
        # shader extensions are present.
        primitives = document['meshes'][nodes[actual.source_node]['mesh']]['primitives']
        materials = document.get('materials', [])
        index = primitives[0].get('material') if len(primitives) == 1 else None
        require(type(index) is int and 0 <= index < len(materials),
                'MODEL3D_BLENDER_VERIFY', 'Exported part material binding changed.', asset=source.id)
        require('COLOR_0' not in primitives[0]['attributes'], 'MODEL3D_BLENDER_VERIFY',
                'Exported part uses vertex colors outside the supported material profile.', asset=source.id)
        actual_mat = materials[index]
        pbr = actual_mat.get('pbrMetallicRoughness', {})
        require(not set(actual_mat) - {'name', 'pbrMetallicRoughness', 'alphaMode', 'alphaCutoff',
                                       'doubleSided', 'emissiveFactor', 'extensions', 'extras'}
                and not set(pbr) - {'baseColorFactor', 'metallicFactor', 'roughnessFactor', 'extras'}
                and actual_mat.get('alphaMode', 'OPAQUE') == 'OPAQUE'
                and actual_mat.get('doubleSided', False) is False
                and actual_mat.get('emissiveFactor', [0, 0, 0]) == [0, 0, 0]
                and not actual_mat.get('extensions'),
                'MODEL3D_BLENDER_VERIFY', 'Exported part material exceeds the supported opaque, untextured profile.',
                asset=source.id)
        expected_color = color if source.id == part else expected.get('baseColorFactor', [1]*4)
        expected_name = material_name if source.id == part else old['name']
        require(material_indices.setdefault(expected_name, index) == index,
                'MODEL3D_BLENDER_VERIFY', 'Exported material sharing changed.', asset=source.id)
        actual_color = pbr.get('baseColorFactor', [1]*4)
        require(actual_mat.get('name') == expected_name
                and np.allclose(actual_color, expected_color, rtol=0, atol=1e-6)
                and all(abs(pbr.get(k, 1) - expected.get(k, 1)) <= 1e-6 for k in ('roughnessFactor', 'metallicFactor')),
                'MODEL3D_BLENDER_VERIFY', 'Exported part material differs from the expected edit.', asset=source.id)
        rgb_by_part[source.id] = actual_color[:3]
    return rgb_by_part


def roundtrip_named_part(geometry, destination, *, part, offset_m, base_color, fixture, executable=None, timeout=120):
    """Edit one mesh's vertices in canonical meters and its opaque linear RGBA.

    The destination must be new, inside an existing caller-controlled directory.
    Only this invocation's locally generated GLB and blend files enter Blender.
    """
    require(type(fixture) is bool and type(timeout) is int and 1 <= timeout <= 300,
            'MODEL3D_BLENDER_PROFILE', 'Specify fixture provenance and a 1-300 second per-process timeout.')
    delta = _vector(offset_m, 3, -10000, 10000)
    color = _vector(base_color, 4, 0, 1)
    require(base_color[3] == 1, 'MODEL3D_BLENDER_EDIT', 'The requested base color must be opaque.')
    shared, material_name, source_positions = _profile(geometry, part, delta, color)
    destination = Path(destination)
    require('\0' not in str(destination), 'MODEL3D_EXPORT_PATH',
            'Named-part export destination cannot contain a NUL byte.')
    try:
        destination = destination.absolute()
        destination = destination.parent.resolve(strict=True) / destination.name
        require(not destination.exists() and not destination.is_symlink(), 'MODEL3D_EXPORT_EXISTS',
                'Named-part export requires a new destination.')
        staging = tempfile.TemporaryDirectory(prefix='.model3d-blender-', dir=destination.parent)
    except (OSError, RuntimeError) as error:
        # Path.resolve raises RuntimeError for symlink loops before Python 3.13.
        raise RigError('MODEL3D_EXPORT_PATH', 'Named-part export needs a writable existing parent directory.',
                       observed=dict(errno=getattr(error, 'errno', None), error=type(error).__name__)) from None
    with staging as directory:
        stage = Path(directory)
        out = stage / 'payload'
        out.mkdir()
        source = out / 'source.glb'
        original = out / 'source.blend'
        before = out / 'reopened-source.glb'
        edited = out / 'edited.blend'
        after = out / 'edited.glb'
        meshes = [_source_mesh(mesh, source_positions[mesh.id]) for mesh in geometry.meshes]
        # Leave normals absent when a vertex has no unique area-weighted direction.
        builder = build_static_gltf(replace(geometry, meshes=meshes), generate_normals=False)
        builder.json['asset']['extras'] = dict(hatchSource=dict(fixture=fixture))
        builder.write(source)
        edit = dict(part=part, offset=delta.tolist(), color=color.tolist(), copy_material=shared, material_name=material_name)
        jobs = [dict(mode='model3d-create', input=str(source), output=str(original), fixture=fixture),
                dict(mode='model3d-edit', input=str(original), output=str(edited), export=str(before), **edit),
                dict(mode='model3d-export', input=str(edited), export=str(after))]
        versions = []
        hashes = {source.name: sha256(source)}
        for job in jobs:
            result = _run(dict(job, report=str(stage / (job['mode'] + '.json'))), executable=executable, timeout=timeout)
            versions.append(result['blender_version'])
            for key in ('output', 'export'):
                if key in job:
                    artifact = Path(job[key])
                    if key == 'export':
                        _record_fixture(artifact, fixture)
                    hashes[artifact.name] = sha256(artifact)
        require(len(set(versions)) == 1, 'MODEL3D_BLENDER_VERIFY', 'Blender version changed during the roundtrip.')
        before_rgb = _verify(before, geometry, None, delta, color, material_name, fixture)
        after_rgb = _verify(after, geometry, part, delta, color, material_name, fixture)
        # The two tolerance intervals can overlap after Blender rounds the source.
        require(before_rgb[part] != after_rgb[part], 'MODEL3D_BLENDER_VERIFY',
                'The target material RGB did not change between reopened exports.', asset=part)
        require(all(sha256(out / name) == digest for name, digest in hashes.items()),
                'MODEL3D_BLENDER_VERIFY', 'An earlier artifact changed during a later authoring stage.')
        receipt = dict(schema_version=1, blender_version=versions[0], fixture=fixture, edit=edit,
                       verified_parts=[m.id for m in geometry.meshes], triangles_per_export=geometry.triangle_count,
                       files=hashes)
        atomic_json(out / 'receipt.json', receipt)
        try:
            _rename_no_replace(out, destination)
        except FileExistsError:
            raise RigError('MODEL3D_EXPORT_EXISTS', 'Named-part export requires a new destination.') from None
        except OSError as error:
            # e.g. a filesystem without exclusive rename; nothing was published.
            raise RigError('MODEL3D_EXPORT_PUBLISH', 'Named-part export could not be published without replacement.',
                           observed=dict(errno=error.errno, error=type(error).__name__)) from None
        return receipt
