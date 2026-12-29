"""Typed geometry/skin data and deterministic, non-pickle binary storage."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import sys
from pathlib import Path
import stat
from typing import Any
import zipfile
import numpy as np

from rig_mesh_precision import preserves_face_winding
from rig_contracts import COORDINATES, DEFAULT_LIMITS, merge_limits, valid_import_scale, validate_contract
from rig_errors import (atomic_bytes, decode_json, finite_json, object_hash, require,
                        safe_path, sha256, normalize_root)
from rig_load_limits import bundle_admission


@dataclass
class Mesh:
    id: str
    positions: np.ndarray
    triangles: np.ndarray
    material: int = 0
    attributes: dict[str, np.ndarray] = field(default_factory=dict)
    morphs: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    name: str = ''
    region: str = ''
    source_node: int = -1
    morph_defaults: dict[str, float] = field(default_factory=dict)
    # Test material. Copies and combined geometry keep it, so exports can write it.
    fixture: bool = False


@dataclass
class TextureImage:
    name: str
    mime_type: str
    data: bytes


@dataclass
class Geometry:
    meshes: list[Mesh]
    materials: list[dict] = field(default_factory=list)
    images: list[TextureImage] = field(default_factory=list)
    textures: list[dict] = field(default_factory=list)
    samplers: list[dict] = field(default_factory=list)
    extensions_used: list[str] = field(default_factory=list)

    @property
    def vertex_count(self) -> int:
        return sum(len(mesh.positions) for mesh in self.meshes)

    @property
    def triangle_count(self) -> int:
        return sum(len(mesh.triangles) for mesh in self.meshes)

    def by_id(self) -> dict[str, Mesh]:
        return {mesh.id: mesh for mesh in self.meshes}

    @property
    def fixture(self) -> bool:
        """One marked mesh marks the whole, because a file has one mark."""
        return any(mesh.fixture for mesh in self.meshes)

    def mark_fixture(self) -> None:
        for mesh in self.meshes:
            mesh.fixture = True


@dataclass
class SkinWeights:
    mesh: str
    joints: list[str]
    indices: np.ndarray
    weights: np.ndarray
    inverse_bind: np.ndarray
    locked: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    method: str = 'distance'
    fallback_reason: str | None = None


@dataclass
class RigAsset:
    manifest: dict
    geometry: Geometry
    weights: dict[str, SkinWeights] = field(default_factory=dict)
    clips: dict[str, dict] = field(default_factory=dict)
    root: Path | None = None
    # Runtime admission data is deliberately outside the signed source manifest.
    resource_usage: dict | None = None

    @property
    def skeleton(self) -> dict:
        require(self.manifest.get('skeleton') is not None, 'RIG_NO_SKELETON',
                'Generate or import a skeleton before this operation.')
        return self.manifest['skeleton']


# Texture fields in the material extensions already supported by rig_gltf.
# Only declared texture slots are traversed: arbitrary extras are not bindings.
_MATERIAL_TEXTURE_SLOTS = {
    'KHR_materials_clearcoat': ('clearcoatTexture', 'clearcoatRoughnessTexture', 'clearcoatNormalTexture'),
    'KHR_materials_iridescence': ('iridescenceTexture', 'iridescenceThicknessTexture'),
    'KHR_materials_sheen': ('sheenColorTexture', 'sheenRoughnessTexture'),
    'KHR_materials_specular': ('specularTexture', 'specularColorTexture'),
    'KHR_materials_transmission': ('transmissionTexture',),
    'KHR_materials_volume': ('thicknessTexture',),
    'KHR_materials_anisotropy': ('anisotropyTexture',),
}


def retained_extension_groups(materials, textures, samplers):
    """Yield extension dictionaries at retained material-resource locations."""
    from rig_gltf import MATERIAL_EXTENSIONS

    def group(item):
        extensions = item.get('extensions', {})
        require(isinstance(extensions, dict), 'RIG_MATERIAL', 'Extensions must be an object.')
        return extensions

    for category, resources in (('textures', textures), ('samplers', samplers)):
        for resource in resources:
            yield category, group(resource)
    for material in materials:
        declared = group(material)
        yield 'materials', declared
        pbr = material.get('pbrMetallicRoughness', {})
        yield 'pbrMetallicRoughness', group(pbr)
        containers = [(material, ('normalTexture', 'occlusionTexture', 'emissiveTexture')),
                      (pbr, ('baseColorTexture', 'metallicRoughnessTexture'))]
        # Only known extension schemas define additional material containers.
        # An unknown outer extension already marks the receipt partial.
        for name, payload in declared.items():
            if name in MATERIAL_EXTENSIONS and name != 'KHR_texture_transform':
                yield 'material_extensions', group(payload)
                containers.append((payload, _MATERIAL_TEXTURE_SLOTS.get(name, ())))
        for container, slots in containers:
            for slot in slots:
                if slot in container:
                    binding = group(container[slot])
                    yield 'texture_bindings', binding
                    if 'KHR_texture_transform' in binding:
                        yield 'texture_transforms', group(binding['KHR_texture_transform'])


def _material_number(value, label: str, *, minimum=None, maximum=None) -> None:
    # Compare ints before isfinite (which converts to float) so even malicious
    # huge native integers fail with a domain diagnostic rather than OverflowError.
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and -sys.float_info.max <= value <= sys.float_info.max
            and math.isfinite(value)
            and (minimum is None or value >= minimum)
            and (maximum is None or value <= maximum),
            'RIG_MATERIAL', 'Material numeric parameter is invalid.', asset=label)


def _material_index(value, size: int, label: str, *, code='RIG_TEXTURE_REFERENCE') -> int:
    # Keep the existing native glTF _index profile: actual ints, never bools.
    require(type(value) is int and 0 <= value < size,
            code, 'Material/texture reference index is invalid.', asset=label)
    return value


def _texcoord_index(value, label: str) -> int:
    require(type(value) is int and value >= 0, 'RIG_TEXTURE_REFERENCE',
            'Texture coordinate set must be a nonnegative integer.', asset=label)
    return value


def _material_vector(value, width: int, label: str, *, minimum=None, maximum=None) -> None:
    require(isinstance(value, (list, tuple)) and len(value) == width,
            'RIG_MATERIAL', 'Material vector has an invalid shape.', asset=label)
    for item in value:
        _material_number(item, label, minimum=minimum, maximum=maximum)


def _texture_binding(info, geometry: Geometry, label: str, *, normal=False, occlusion=False) -> int:
    require(isinstance(info, dict), 'RIG_TEXTURE_REFERENCE', 'Texture information must be an object.', asset=label)
    _material_index(info.get('index'), len(geometry.textures), label)
    # A coordinate-set index need not refer to a globally declared resource;
    # its actual availability is checked on every assigned primitive below.
    coord = info.get('texCoord', 0)
    coord = _texcoord_index(coord, label + ':texCoord')
    extensions = info.get('extensions', {})
    require(isinstance(extensions, dict), 'RIG_MATERIAL', 'Texture extensions must be an object.', asset=label)
    if 'KHR_texture_transform' in extensions:
        transform = extensions['KHR_texture_transform']
        require(isinstance(transform, dict), 'RIG_MATERIAL', 'Texture transform must be an object.', asset=label)
        for field in ('offset', 'scale'):
            if field in transform:
                _material_vector(transform[field], 2, label + ':' + field)
        if 'rotation' in transform:
            _material_number(transform['rotation'], label + ':rotation')
        if 'texCoord' in transform:
            coord = _texcoord_index(transform['texCoord'], label + ':transform.texCoord')
    if normal and 'scale' in info:
        # glTF normal scale is finite, not restricted to [0,1] or nonnegative.
        _material_number(info['scale'], label + ':scale')
    if occlusion and 'strength' in info:
        _material_number(info['strength'], label + ':strength', minimum=0, maximum=1)
    return coord


def _validate_materials(geometry: Geometry) -> list[set[int]]:
    """Validate portable core bindings without changing source material dictionaries."""
    require(isinstance(geometry.materials, list) and isinstance(geometry.textures, list)
            and isinstance(geometry.samplers, list), 'RIG_MATERIAL', 'Material resources must be arrays.')
    finite_json(geometry.materials)
    finite_json(geometry.textures)
    finite_json(geometry.samplers)
    for index, sampler in enumerate(geometry.samplers):
        require(isinstance(sampler, dict), 'RIG_TEXTURE_SAMPLER', 'Texture sampler must be an object.')
        for key, allowed in (('magFilter', (9728, 9729)),
                             ('minFilter', (9728, 9729, 9984, 9985, 9986, 9987)),
                             ('wrapS', (33071, 33648, 10497)), ('wrapT', (33071, 33648, 10497))):
            if key in sampler:
                value = sampler[key]
                require(type(value) is int and value in allowed, 'RIG_TEXTURE_SAMPLER', 'Unsupported texture sampler parameter.',
                        asset=str(index) + ':' + key)
    for index, texture in enumerate(geometry.textures):
        require(isinstance(texture, dict), 'RIG_TEXTURE_REFERENCE', 'Texture must be an object.')
        _material_index(texture.get('source'), len(geometry.images), str(index) + ':source')
        if 'sampler' in texture:
            _material_index(texture['sampler'], len(geometry.samplers), str(index) + ':sampler')
    bindings = []
    for index, material in enumerate(geometry.materials):
        label = 'material-' + str(index)
        require(isinstance(material, dict), 'RIG_MATERIAL', 'Material must be an object.', asset=label)
        pbr = material.get('pbrMetallicRoughness', {})
        require(isinstance(pbr, dict), 'RIG_MATERIAL', 'PBR parameters must be an object.', asset=label)
        if 'baseColorFactor' in pbr:
            _material_vector(pbr['baseColorFactor'], 4, label + ':baseColorFactor', minimum=0, maximum=1)
        for key in ('metallicFactor', 'roughnessFactor'):
            if key in pbr:
                _material_number(pbr[key], label + ':' + key, minimum=0, maximum=1)
        if 'emissiveFactor' in material:
            _material_vector(material['emissiveFactor'], 3, label + ':emissiveFactor', minimum=0, maximum=1)
        if 'alphaCutoff' in material:
            _material_number(material['alphaCutoff'], label + ':alphaCutoff', minimum=0)
        if 'alphaMode' in material:
            require(material['alphaMode'] in ('OPAQUE', 'MASK', 'BLEND'),
                    'RIG_MATERIAL', 'Unsupported alpha mode.', asset=label)
        if 'doubleSided' in material:
            require(type(material['doubleSided']) is bool, 'RIG_MATERIAL', 'doubleSided must be boolean.', asset=label)
        coords = set()
        for key in ('baseColorTexture', 'metallicRoughnessTexture'):
            if key in pbr:
                coords.add(_texture_binding(pbr[key], geometry, label + ':' + key))
        for key in ('normalTexture', 'occlusionTexture', 'emissiveTexture'):
            if key in material:
                coords.add(_texture_binding(material[key], geometry, label + ':' + key,
                                            normal=key == 'normalTexture', occlusion=key == 'occlusionTexture'))
        extensions = material.get('extensions', {})
        require(isinstance(extensions, dict), 'RIG_MATERIAL', 'Material extensions must be an object.', asset=label)
        for name, fields in _MATERIAL_TEXTURE_SLOTS.items():
            if name not in extensions:
                continue
            extension = extensions[name]
            require(isinstance(extension, dict), 'RIG_MATERIAL', 'Material extension must be an object.', asset=name)
            for key in fields:
                if key in extension:
                    coords.add(_texture_binding(extension[key], geometry, label + ':' + name + ':' + key,
                                                normal=key == 'clearcoatNormalTexture'))
        bindings.append(coords)
    return bindings


def validate_geometry(geometry: Geometry, limits: dict | None = None) -> None:
    limits = merge_limits(limits)
    require(bool(geometry.meshes) and len(geometry.meshes) <= 4096, 'RIG_GEOMETRY', 'Expected 1–4096 mesh primitives.')
    require(geometry.vertex_count <= limits['vertices'], 'RIG_LIMIT_VERTICES', 'Vertex budget exceeded.',
            expected=limits['vertices'], observed=geometry.vertex_count)
    require(geometry.triangle_count <= limits['triangles'], 'RIG_LIMIT_TRIANGLES', 'Triangle budget exceeded.')
    require(len(geometry.by_id()) == len(geometry.meshes), 'RIG_DUPLICATE_MESH', 'Mesh IDs must be unique.')
    bindings = _validate_materials(geometry)
    allocation = 0
    for mesh in geometry.meshes:
        require(type(mesh.fixture) is bool, 'RIG_FIXTURE', 'The test fixture mark must be true or false.', asset=mesh.id)
        v, f = np.asarray(mesh.positions), np.asarray(mesh.triangles)
        require(v.ndim == 2 and v.shape[1] == 3 and len(v) > 0 and np.isfinite(v).all(),
                'RIG_VERTICES', 'Mesh positions must be nonempty finite Nx3 arrays.', asset=mesh.id)
        require(f.ndim == 2 and f.shape[1] == 3 and len(f) > 0 and f.dtype.kind in 'iu'
                and f.min() >= 0 and f.max() < len(v), 'RIG_TRIANGLES', 'Triangle indices are invalid.', asset=mesh.id)
        require('TEXCOORD_1' not in mesh.attributes or 'TEXCOORD_0' in mesh.attributes,
                'RIG_ATTRIBUTE', f'Mesh {mesh.id} has TEXCOORD_1 but is missing TEXCOORD_0.', asset=mesh.id)
        material = _material_index(mesh.material, len(geometry.materials), mesh.id, code='RIG_MATERIAL')
        for coord in bindings[material]:
            require(coord in (0, 1) and 'TEXCOORD_' + str(coord) in mesh.attributes, 'RIG_TEXTURE_UV',
                    'Assigned material requires a missing texture coordinate set.', asset=mesh.id)
        require(len(mesh.morphs) <= limits['morphs'], 'RIG_LIMIT_MORPHS', 'Morph target budget exceeded.')
        require(set(mesh.morph_defaults) <= set(mesh.morphs) and all(np.isfinite(v) and -2 <= v <= 2 for v in mesh.morph_defaults.values()),
                'RIG_MORPH_RANGE', 'Default morph weights must reference targets within [-2, 2].')
        for name, values in mesh.attributes.items():
            width = 3 if name == 'NORMAL' else 4 if name in ('TANGENT', 'COLOR_0') else 2
            require(name in ('NORMAL', 'TANGENT', 'COLOR_0', 'TEXCOORD_0', 'TEXCOORD_1'),
                    'RIG_ATTRIBUTE', 'Unsupported native attribute: ' + name)
            require(values.shape == (len(v), width) and np.isfinite(values).all(),
                    'RIG_ATTRIBUTE', 'Invalid vertex attribute array.', asset=mesh.id + ':' + name)
            if name == 'COLOR_0':
                require(np.all((values >= 0) & (values <= 1)), 'RIG_COLOR_RANGE',
                        'Vertex color components must be in [0, 1].', asset=mesh.id)
            allocation += values.nbytes
        for name, targets in mesh.morphs.items():
            require('POSITION' in targets, 'RIG_MORPH', 'Each native morph needs position deltas.', asset=name)
            for semantic, values in targets.items():
                require(semantic in ('POSITION', 'NORMAL', 'TANGENT') and values.shape == v.shape
                        and np.isfinite(values).all(), 'RIG_MORPH_TOPOLOGY',
                        'Morph deltas must match the original vertex topology.', asset=name)
                allocation += values.nbytes
        allocation += v.nbytes + f.nbytes
    require(all(i.mime_type in ('image/png', 'image/jpeg') for i in geometry.images),
            'RIG_TEXTURE_FORMAT', 'Use PNG or JPEG textures for the portable core profile.')
    allocation += sum(len(i.data) for i in geometry.images)
    require(allocation * 4 <= limits['memory_bytes'], 'RIG_LIMIT_MEMORY',
            'Estimated geometry processing allocation exceeds the memory budget.', observed=allocation * 4)


def _binary_bundle(metadata: dict, arrays: dict[str, np.ndarray]) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        payloads = {'metadata.json': json.dumps(metadata, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()}
        for key, array in arrays.items():
            data = io.BytesIO()
            np.lib.format.write_array(data, np.asarray(array), allow_pickle=False)
            payloads[key + '.npy'] = data.getvalue()
        for name, payload in sorted(payloads.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, payload)
    return stream.getvalue()


def _materialize_array(payload, shape, dtype, offset, fortran):
    return np.frombuffer(payload, dtype=dtype, offset=offset).reshape(shape, order='F' if fortran else 'C').copy()


def _read_bundle(path: Path, limits: dict, budget=None, kind=None, expected_hash=None, descriptor=None,
                 max_total_morph_targets=None) -> tuple[dict, dict]:
    from rig_load_limits import LoadBudget, scan_bundle, read_bundle_member
    budget = budget if budget is not None else LoadBudget(limits)
    metadata, headers, snapshot = scan_bundle(path, limits, budget, expected_hash, kind)
    _check_load_headers(metadata, headers, limits, kind, descriptor, max_total_morph_targets)
    arrays = {}
    try:
        with zipfile.ZipFile(io.BytesIO(snapshot)) as archive:
            for name, (shape, dtype, offset, fortran) in headers.items():
                # The verified header and byte payload are from the same immutable
                # archive snapshot. No NumPy allocator consumes untrusted headers.
                payload = read_bundle_member(archive, archive.getinfo(name + '.npy'))
                arrays[name] = _materialize_array(payload, shape, dtype, offset, fortran)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile, RuntimeError) + (
            (zipfile.zlib.error,) if zipfile.zlib is not None else ()) as exc:
        from rig_errors import RigError
        raise RigError('RIG_BINARY', 'Invalid native array data: ' + str(exc), asset=path.name) from exc
    return metadata, arrays


def _store(root: Path, folder: str, payload: bytes, stage_blob=None) -> dict:
    digest = hashlib.sha256(payload).hexdigest()
    name = folder + '/' + digest + '.npz'
    target = safe_path(root, name)
    if target.exists():
        require(sha256(target) == digest, 'RIG_HASH', 'Content-addressed data was modified.', asset=name)
    elif stage_blob is not None:
        stage_blob(name, payload)
    else:
        atomic_bytes(target, payload)
    return dict(path=name, sha256=digest)


def _native_positions(mesh: Mesh, triangles: np.ndarray) -> np.ndarray:
    positions = np.asarray(mesh.positions)
    kind, width = positions.dtype.kind, positions.dtype.itemsize
    require(kind in 'fiub', 'RIG_GEOMETRY_PRECISION',
            'Native positions must be real numbers.', asset=mesh.id)
    with np.errstate(over='ignore', under='ignore'):
        stored = positions.astype('<f8', copy=False)
    if kind == 'f' and (width <= 8 or np.array_equal(positions, stored)):
        return stored
    # Mixed integer/float equality can round the source before comparing.
    if kind in 'iub' and (width < 8 or -2**53 <= int(positions.min()) <= int(positions.max()) <= 2**53):
        return stored
    require(np.isfinite(stored).all(), 'RIG_GEOMETRY_PRECISION',
            'Native float64 storage cannot represent finite positions.', asset=mesh.id)
    require(preserves_face_winding(positions, triangles, stored, triangles),
            'RIG_GEOMETRY_PRECISION',
            'Native float64 storage would collapse a face or change its winding.', asset=mesh.id)
    return stored


def _portable_vertex_data(values: np.ndarray, asset: str) -> np.ndarray:
    if values.dtype.kind in 'fiu' and values.dtype.itemsize <= 8:
        return values
    require(values.dtype.kind == 'f', 'RIG_GEOMETRY_PRECISION',
            'Native vertex data must use a portable numeric dtype.', asset=asset)
    with np.errstate(over='ignore', under='ignore'):
        stored = values.astype('<f8')
    require(np.array_equal(values, stored), 'RIG_GEOMETRY_PRECISION',
            'Native float64 storage cannot preserve the vertex data exactly.', asset=asset)
    return stored


def save_geometry(root: Path, geometry: Geometry, limits=None, *, stage_blob=None) -> dict:
    """Store portable geometry, raising RIG_GEOMETRY_PRECISION for unsafe narrowing."""
    validate_geometry(geometry, limits)
    arrays, meshes = {}, []
    for i, mesh in enumerate(geometry.meshes):
        prefix = f'm{i}'
        triangles = np.asarray(mesh.triangles)
        arrays[prefix + '.positions'] = _native_positions(mesh, triangles)
        arrays[prefix + '.triangles'] = triangles.astype('<u4', copy=False)
        attributes, morphs = {}, {}
        for key, values in mesh.attributes.items():
            name = prefix + '.' + key
            arrays[name] = _portable_vertex_data(values, mesh.id + ':' + key)
            attributes[key] = name
        for j, (key, values) in enumerate(mesh.morphs.items()):
            morphs[key] = {}
            for semantic, data in values.items():
                name = f'{prefix}.morph{j}.{semantic}'
                arrays[name] = _portable_vertex_data(data, mesh.id + ':' + key + ':' + semantic)
                morphs[key][semantic] = name
        meshes.append(dict(id=mesh.id, name=mesh.name, region=mesh.region, source_node=mesh.source_node,
                           material=mesh.material, positions=prefix+'.positions', triangles=prefix+'.triangles',
                           attributes=attributes, morphs=morphs, morph_defaults=mesh.morph_defaults))
        if mesh.fixture:
            meshes[-1]['fixture'] = True
    images = []
    for i, image in enumerate(geometry.images):
        name = f'image{i}'; arrays[name] = np.frombuffer(image.data, dtype='u1')
        images.append(dict(name=image.name, mime_type=image.mime_type, data=name))
    metadata = dict(schema_version=1, meshes=meshes, materials=geometry.materials, images=images,
                    textures=geometry.textures, samplers=geometry.samplers, extensions_used=geometry.extensions_used)
    data = _store(Path(root), 'geometry', _binary_bundle(metadata, arrays), stage_blob)
    return dict(schema_version=1, version='1.0.0', data=data,
                meshes=[m.id for m in geometry.meshes], vertices=geometry.vertex_count, triangles=geometry.triangle_count)


def load_geometry(root: Path, descriptor: dict, limits=None, *, budget=None, max_total_morph_targets=None) -> Geometry:
    limits = merge_limits(limits)
    path = safe_path(root, descriptor['data']['path'], exists=True)
    with bundle_admission(limits, budget) as admission:
        effective = dict(limits, memory_bytes=admission.limits['memory_bytes'],
                         archive_bytes=admission.limits['archive_bytes'],
                         archive_files=admission.limits['archive_files'],
                         dependency_bytes=admission.limits['dependency_bytes'])
        meta, arrays = _read_bundle(path, effective, admission, 'geometry', descriptor['data']['sha256'], descriptor,
                                    max_total_morph_targets)
        require(meta.get('schema_version') == 1, 'RIG_BINARY_VERSION', 'Unsupported geometry data version.')
        meshes = [Mesh(m['id'], arrays[m['positions']], arrays[m['triangles']], m['material'],
                       {k: arrays[v] for k, v in m['attributes'].items()},
                       {k: {s: arrays[v] for s, v in fields.items()} for k, fields in m['morphs'].items()},
                       m['name'], m['region'], m['source_node'], m.get('morph_defaults', {}),
                       m.get('fixture', False)) for m in meta['meshes']]
        # Distinct image metadata can legally share one native byte vector. Retain
        # one immutable byte copy per data key, not an unbudgeted copy per reference.
        encoded_images = {}
        for image in meta['images']:
            if image['data'] not in encoded_images:
                encoded_images[image['data']] = arrays[image['data']].tobytes()
        images = [TextureImage(i['name'], i['mime_type'], encoded_images[i['data']]) for i in meta['images']]
        value = Geometry(meshes, meta['materials'], images, meta['textures'], meta['samplers'], meta['extensions_used'])
        validate_geometry(value, effective)
        require(value.vertex_count == descriptor['vertices'] and value.triangle_count == descriptor['triangles']
                and [m.id for m in meshes] == descriptor['meshes'], 'RIG_GEOMETRY', 'Geometry inventory mismatch.')
        return value


def save_weights(root: Path, weights: SkinWeights, version='1.0.0', *, stage_blob=None) -> dict:
    metadata = dict(schema_version=1, mesh=weights.mesh, joints=weights.joints)
    arrays = dict(indices=np.asarray(weights.indices, dtype='<u2'), weights=np.asarray(weights.weights, dtype='<f8'),
                  inverse_bind=np.asarray(weights.inverse_bind, dtype='<f8'), locked=np.asarray(weights.locked, dtype='<u4'))
    return dict(schema_version=1, id=weights.mesh+'-skin', version=version, mesh=weights.mesh, joints=weights.joints,
                data=_store(Path(root), 'rig/weights', _binary_bundle(metadata, arrays), stage_blob), method=weights.method,
                locked_vertices=weights.locked.tolist(), fallback_reason=weights.fallback_reason)


def load_weights(root: Path, descriptor: dict, limits=None, *, budget=None) -> SkinWeights:
    limits = merge_limits(limits)
    path = safe_path(root, descriptor['data']['path'], exists=True)
    with bundle_admission(limits, budget) as admission:
        effective = dict(limits, memory_bytes=admission.limits['memory_bytes'],
                         archive_bytes=admission.limits['archive_bytes'],
                         archive_files=admission.limits['archive_files'],
                         dependency_bytes=admission.limits['dependency_bytes'])
        meta, arrays = _read_bundle(path, effective, admission, 'skin', descriptor['data']['sha256'], descriptor)
        require(meta == dict(schema_version=1, mesh=descriptor['mesh'], joints=descriptor['joints']),
                'RIG_SKIN', 'Skin metadata differs from the rig.')
        require(set(arrays) == {'indices', 'weights', 'inverse_bind', 'locked'}, 'RIG_SKIN', 'Skin arrays are incomplete.')
        require(arrays['locked'].tolist() == descriptor['locked_vertices'], 'RIG_SKIN',
                'Manual weight lock inventory differs.')
        return SkinWeights(meta['mesh'], meta['joints'], arrays['indices'], arrays['weights'], arrays['inverse_bind'],
                           arrays['locked'], descriptor['method'], descriptor['fallback_reason'])


def rig_signature(manifest: dict) -> str:
    """Review and computed reports bind the core without recursive self-hashes."""
    return object_hash({k: v for k, v in manifest.items() if k not in ('review', 'validation')})


def _check_load_headers(metadata, headers, limits, kind, descriptor, max_total_morph_targets=None):
    """Enforce structural counts from actual headers, before array allocation."""
    try:
        if kind == 'geometry':
            meshes = metadata['meshes']
            require(isinstance(meshes, list) and 0 < len(meshes) <= 4096,
                    'RIG_GEOMETRY', 'Expected 1–4096 native mesh primitives.')
            vertices = triangles = total_morph_targets = allocation = 0
            mesh_vertices = []

            def array_size(name):
                shape, dtype = headers[name][:2]
                return math.prod(shape) * dtype.itemsize

            for mesh in meshes:
                v = headers[mesh['positions']][0]
                t = headers[mesh['triangles']][0]
                require(len(v) == len(t) == 2 and v[1] == t[1] == 3,
                        'RIG_BINARY', 'Invalid native mesh array shapes.')
                vertices += v[0]
                mesh_vertices.append(v[0])
                triangles += t[0]
                allocation += array_size(mesh['positions']) + array_size(mesh['triangles'])
                allocation += sum(array_size(name) for name in mesh['attributes'].values())
                allocation += sum(array_size(name) for fields in mesh['morphs'].values() for name in fields.values())
                require(isinstance(mesh['morphs'], dict) and len(mesh['morphs']) <= limits['morphs'],
                        'RIG_LIMIT_MORPHS', 'Morph target count exceeds the load budget.')
                total_morph_targets += len(mesh['morphs'])
                require(max_total_morph_targets is None or total_morph_targets <= max_total_morph_targets,
                        'RIG_LIMIT_MORPHS', 'Aggregate morph targets exceed the caller budget.',
                        expected=max_total_morph_targets, observed=total_morph_targets)
            require(vertices <= limits['vertices'], 'RIG_LIMIT_VERTICES', 'Actual native vertex count exceeds the load budget.')
            require(triangles <= limits['triangles'], 'RIG_LIMIT_TRIANGLES', 'Actual native triangle count exceeds the load budget.')
            allocation += sum(array_size(image['data']) for image in metadata.get('images', []))
            require(allocation * 4 <= limits['memory_bytes'], 'RIG_LIMIT_MEMORY',
                    'Estimated geometry processing allocation exceeds the memory budget.',
                    expected=limits['memory_bytes'], observed=allocation * 4)
            return tuple(mesh_vertices), triangles
        elif kind == 'skin':
            require(len(metadata['joints']) <= limits['bones'], 'RIG_LIMIT_BONES', 'Native skin joint count exceeds the load budget.')
            for name in ('weights', 'indices'):
                shape = headers[name][0]
                require(len(shape) == 2 and shape[0] <= limits['vertices'] and shape[1] <= limits['influences'],
                        'RIG_LIMIT_INFLUENCES', 'Native skin array exceeds the load budget.')
            locked_shape, locked_dtype = headers['locked'][:2]
            require(len(locked_shape) == 1 and locked_dtype.kind in 'iu' and locked_shape[0] <= limits['vertices']
                    and (descriptor is None or locked_shape[0] == len(descriptor['locked_vertices'])),
                    'RIG_SKIN', 'Native locked-vertex header differs from its bounded descriptor.')
    except (KeyError, TypeError, IndexError) as exc:
        from rig_errors import RigError
        raise RigError('RIG_BINARY', 'Invalid native metadata/header inventory.') from exc


def _check_clip_load_limits(clip, limits, keyframes):
    require(clip['duration'] <= limits['duration'] and clip['fps'] <= limits['fps'],
            'RIG_LIMIT_ANIMATION', 'Clip timing exceeds the caller/manifest budget.')
    keyframes += sum(len(track['times']) for track in clip['tracks'])
    require(keyframes <= limits['keyframes'], 'RIG_LIMIT_KEYFRAMES',
            'Aggregate animation keys exceed the load budget.')
    return keyframes


def _preflight_load(root, manifest, limits, verify_source, *, max_total_morph_targets=None,
                    captured_manifest_bytes=None, inspect_admission=None, staged_files=None):
    from rig_load_limits import LoadBudget, scan_bundle, read_bundle_member

    def blob_path(name):
        if staged_files is not None and name in staged_files:
            return staged_files[name]
        return safe_path(root, name, exists=True)

    budget = LoadBudget(limits)
    budget.charge_json(root / 'rig.json', captured_size=captured_manifest_bytes)
    budget.json(safe_path(root, 'identity.json', exists=True),
                expected_hash=manifest['character']['identity_sha256'], hash_code='RIG_IDENTITY_CHANGED')
    if verify_source:
        for descriptor in manifest['source']['dependencies']:
            budget.file(safe_path(root, descriptor['path'], exists=True),
                        source=descriptor['path'] == manifest['source']['path'])
    if manifest['skeleton'] is not None:
        require(len(manifest['skeleton']['bones']) <= limits['bones'], 'RIG_LIMIT_BONES',
                'Skeleton exceeds the caller/manifest bone budget.')
    require(len(manifest['animations']) <= limits['clips'], 'RIG_LIMIT_CLIPS', 'Animation count exceeds the load budget.')
    inventory = {}
    for descriptor, kind in [(manifest['geometry'], 'geometry')] + [(d, 'skin') for d in manifest['skins']]:
        path = blob_path(descriptor['data']['path'])
        meta, headers, _ = scan_bundle(path, limits, budget, descriptor['data']['sha256'], kind)
        shape = _check_load_headers(meta, headers, limits, kind, descriptor, max_total_morph_targets)
        if inspect_admission is not None:
            if kind == 'geometry':
                mesh_vertices, triangles = shape
                inventory.update(mesh_vertices=mesh_vertices, triangles=triangles,
                                 materials=len(meta['materials']), images=len(meta['images']),
                                 textures=len(meta['textures']), samplers=len(meta['samplers']),
                                 extension_tokens=len(meta['extensions_used']) + sum(
                                     len(group) for _, group in retained_extension_groups(
                                         meta['materials'], meta['textures'], meta['samplers'])),
                                 mesh_channels=sum(len(mesh['attributes']) + sum(map(len, mesh['morphs'].values()))
                                                   for mesh in meta['meshes']))
            else:
                inventory['skin_joints'] = inventory.get('skin_joints', 0) + len(meta['joints'])
    keyframes = channels = 0
    for descriptor in manifest['animations']:
        clip = validate_contract(budget.json(blob_path(descriptor['path']),
                                 expected_hash=descriptor['sha256']), 'AnimationClip')
        keyframes = _check_clip_load_limits(clip, limits, keyframes)
        if inspect_admission is not None:
            channels += len(clip['tracks'])
    for descriptor in manifest['validation']:
        budget.file(safe_path(root, descriptor['path'], exists=True))
    for descriptor in manifest['review']['receipts']:
        receipt = validate_contract(budget.json(safe_path(root, descriptor['path'], exists=True),
                                          expected_hash=descriptor['sha256'], hash_code='RIG_EVIDENCE_CHANGED'), 'RigReviewReceipt')
        for evidence in receipt['evidence']:
            budget.file(safe_path(root, evidence['path'], exists=True))
    if inspect_admission is not None:
        inventory.update(clip_channels=channels)
        inspect_admission(budget.relative_paths(root), inventory, budget.report(), dict(limits))
    return budget.report()


def validate_rig_identity(root, manifest, budget):
    """Check the proposed or loaded manifest against the immutable source record."""
    require(budget.hash(safe_path(root, 'identity.json', exists=True)) == manifest['character']['identity_sha256'],
            'RIG_IDENTITY_CHANGED', 'Character identity bytes differ from the manifest.')
    identity = budget.json(safe_path(root, 'identity.json', exists=True),
                           expected_hash=manifest['character']['identity_sha256'], hash_code='RIG_IDENTITY_CHANGED')
    require(isinstance(identity, dict) and set(identity) == {
                'schema_version', 'id', 'source_sha256', 'fixture', 'origin',
                'attribution', 'coordinate_system', 'import_scale', 'approved_artwork'},
            'RIG_IDENTITY_SCHEMA', 'Identity must contain the complete versioned source record.')
    require(type(identity['schema_version']) is int and identity['schema_version'] == 1
            and isinstance(identity['id'], str) and isinstance(identity['source_sha256'], str)
            and isinstance(identity['origin'], str) and type(identity['fixture']) is bool
            and type(identity['approved_artwork']) is bool
            and isinstance(identity['attribution'], str) and 0 < len(identity['attribution']) <= 4096
            and identity['coordinate_system'] == COORDINATES
            # Older writers could persist True for unit scale. Its exact bytes remain hash-bound.
            and (identity['import_scale'] is True or valid_import_scale(identity['import_scale'])),
            'RIG_IDENTITY_SCHEMA', 'Identity fields do not match the supported source contract.')
    require(identity['id']==manifest['character']['id']==manifest['id'] and identity['fixture'] is manifest['source']['fixture']
            and identity['source_sha256']==manifest['source']['sha256'] and identity['origin']==manifest['source']['origin'],
            'RIG_IDENTITY_CHANGED','Source origin, fixture classification and character identity must match their immutable record.')


def validate_rig_fixture(manifest, geometry):
    require(manifest['source']['fixture'] or not geometry.fixture, 'RIG_FIXTURE',
            'Test fixture geometry needs a rig marked as a test fixture; import the combined model as a new rig.')


def load_rig(root: str | Path, verify_source: bool = True, *, limits: dict | None = None,
             expected_manifest_sha256: str | None = None,
             max_total_morph_targets: int | None = None, inspect_admission=None,
             inspect_paths=None) -> RigAsset:
    """Load using restrictive caller caps without modifying source/review identity.

    Aggregate admission precedes every NumPy allocation. Limits cover native input
    loading, not an OS memory sandbox or subsequent evaluation/render operations.
    An optional manifest pin checks the exact captured JSON bytes before decoding.
    A trusted inspection adapter may supply an admission callback to check the
    consumed relative paths and reserve its own work from header counts before
    materialization. The callback runs on the caller's immutable snapshot.
    inspect_paths receives consumed paths after validation without requesting
    admission statistics.
    """
    from rig_load_limits import LoadBudget, effective_limits
    if max_total_morph_targets is not None:
        require(type(max_total_morph_targets) in (int, float) and max_total_morph_targets >= 0
                and (type(max_total_morph_targets) is int or math.isfinite(max_total_morph_targets)
                     and max_total_morph_targets.is_integer()),
                'RIG_LIMITS', 'Aggregate morph cap must be a nonnegative integer.')
        max_total_morph_targets = int(max_total_morph_targets)
    root = normalize_root(root)
    preliminary = effective_limits(DEFAULT_LIMITS, limits)
    manifest_budget = LoadBudget(preliminary)
    manifest = validate_contract(manifest_budget.json(safe_path(root, 'rig.json', exists=True),
                                 expected_hash=expected_manifest_sha256), 'Rig')
    captured_manifest_bytes = manifest_budget.json_bytes
    limits = effective_limits(manifest['limits'], limits)
    _preflight_load(root, manifest, limits, verify_source, max_total_morph_targets=max_total_morph_targets,
                    captured_manifest_bytes=captured_manifest_bytes, inspect_admission=inspect_admission)
    budget = LoadBudget(limits)
    # Count the already parsed manifest in the live aggregate as well.
    budget.charge_json(root / 'rig.json', captured_size=captured_manifest_bytes)
    validate_rig_identity(root, manifest, budget)
    dependencies=manifest['source']['dependencies']
    require(len({d['path'] for d in dependencies})==len(dependencies),'RIG_SOURCE_INVENTORY','Source inventory repeats a path.')
    require(any(d['path']==manifest['source']['path'] and d['sha256']==manifest['source']['sha256'] for d in dependencies),
            'RIG_SOURCE_INVENTORY','Original model must be present in the source inventory.')
    require(len({d['mesh'] for d in manifest['skins']})==len(manifest['skins']) and
            len({d['id'] for d in manifest['animations']})==len(manifest['animations']),
            'RIG_ASSET_INVENTORY','Skin or animation descriptors repeat an identifier.')
    if verify_source:
        for descriptor in manifest['source']['dependencies']:
            path = safe_path(root, descriptor['path'], exists=True)
            budget.file(path, source=descriptor['path'] == manifest['source']['path'])
            require(budget.hash(path) == descriptor['sha256'], 'RIG_SOURCE_CHANGED',
                    'Original source changed; dependent rig evidence is stale.', asset=descriptor['path'])
    geometry = load_geometry(root, manifest['geometry'], limits, budget=budget,
                             max_total_morph_targets=max_total_morph_targets)
    validate_rig_fixture(manifest, geometry)
    if manifest['source']['fixture']:
        geometry.mark_fixture()
    weights = {d['mesh']: load_weights(root, d, limits, budget=budget) for d in manifest['skins']}
    clips = {}
    keyframes = 0
    for descriptor in manifest['animations']:
        path = safe_path(root, descriptor['path'], exists=True)
        clip = validate_contract(budget.json(path, expected_hash=descriptor['sha256']), 'AnimationClip')
        keyframes = _check_clip_load_limits(clip, limits, keyframes)
        require(clip['id'] == descriptor['id'] and clip['version'] == descriptor['version'],
                'RIG_ANIMATION', 'Animation identity/version mismatch.')
        clips[clip['id']] = clip
    for descriptor in manifest['review']['receipts']+manifest['validation']:
        budget.file(safe_path(root, descriptor['path'], exists=True))
        require(budget.hash(safe_path(root,descriptor['path'],exists=True))==descriptor['sha256'],
                'RIG_EVIDENCE_CHANGED','Referenced review or validation evidence was modified.')
    receipts = []
    for descriptor in manifest['review']['receipts']:
        receipt=validate_contract(budget.json(safe_path(root,descriptor['path'],exists=True),
                                              expected_hash=descriptor['sha256'], hash_code='RIG_EVIDENCE_CHANGED'),'RigReviewReceipt')
        receipts.append(receipt)
        for evidence in receipt['evidence']:
            budget.file(safe_path(root, evidence['path'], exists=True))
            require(budget.hash(safe_path(root,evidence['path'],exists=True))==evidence['sha256'],
                    'RIG_EVIDENCE_CHANGED','Evidence covered by a retained review was modified.')
    if manifest['review']['status']=='approved':
        from rig_validation import REVIEW_DIMENSIONS
        require(any(r.get('expected_sha256')==rig_signature(manifest) and r.get('reviewer_kind') in ('human','agent')
                    and set(r.get('dimensions',{}))==set(REVIEW_DIMENSIONS) and all(v['verdict']=='approved' for v in r['dimensions'].values()) for r in receipts),
                'RIG_REVIEW_MISSING','Approved status requires a matching real visual review receipt.')
    if inspect_paths is not None:
        inspect_paths(budget.relative_paths(root))
    return RigAsset(manifest, geometry, weights, clips, root, budget.report())
