"""Bounded offline predecode for static KHR_mesh_quantization triangle GLBs."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

from rig_contracts import DEFAULT_LIMITS, merge_limits
from rig_errors import MAX_JSON_BYTES, RigError, atomic_bytes, decode_json, require
from rig_gltf import read_gltf

_EXTENSION = 'KHR_mesh_quantization'


def _glb(raw: bytes) -> tuple[dict, bytes]:
    require(len(raw) >= 20, 'RIG_GLB_HEADER', 'GLB is truncated.')
    magic, version, length = struct.unpack_from('<4sII', raw)
    require(magic == b'glTF' and version == 2 and length == len(raw),
            'RIG_GLB_HEADER', 'Invalid GLB magic, version or length.')
    offset, json_data, binary, chunks = 12, None, None, 0
    while offset < len(raw):
        require(offset + 8 <= len(raw) and chunks < 64, 'RIG_GLB_CHUNK', 'Truncated or excessive GLB chunks.')
        size, kind = struct.unpack_from('<II', raw, offset)
        offset += 8
        require(size % 4 == 0 and offset + size <= len(raw), 'RIG_GLB_CHUNK', 'Invalid GLB chunk length.')
        payload = raw[offset:offset + size]
        offset += size
        chunks += 1
        if chunks == 1:
            require(kind == 0x4E4F534A, 'RIG_GLB_JSON', 'GLB must start with its JSON chunk.')
        if kind == 0x4E4F534A:
            require(json_data is None, 'RIG_GLB_JSON', 'GLB cannot repeat its JSON chunk.')
            json_data = payload
        elif kind == 0x004E4942:
            require(binary is None, 'RIG_GLB_BIN', 'GLB cannot repeat its BIN chunk.')
            binary = payload
    require(json_data is not None and binary is not None, 'RIG_GLB_BIN', 'A self-contained GLB needs JSON and BIN chunks.')
    try:
        document = decode_json(json_data)
    except RigError:
        raise
    except (UnicodeError, ValueError) as exc:
        raise RigError('RIG_GLB_JSON', 'Invalid GLB JSON.') from exc
    require(isinstance(document, dict) and document.get('asset', {}).get('version') == '2.0',
            'RIG_GLTF_VERSION', 'Only glTF 2.0 is supported.')
    return document, binary


def _pack(document: dict, binary: bytes) -> bytes:
    document['buffers'] = [dict(byteLength=len(binary))]
    j = json.dumps(document, separators=(',', ':'), allow_nan=False).encode('utf-8')
    j += b' ' * (-len(j) % 4)
    b = binary + b'\0' * (-len(binary) % 4)
    chunks = struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(b), 0x004E4942) + b
    return struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks


def _quantized(semantic: str, component: int, normalized: bool) -> bool:
    signed, unsigned = component in (5120, 5122), component in (5121, 5123)
    if semantic == 'POSITION':
        require(signed, 'RIG_GLTF_QUANTIZATION', 'Quantized POSITION requires signed byte or short components.')
        return True
    if semantic in ('NORMAL', 'TANGENT'):
        require(signed and normalized, 'RIG_GLTF_QUANTIZATION',
                f'Illegal quantized {semantic} component or normalization.')
        return True
    if semantic.startswith('TEXCOORD_'):
        require((signed or unsigned) and normalized, 'RIG_GLTF_QUANTIZATION',
                f'Illegal quantized {semantic} component or normalization.')
        return True
    return False


def predecode_quantization(source: str | Path, destination: str | Path, limits: dict | None = None) -> dict:
    """Write a separate float32 GLB and report the unchanged input digest."""
    limits = merge_limits(limits)
    source, destination = Path(source), Path(destination)
    require(source.suffix.lower() == '.glb' and destination.suffix.lower() == '.glb',
            'RIG_FORMAT', 'Expected source and destination .glb files.')
    require(source.is_file() and not source.is_symlink(), 'RIG_SOURCE', 'Model must be a regular local file.')
    require(source.stat().st_size <= limits['source_bytes'],
            'RIG_LIMIT_SOURCE', 'Encoded model exceeds the source byte limit.')
    source_bytes = source.read_bytes()
    digest = hashlib.sha256(source_bytes).hexdigest()
    json_doc, binary = _glb(source_bytes)
    require(_EXTENSION in json_doc.get('extensionsUsed', []) or _EXTENSION in json_doc.get('extensionsRequired', []),
            'RIG_GLTF_EXTENSION', 'Input does not declare KHR_mesh_quantization.')
    require(not json_doc.get('animations') and not json_doc.get('skins'),
            'RIG_GLTF_QUANTIZATION', 'Only static geometry without skins is supported.')
    buffers = json_doc.get('buffers', [])
    require(len(buffers) == 1 and 'uri' not in buffers[0],
            'RIG_GLTF_URI', 'Input must be a self-contained GLB with one embedded buffer.')
    declared = buffers[0].get('byteLength')
    require(type(declared) is int and 0 <= declared <= len(binary) and len(binary) - declared <= 3,
            'RIG_GLTF_BUFFER', 'GLB buffer length is invalid.')

    # Keep read_gltf's importer policy unchanged; only this isolated parser copy
    # omits the extension declaration while decoding the exact same accessors.
    parser_json = deepcopy(json_doc)
    parser_json['extensionsRequired'] = [x for x in parser_json.get('extensionsRequired', []) if x != _EXTENSION]
    parser_json['extensionsUsed'] = [x for x in parser_json.get('extensionsUsed', []) if x != _EXTENSION]
    with tempfile.TemporaryDirectory(prefix='rig-quant-') as temp:
        parse_path = Path(temp) / 'input.glb'
        parse_path.write_bytes(_pack(parser_json, binary[:declared]))
        doc = read_gltf(parse_path, limits)

    vertices = triangles = 0
    targets: dict[int, str] = {}
    accessors = json_doc.get('accessors', [])
    for mesh in json_doc.get('meshes', []):
        for primitive in mesh.get('primitives', []):
            require(primitive.get('mode', 4) == 4, 'RIG_GLTF_QUANTIZATION', 'Only triangle primitives are supported.')
            attrs = primitive.get('attributes', {})
            require('POSITION' in attrs, 'RIG_GLTF_ACCESSOR', 'Triangle primitive has no POSITION attribute.')
            position = accessors[attrs['POSITION']]
            count = position.get('count')
            require(type(count) is int and count > 0 and count <= limits['vertices'] - vertices,
                    'RIG_LIMIT_VERTICES', 'Declared vertex count exceeds the geometry limit.')
            vertices += count
            if 'indices' in primitive:
                icount = accessors[primitive['indices']].get('count')
                require(type(icount) is int and icount > 0 and icount % 3 == 0,
                        'RIG_GLTF_ACCESSOR', 'Triangle index count is invalid.')
                triangles += icount // 3
            else:
                require(count % 3 == 0, 'RIG_GLTF_ACCESSOR', 'Non-indexed triangle count is invalid.')
                triangles += count // 3
            require(triangles <= limits['triangles'], 'RIG_LIMIT_TRIANGLES', 'Declared triangle count exceeds the geometry limit.')
            for semantic, accessor_index in attrs.items():
                accessor = accessors[accessor_index]
                component, normalized = accessor.get('componentType'), accessor.get('normalized', False)
                if component in (5120, 5121, 5122, 5123) and _quantized(semantic, component, normalized):
                    targets[accessor_index] = semantic
            for target in primitive.get('targets', []):
                for semantic, accessor_index in target.items():
                    accessor = accessors[accessor_index]
                    component, normalized = accessor.get('componentType'), accessor.get('normalized', False)
                    if component in (5120, 5121, 5122, 5123) and _quantized(semantic, component, normalized):
                        targets[accessor_index] = semantic

    expansion = 0
    for accessor_index in targets:
        accessor = accessors[accessor_index]
        require('sparse' not in accessor, 'RIG_GLTF_SPARSE',
                'Quantized accessors with sparse overrides are not supported by predecode.')
        count = accessor.get('count')
        width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}.get(accessor.get('type'))
        require(type(count) is int and width is not None and count > 0 and count <= limits['vertices'],
                'RIG_LIMIT_ACCESSOR', 'Quantized accessor declaration exceeds the limit.')
        expansion += count * width * 4
        require(expansion <= limits['memory_bytes'] // 3,
                'RIG_LIMIT_ACCESSOR', 'Quantized accessor expansion exceeds the memory budget.')

    output_json, output_binary, decoded = deepcopy(json_doc), bytearray(binary[:declared]), 0
    for accessor_index, semantic in targets.items():
        accessor = output_json['accessors'][accessor_index]
        values = doc.accessor(accessor_index).astype(np.float32)
        while len(output_binary) % 4:
            output_binary.append(0)
        offset = len(output_binary)
        packed = values.astype('<f4', copy=False).tobytes()
        require(len(output_binary) + len(packed) <= limits['source_bytes'],
                'RIG_LIMIT_SOURCE', 'Expanded GLB exceeds the source byte limit.')
        output_binary.extend(packed)
        view_index = len(output_json.setdefault('bufferViews', []))
        output_json['bufferViews'].append(dict(buffer=0, byteOffset=offset, byteLength=len(packed), target=34962))
        accessor['bufferView'] = view_index
        accessor.pop('byteOffset', None)
        accessor['componentType'] = 5126
        accessor.pop('normalized', None)
        if semantic == 'POSITION' or 'min' in accessor:
            accessor['min'] = values.min(axis=0).tolist()
        if semantic == 'POSITION' or 'max' in accessor:
            accessor['max'] = values.max(axis=0).tolist()
        decoded += 1

    output_json['extensionsUsed'] = [x for x in output_json.get('extensionsUsed', []) if x != _EXTENSION]
    output_json['extensionsRequired'] = [x for x in output_json.get('extensionsRequired', []) if x != _EXTENSION]
    if not output_json['extensionsUsed']:
        output_json.pop('extensionsUsed', None)
    if not output_json['extensionsRequired']:
        output_json.pop('extensionsRequired', None)
    encoded_json_size = len(json.dumps(output_json, separators=(',', ':'), allow_nan=False).encode('utf-8'))
    require(encoded_json_size <= MAX_JSON_BYTES, 'RIG_LIMIT_JSON', 'Expanded GLB JSON exceeds the reader limit.')
    payload = _pack(output_json, bytes(output_binary))
    require(len(payload) <= limits['source_bytes'], 'RIG_LIMIT_SOURCE', 'Expanded GLB exceeds the source byte limit.')
    require(destination.absolute() != source.absolute(), 'RIG_SOURCE', 'Output must be separate from the input.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(destination, payload)
    return dict(original_sha256=digest, output_sha256=hashlib.sha256(payload).hexdigest(),
                decoded_accessors=decoded, vertices=vertices, triangles=triangles)
