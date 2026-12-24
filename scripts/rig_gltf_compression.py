"""Bounded admission and decoding for quantized or compressed glTF geometry.

``KHR_mesh_quantization`` is decoded here, in Python, to float32 accessors.
``KHR_draco_mesh_compression`` and ``EXT_meshopt_compression`` need a decoder the
caller has authorized: ``blender=<executable>`` (Draco only) or the
``HATCH_GLTF_TRANSFORM`` environment variable naming a glTF Transform CLI. An
executable that merely happens to be on PATH is never started. Declared sizes are
admitted from metadata and codec headers before any expansion, the decoder writes
into a private temporary directory, and source bytes are never modified.
"""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from rig_errors import RigError, require, sha256
from rig_gltf import COMPRESSION_CODECS, DTYPES, QUANTIZATION, WIDTHS, GltfDocument, _count, _index, scene_graph

DRACO = 'KHR_draco_mesh_compression'
MESHOPT = 'EXT_meshopt_compression'


def required_codecs(document: GltfDocument) -> set[str]:
    """Codecs without which this document's geometry cannot be read natively."""
    codecs = set(document.json.get('extensionsRequired', [])) & COMPRESSION_CODECS
    # The native importer refuses every extended primitive, so an optional Draco
    # stream needs the decoder too. Optional meshopt has plain fallback buffers.
    if any(DRACO in primitive.get('extensions', {}) for mesh in document.json.get('meshes', [])
           for primitive in mesh.get('primitives', [])):
        codecs.add(DRACO)
    return codecs


def _accessor(document, index, label):
    accessors = document.json.get('accessors', [])
    return accessors[_index(index, len(accessors), label)]


def _vertex_sites(primitive):
    """Yield every (container, semantic) that names a per-vertex accessor."""
    for container in (primitive['attributes'], *primitive.get('targets', [])):
        for semantic in container:
            yield container, semantic


def _varint(data, position):
    value = shift = 0
    while True:
        require(position < len(data) and shift < 35, 'RIG_GLTF_DRACO', 'Draco header is truncated or malformed.')
        byte = data[position];position += 1
        value |= (byte & 0x7F) << shift;shift += 7
        if byte < 0x80:return value, position


def _admit_draco(document, primitive, vertices, elements):
    """Compare the stream's own connectivity counts with its admitted accessors."""
    buffer, start, length, _ = document.view(primitive['extensions'][DRACO]['bufferView'])
    data = buffer[start:start+min(length, 32)]
    # DRACO, major, minor, encoder type, method, flags. glTF fixes bitstream 2.2.
    require(len(data) > 11 and data[:5] == b'DRACO' and data[5:7] == b'\x02\x02' and data[7] == 1 and data[8] in (0, 1),
            'RIG_GLTF_DRACO', 'Expected a Draco 2.2 triangle mesh stream.')
    require(not data[10] & 0x80, 'RIG_GLTF_DRACO', 'Draco streams with embedded metadata are not supported.')
    if data[8] == 0:
        faces, position = _varint(data, 11)
        points, _ = _varint(data, position)
    else:  # Edgebreaker: traversal type, then position vertices and faces.
        points, position = _varint(data, 12)
        faces, _ = _varint(data, position)
    require(faces*3 == elements and points <= vertices, 'RIG_GLTF_DRACO',
            'Draco stream size disagrees with its declared accessors.',
            expected=dict(vertices=vertices, triangles=elements//3), observed=dict(vertices=points, triangles=faces))


def admit_geometry(document: GltfDocument, codecs=frozenset()) -> None:
    """Enforce vertex, triangle and byte caps from metadata, before expansion."""
    limits = document.limits
    meshes = document.json.get('meshes', [])
    nodes = document.json.get('nodes', [])
    _, _, order = scene_graph(document)
    uses = Counter(_index(nodes[i]['mesh'], len(meshes), 'mesh') for i in order if 'mesh' in nodes[i])
    vertices = triangles = expanded = 0
    for mesh_index, mesh in enumerate(meshes):
        # An external decoder expands every mesh, including ones no node uses.
        instances = uses[mesh_index] or bool(codecs)
        if not instances:continue
        for primitive in mesh.get('primitives', []):
            require(primitive.get('mode', 4) == 4, 'RIG_PRIMITIVE_MODE', 'Triangulate non-triangle primitives before rigging.')
            maximum = limits['vertices']
            count = _count(_accessor(document, primitive['attributes']['POSITION'], 'position accessor').get('count'),
                           'position accessor', 2**53)
            vertices += count*instances
            require(vertices <= maximum, 'RIG_LIMIT_VERTICES', 'Compressed geometry exceeds the vertex budget.',
                    expected=maximum, observed=vertices)
            elements = count
            if 'indices' in primitive:
                elements = _count(_accessor(document, primitive['indices'], 'triangle accessor').get('count'),
                                  'triangle accessor', 2**53)
            require(elements % 3 == 0, 'RIG_TRIANGLES', 'Triangle index count must be divisible by three.')
            triangles += elements//3*instances
            require(triangles <= limits['triangles'], 'RIG_LIMIT_TRIANGLES', 'Compressed geometry exceeds the triangle budget.',
                    expected=limits['triangles'], observed=triangles)
            require(len(primitive.get('targets', [])) <= limits['morphs'], 'RIG_LIMIT_MORPHS', 'Morph target budget exceeded.')
            components = elements
            for container, semantic in _vertex_sites(primitive):
                accessor = _accessor(document, container[semantic], 'vertex accessor')
                require(accessor.get('count') == count, 'RIG_ATTRIBUTE',
                        'Vertex attributes must have one value per position.', asset=semantic)
                width = WIDTHS.get(accessor.get('type'))
                require(width is not None, 'RIG_GLTF_ACCESSOR', 'Unsupported accessor type or component type.')
                components += count*width
            # Decoded float32 attributes and uint32 indices, before a tool starts.
            expanded += components*4*instances
            require(expanded <= limits['memory_bytes']//3, 'RIG_LIMIT_MEMORY',
                    'Decoded geometry exceeds the working memory bound.')
            if DRACO in codecs and DRACO in primitive.get('extensions', {}):
                _admit_draco(document, primitive, count, elements)
    if MESHOPT in codecs:
        expanded = 0
        for view in document.json.get('bufferViews', []):
            packed = view.get('extensions', {}).get(MESHOPT)
            if packed is None:continue
            size = _count(packed.get('count'), 'meshopt element', 2**53)*_count(packed.get('byteStride'), 'meshopt stride', 256)
            require(size == view.get('byteLength'), 'RIG_GLTF_MESHOPT', 'Meshopt stream size disagrees with its buffer view.')
            expanded += size
            require(expanded <= limits['memory_bytes']//3, 'RIG_LIMIT_MEMORY',
                    'Meshopt buffer views expand beyond the working memory bound.')


def dequantize(document: GltfDocument) -> bool:
    """Replace quantized vertex accessors of a parsed document with float32 ones.

    New accessors are appended, so one shared with an integer-only use (joints)
    keeps its meaning. Afterwards the in-memory document is core glTF 2.0.
    """
    body = document.json
    declared = [body.get(name, []) for name in ('extensionsUsed', 'extensionsRequired')]
    if not any(QUANTIZATION in names for names in declared):return False
    admit_geometry(document)
    sites, decoded, expanded = [], {}, 0
    for mesh in body.get('meshes', []):
        for primitive in mesh.get('primitives', []):
            for container, semantic in _vertex_sites(primitive):
                if semantic not in ('POSITION', 'NORMAL', 'TANGENT') and not semantic.startswith('TEXCOORD_'):continue
                index = container[semantic];accessor = _accessor(document, index, 'vertex accessor')
                component = accessor.get('componentType')
                if component == 5126:continue
                require(component in (5120, 5121, 5122, 5123), 'RIG_GLTF_QUANTIZATION',
                        'Quantized attributes require byte or short components.', asset=semantic)
                require(semantic not in ('NORMAL', 'TANGENT')
                        or component in (5120, 5122) and accessor.get('normalized') is True,
                        'RIG_GLTF_QUANTIZATION', 'Quantized directions must be signed and normalized.', asset=semantic)
                if index not in decoded:
                    width = WIDTHS.get(accessor.get('type'))
                    require(width is not None, 'RIG_GLTF_ACCESSOR', 'Unsupported accessor type or component type.')
                    expanded += _count(accessor.get('count'), 'accessor', document.limits['vertices'])*width*4
                    require(expanded <= document.limits['memory_bytes']//3, 'RIG_LIMIT_MEMORY',
                            'Dequantized attributes exceed the working memory bound.')
                    decoded[index] = None
                sites.append((container, semantic, index))
    for index in decoded:
        values = document.accessor(index).astype(DTYPES[5126])
        body.setdefault('buffers', []).append(dict(byteLength=values.nbytes))
        document.buffers.append(values.tobytes())
        body.setdefault('bufferViews', []).append(dict(buffer=len(document.buffers)-1, byteLength=values.nbytes))
        body['accessors'].append(dict(bufferView=len(body['bufferViews'])-1, componentType=5126,
                                      count=len(values), type=body['accessors'][index]['type']))
        decoded[index] = len(body['accessors'])-1
    for container, semantic, index in sites:container[semantic] = decoded[index]
    for names in declared:
        if QUANTIZATION in names:names.remove(QUANTIZATION)
    return True


def _run_gltf_transform(executable, source, output, timeout):
    executable = Path(executable).absolute()
    require(executable.is_file(), 'RIG_GLTF_DECODER_MISSING', 'HATCH_GLTF_TRANSFORM must name a glTF Transform CLI file.')
    try:
        # ``copy`` writes plain vertex data; network reads stay off by default.
        result = subprocess.run([str(executable), 'copy', str(source), str(output)], stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, errors='replace', timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RigError('RIG_GLTF_DECODER_TIMEOUT', 'glTF Transform exceeded the configured deadline.', retryable=True) from exc
    except OSError as exc:
        raise RigError('RIG_GLTF_DECODER_MISSING', 'glTF Transform could not be started.') from exc
    require(result.returncode == 0 and output.is_file(), 'RIG_GLTF_DECODER_FAILED',
            'glTF Transform did not produce a decoded model.', observed=(result.stderr+result.stdout)[-4096:])


def decode_compressed(document: GltfDocument, codecs, load, *, blender=None):
    """Decode an admitted document with an authorized tool and ``load`` the result.

    ``load`` receives the private decoded GLB, which is deleted on return. The
    caller remains responsible for binding results to the original bytes.
    """
    transform = os.environ.get('HATCH_GLTF_TRANSFORM')
    tool = 'Blender' if blender and codecs <= {DRACO} else 'glTF Transform' if transform else None
    require(tool is not None, 'RIG_GLTF_EXTENSION',
            'This model needs a decoder for '+', '.join(sorted(codecs))+'. Set HATCH_GLTF_TRANSFORM to a glTF Transform CLI'
            + (', pass a Blender executable' if codecs <= {DRACO} else '')
            + ', or import a copy decoded with "gltf-transform copy".', observed=sorted(codecs))
    with tempfile.TemporaryDirectory(prefix='hatch-gltf-decode-') as temporary:
        output = Path(temporary)/'decoded.glb'
        if tool == 'Blender':
            from rig_blender import decode_gltf
            decode_gltf(document.path, output, executable=blender, timeout=document.limits['timeout_seconds'])
        else:
            _run_gltf_transform(transform, document.path, output, document.limits['timeout_seconds'])
        require(sha256(document.path) == document.source_sha256, 'RIG_SOURCE_CHANGED', 'Source changed while it was decoded.')
        return load(output), dict(tool=tool, extensions=sorted(codecs), decoded_sha256=sha256(output))
