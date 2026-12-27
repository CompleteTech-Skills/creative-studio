"""Offline-first compression gate for standalone, self-contained GLB meshes.

The returned bytes are accepted only after independent validation and a native
geometry comparison. Codec extensions that the native reader cannot decode are
rejected; installing or wiring a decoder is outside this module's scope.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError, decode_json, require
from rig_import import load_character_model
from rig_gltf import preflight_gltf, read_gltf, scene_graph
from rig_interop import validate_gltf

_PROFILES = frozenset(('quantize', 'meshopt', 'draco'))
_CODECS = frozenset(('KHR_draco_mesh_compression', 'EXT_meshopt_compression',
                     'KHR_meshopt_compression'))
_MAX_BYTES = DEFAULT_LIMITS['source_bytes']


def _document(raw):
    """Check the GLB envelope and prohibit external or embedded URI resources."""
    try:
        require(len(raw) >= 20 and len(raw) <= _MAX_BYTES, 'MODEL3D_COMPRESS_INPUT', 'GLB size is invalid.')
        magic, version, size = struct.unpack_from('<4sII', raw)
        length, kind = struct.unpack_from('<II', raw, 12)
        require(magic == b'glTF' and version == 2 and size == len(raw)
                and kind == 0x4e4f534a and length % 4 == 0 and 20 + length <= size,
                'MODEL3D_COMPRESS_INPUT', 'A valid GLB 2.0 container is required.')
        doc = decode_json(raw[20:20+length])
        require(isinstance(doc, dict) and doc.get('asset', {}).get('version') == '2.0',
                'MODEL3D_COMPRESS_INPUT', 'A glTF 2.0 document is required.')
        for section in ('buffers', 'images'):
            entries = doc.get(section, [])
            require(isinstance(entries, list) and all(isinstance(x, dict) and 'uri' not in x for x in entries),
                    'MODEL3D_COMPRESS_INPUT', 'GLB resources must be contained in its binary chunk.')
        require(not doc.get('skins') and not doc.get('animations'), 'MODEL3D_COMPRESS_INPUT',
                'Only standalone unrigged meshes are supported.')
        return doc
    except (ValueError, TypeError, AttributeError, struct.error) as exc:
        if isinstance(exc, RigError) and exc.report['code'] == 'MODEL3D_COMPRESS_INPUT':
            raise
        raise RigError('MODEL3D_COMPRESS_INPUT', 'Invalid GLB document.') from exc


def _decoded(path, doc, digest, *, reserved=0):
    # The native importer must not silently read an uncompressed fallback in
    # place of the compressed payload whose fidelity we are evaluating.
    def has_codec(value):
        if isinstance(value, dict):
            return bool(_CODECS.intersection(value.get('extensions', {}) if isinstance(value.get('extensions'), dict) else {})) or any(has_codec(v) for v in value.values())
        return isinstance(value, list) and any(has_codec(v) for v in value)
    require(not has_codec(doc), 'MODEL3D_COMPRESS_CORRESPONDENCE',
            'A decoder for the compressed geometry is required for comparison.')
    try:
        scenes = doc.get('scenes', [])
        require(isinstance(scenes, list) and len(scenes) == 1,
                'MODEL3D_COMPRESS_CORRESPONDENCE', 'Exactly one scene is required for comparison.')
        _, _, order = scene_graph(SimpleNamespace(json=doc))
        nodes, meshes = doc.get('nodes', []), doc.get('meshes', [])
        referenced = {nodes[i]['mesh'] for i in order if 'mesh' in nodes[i]}
        require(referenced == set(range(len(meshes))), 'MODEL3D_COMPRESS_CORRESPONDENCE',
                'Every mesh must be reachable in the scene.')
        require(not any('EXT_mesh_gpu_instancing' in node.get('extensions', {})
                        for node in nodes), 'MODEL3D_COMPRESS_CORRESPONDENCE',
                'GPU instances cannot yet be compared.')
        available = DEFAULT_LIMITS['memory_bytes'] - reserved
        require(available > 0, 'RIG_LIMIT_MEMORY', 'No memory remains for output decoding.')
        limits = {**DEFAULT_LIMITS, 'memory_bytes': available}
        document = read_gltf(path, limits)
        require(document.source_sha256 == digest, 'MODEL3D_COMPRESS_CORRESPONDENCE',
                'Preflight read a different GLB.')
        preflight = preflight_gltf(document, encoded_bytes=path.stat().st_size, limits=limits)
        estimate = preflight['estimated_memory_bytes']
        # The importer retains a separate byte slice for each image, even for shared views.
        estimate += sum(document.view(image['bufferView'])[2] for image in document.json.get('images', []))
        require(estimate < available, 'RIG_LIMIT_MEMORY', 'No memory remains for texture decoding.')
        del document
        decode_limits = {**limits, 'memory_bytes': available - estimate}
        model = load_character_model(path, limits=decode_limits)
        require(model.report.get('source_sha256') == digest, 'MODEL3D_COMPRESS_CORRESPONDENCE',
                'Importer read a different GLB.')
        geometry = model.geometry
    except (RigError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise RigError('MODEL3D_COMPRESS_CORRESPONDENCE', 'Geometry could not be decoded for comparison.') from exc
    require(bool(geometry.meshes), 'MODEL3D_COMPRESS_CORRESPONDENCE', 'No comparable mesh geometry was decoded.')
    require(not any(mesh.morphs for mesh in geometry.meshes), 'MODEL3D_COMPRESS_CORRESPONDENCE',
            'Morph targets cannot yet be compared.')
    return geometry, estimate


def _error(before, after):
    require(len(before.meshes) == len(after.meshes), 'MODEL3D_COMPRESS_CORRESPONDENCE', 'Mesh partitions differ.')
    maximum = 0.
    for a, b in zip(before.meshes, after.meshes):
        pa, pb = np.asarray(a.positions, dtype=np.float64), np.asarray(b.positions, dtype=np.float64)
        require(pa.ndim == 2 and pa.shape[1:] == (3,) and pa.shape == pb.shape and len(pa) > 0
                and np.isfinite(pa).all() and np.isfinite(pb).all()
                and np.array_equal(a.triangles, b.triangles), 'MODEL3D_COMPRESS_CORRESPONDENCE',
                'Vertex order or indexed triangle correspondence cannot be established.')
        maximum = max(maximum, float(np.linalg.norm(pa - pb, axis=1).max()))
    return maximum


def compress_glb(source, *, profile='quantize', tolerance_m=0.001, timeout=120):
    """Return (GLB bytes, measurements); never publish an unverified output.

    Comparison requires matching mesh partitions and triangle index order. The
    caller must use canonical meter-space unrigged GLBs without morph targets,
    with one scene containing every mesh and no GPU instancing. A topology-preserving
    index order is the correspondence contract, not a general remeshing match.
    """
    require(isinstance(profile, str) and profile in _PROFILES, 'MODEL3D_COMPRESS_PROFILE', 'Unknown compression profile.')
    for value, label, upper in ((tolerance_m, 'tolerance', 1e6), (timeout, 'timeout', 120)):
        require(type(value) in (int, float) and math.isfinite(value) and 0 < value <= upper,
                'MODEL3D_COMPRESS_PARAMETER', f'Invalid {label}.')
    executable = shutil.which('gltf-transform')
    require(executable is not None, 'MODEL3D_COMPRESS_TOOL_MISSING', 'Install gltf-transform to compress GLBs.')
    executable = str(Path(executable).absolute())
    path = Path(source)
    require(path.suffix.lower() == '.glb' and path.is_file() and not path.is_symlink(),
            'MODEL3D_COMPRESS_INPUT', 'Choose a local GLB file.')
    try:
        with path.open('rb') as stream:
            raw = stream.read(_MAX_BYTES + 1)
    except OSError as exc:
        raise RigError('MODEL3D_COMPRESS_INPUT', 'Unable to read the input GLB.') from exc
    doc = _document(raw)
    with tempfile.TemporaryDirectory(prefix='model3d-compress-') as directory:
        src, out = Path(directory)/'input.glb', Path(directory)/'output.glb'
        src.write_bytes(raw)
        original, reserve = _decoded(src, doc, hashlib.sha256(raw).hexdigest())
        try:
            result = subprocess.run([executable, profile, str(src), str(out)], stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=timeout, check=False, cwd=directory)
        except subprocess.TimeoutExpired as exc:
            raise RigError('MODEL3D_COMPRESS_TIMEOUT', 'Compression exceeded its time limit.') from exc
        except OSError as exc:
            raise RigError('MODEL3D_COMPRESS_TOOL_MISSING', 'Unable to run gltf-transform.') from exc
        require(result.returncode == 0, 'MODEL3D_COMPRESS_FAILED', 'Compression command failed.', observed=result.returncode)
        require(out.is_file() and not out.is_symlink() and 0 < out.stat().st_size <= _MAX_BYTES,
                'MODEL3D_COMPRESS_OUTPUT', 'Compression did not produce a bounded regular GLB.')
        with out.open('rb') as stream:
            data = stream.read(_MAX_BYTES + 1)
        output_doc = _document(data)
        digest = hashlib.sha256(data).hexdigest()
        # A worker may still replace the tool's output after the command exits.
        with tempfile.TemporaryDirectory(prefix='model3d-verify-') as verification:
            snapshot = Path(verification) / 'output.glb'
            snapshot.write_bytes(data)
            validation = validate_gltf(snapshot, timeout=timeout)
            require(isinstance(validation, dict) and validation.get('ok') is True
                    and validation.get('asset_sha256') == digest,
                    'MODEL3D_COMPRESS_VALIDATION', 'Compressed GLB did not pass validation.')
            decoded, _ = _decoded(snapshot, output_doc, digest, reserved=reserve)
        maximum = _error(original, decoded)
        require(math.isfinite(maximum) and maximum <= tolerance_m, 'MODEL3D_COMPRESS_TOLERANCE',
                'Position error exceeds the requested tolerance.', expected=tolerance_m, observed=maximum)
        return data, dict(profile=profile, max_vertex_error_m=maximum, tolerance_m=tolerance_m)
