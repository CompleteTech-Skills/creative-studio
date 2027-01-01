"""Pure-Python preflight for high-to-low texture bake requests.

This module prepares and serializes a strict job. It does not import Blender,
launch a renderer, or create texture outputs.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from rig_errors import RigError, decode_json, object_hash, portable_name, require, sha256_and_size
from rig_import import _gltf_model
from uv_diagnostics import inspect_uvs

SCHEMA_VERSION = 1
MAX_RESOLUTION = 4096
MIN_MARGIN_PX = 8
MAX_MARGIN_PX = 256
MAX_SAMPLES = 4096
MAX_OUTPUT_PIXELS = 64 * 1024 * 1024
MAP_TYPES = frozenset(('normal', 'ao', 'material_id'))
_DIGEST = re.compile(r'^[0-9a-f]{64}$')


def _geometry_identity(mesh) -> str:
    """Hash the geometry and UV payload used by the preflight."""
    payload = {
        'id': mesh.id,
        'positions': np.asarray(mesh.positions, dtype=np.float64).tolist(),
        'triangles': np.asarray(mesh.triangles, dtype=np.int64).tolist(),
        'attributes': {name: np.asarray(values).tolist()
                       for name, values in sorted(mesh.attributes.items())},
    }
    return object_hash(payload)


def _load_input(descriptor, role):
    require(isinstance(descriptor, dict) and set(descriptor) == {'path', 'sha256', 'geometry_id'},
            'BAKE_INPUT', f'{role} input must contain exactly path, sha256 and geometry_id.')
    path_value = descriptor['path']
    expected_digest = descriptor['sha256']
    geometry_id = descriptor['geometry_id']
    require(isinstance(path_value, str) and path_value and isinstance(geometry_id, str) and geometry_id,
            'BAKE_INPUT', f'{role} input path and geometry identity must be non-empty text.')
    require(isinstance(expected_digest, str) and _DIGEST.fullmatch(expected_digest),
            'BAKE_DIGEST', f'{role} input needs a lowercase SHA-256 digest.')
    path = Path(path_value)
    require(path.is_file() and not path.is_symlink(), 'BAKE_INPUT', f'{role} input must be a regular local file.')
    before_digest, before_size = sha256_and_size(path)
    require(before_digest == expected_digest, 'BAKE_STALE', f'{role} input digest does not match the supplied file.',
            expected=expected_digest, observed=before_digest)
    imported = _gltf_model(path)
    matches = [mesh for mesh in imported.geometry.meshes if mesh.id == geometry_id]
    require(len(matches) == 1, 'BAKE_GEOMETRY_ID', f'{role} geometry identity must select exactly one mesh.',
            observed=geometry_id)
    mesh = matches[0]
    positions = np.asarray(mesh.positions, dtype=np.float64)
    triangles = np.asarray(mesh.triangles)
    require(positions.ndim == 2 and positions.shape[1] == 3 and len(positions) >= 3
            and np.isfinite(positions).all() and np.max(np.abs(positions)) <= 1e50,
            'BAKE_GEOMETRY', f'{role} positions must be finite, bounded 3D coordinates.')
    require(triangles.ndim == 2 and triangles.shape[1] == 3 and len(triangles) > 0
            and np.issubdtype(triangles.dtype, np.integer)
            and np.all(triangles >= 0) and np.all(triangles < len(positions)),
            'BAKE_GEOMETRY', f'{role} geometry needs valid triangle indices.')
    extents = np.ptp(positions, axis=0)
    require(np.isfinite(extents).all() and np.any(extents > 0),
            'BAKE_DIMENSIONS', f'{role} geometry must have nonzero finite dimensions.')
    after_digest, after_size = sha256_and_size(path)
    require((before_digest, before_size) == (after_digest, after_size),
            'BAKE_STALE', f'{role} input changed while it was being inspected.')
    return dict(path=str(path), sha256=before_digest, bytes=before_size,
                geometry_id=mesh.id, geometry_sha256=_geometry_identity(mesh),
                vertices=int(len(positions)), triangles=int(len(triangles))), mesh


def _resolution(value):
    if type(value) is int:
        dimensions = (value, value)
    else:
        require(isinstance(value, (tuple, list)) and len(value) == 2,
                'BAKE_RESOLUTION', 'Resolution must be a positive integer or a pair of integers.')
        dimensions = tuple(value)
    require(all(type(x) is int and 1 <= x <= MAX_RESOLUTION for x in dimensions),
            'BAKE_RESOLUTION', 'Resolution dimensions must be integers in [1, 4096].')
    return list(dimensions)


def _outputs(value):
    require(isinstance(value, dict) and 1 <= len(value) <= len(MAP_TYPES),
            'BAKE_OUTPUTS', 'Request one to three supported output maps.')
    require(set(value) <= MAP_TYPES, 'BAKE_OUTPUTS', 'Output map type is unsupported.')
    names = {}
    folded = set()
    for kind, name in value.items():
        require(isinstance(name, str), 'BAKE_OUTPUTS', 'Output names must be text.')
        normalized = portable_name(name)
        require(Path(normalized).suffix.lower() == '.png', 'BAKE_OUTPUTS', 'Bake outputs must use PNG filenames.')
        key = normalized.casefold()
        require(key not in folded, 'BAKE_OUTPUTS', 'Output names must be unique, including case-insensitive collisions.')
        folded.add(key)
        names[kind] = normalized
    return {key: names[key] for key in sorted(names)}


def prepare_bake_job(high, low, *, output_dir, outputs, resolution=1024,
                     margin_px=16, samples=16, cage_extrusion=0.0,
                     max_ray_distance=0.0):
    """Validate verified local source meshes and return a JSON-safe bake job."""
    high_input, high_mesh = _load_input(high, 'high')
    low_input, low_mesh = _load_input(low, 'low')
    require(high_input['geometry_sha256'] != low_input['geometry_sha256'],
            'BAKE_ROLE', 'High and low inputs must identify distinct geometry.')
    output_dir = portable_name(output_dir)
    output_names = _outputs(outputs)
    resolution = _resolution(resolution)
    require(type(margin_px) is int and MIN_MARGIN_PX <= margin_px <= MAX_MARGIN_PX,
            'BAKE_MARGIN', 'Bake margin must be an integer in [8, 256] pixels.')
    require(margin_px < min(resolution), 'BAKE_MARGIN', 'Bake margin must be smaller than each output dimension.')
    require(type(samples) is int and 1 <= samples <= MAX_SAMPLES,
            'BAKE_SAMPLES', 'Bake samples must be an integer in [1, 4096].')
    for name, value in (('cage extrusion', cage_extrusion), ('maximum ray distance', max_ray_distance)):
        require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1e6,
                'BAKE_DISTANCE', f'{name.capitalize()} must be finite and in [0, 1000000].')
    pixels = resolution[0] * resolution[1]
    require(pixels * len(output_names) <= MAX_OUTPUT_PIXELS,
            'BAKE_WORK_LIMIT', 'Total output pixel work exceeds the preflight limit.',
            expected=MAX_OUTPUT_PIXELS, observed=pixels * len(output_names))
    diagnostics = inspect_uvs(low_mesh, tuple(resolution))
    require(isinstance(diagnostics, dict) and diagnostics.get('status') == 'ok'
            and diagnostics.get('id') == low_mesh.id,
            'BAKE_UV_INCOMPLETE', 'Target UV inspection is missing or incomplete.', observed=diagnostics)
    require(type(diagnostics.get('degenerate_uv_triangles')) is int
            and diagnostics['degenerate_uv_triangles'] == 0,
            'BAKE_UV_DEGENERATE', 'Target UVs contain degenerate triangles.', observed=diagnostics.get('degenerate_uv_triangles'))
    require(type(diagnostics.get('overlapping_triangle_pairs')) is int
            and diagnostics['overlapping_triangle_pairs'] == 0,
            'BAKE_UV_OVERLAP', 'Target UVs contain overlapping triangle pairs.', observed=diagnostics.get('overlapping_triangle_pairs'))
    require(type(diagnostics.get('degenerate_3d_triangles')) is int
            and diagnostics['degenerate_3d_triangles'] == 0,
            'BAKE_GEOMETRY', 'Target mesh contains degenerate 3D triangles.', observed=diagnostics.get('degenerate_3d_triangles'))
    require(type(diagnostics.get('flipped_triangles')) is int
            and isinstance(diagnostics.get('islands'), list)
            and type(diagnostics.get('out_of_range_ratio')) in (int, float)
            and math.isfinite(diagnostics['out_of_range_ratio'])
            and diagnostics.get('texture_resolution') == resolution,
            'BAKE_UV_INCOMPLETE', 'Target UV inspection did not return its complete coverage report.',
            observed=diagnostics)
    job = dict(schema_version=SCHEMA_VERSION, format='hatch-uv-bake-job',
               inputs={'high': high_input, 'low': low_input}, output_dir=output_dir,
               outputs=output_names, resolution=resolution, margin_px=margin_px,
               samples=samples, cage_extrusion=float(cage_extrusion),
               max_ray_distance=float(max_ray_distance),
               normal={'space': 'tangent', 'green_channel': 'positive-y'},
               uv_diagnostics=diagnostics)
    # Keep serialization as the final admission check for all backend-facing data.
    encode_job(job)
    return job


def encode_job(job):
    """Encode a bounded, finite JSON bake job with deterministic key ordering."""
    require(isinstance(job, dict) and job.get('schema_version') == SCHEMA_VERSION
            and job.get('format') == 'hatch-uv-bake-job', 'BAKE_SCHEMA', 'Unsupported bake job schema.')
    try:
        payload = (json.dumps(job, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')
    except (TypeError, ValueError, UnicodeError) as exc:
        raise RigError('BAKE_JSON', 'Bake job cannot be represented as strict JSON.') from exc
    require(len(payload) <= 1024 * 1024, 'BAKE_JSON_LIMIT', 'Bake job exceeds the one MiB JSON bound.')
    decode_job(payload)
    return payload


def decode_job(payload):
    """Decode strict JSON and validate the bake job envelope."""
    value = decode_json(payload, max_bytes=1024 * 1024)
    require(isinstance(value, dict) and value.get('schema_version') == SCHEMA_VERSION
            and value.get('format') == 'hatch-uv-bake-job', 'BAKE_SCHEMA', 'Unsupported bake job schema.')
    fields = {'schema_version', 'format', 'inputs', 'output_dir', 'outputs', 'resolution',
              'margin_px', 'samples', 'cage_extrusion', 'max_ray_distance', 'normal', 'uv_diagnostics'}
    require(set(value) == fields and isinstance(value['inputs'], dict)
            and set(value['inputs']) == {'high', 'low'}
            and isinstance(value['outputs'], dict) and set(value['outputs']) <= MAP_TYPES
            and 1 <= len(value['outputs']) <= len(MAP_TYPES)
            and isinstance(value['resolution'], list) and len(value['resolution']) == 2
            and all(type(n) is int and 1 <= n <= MAX_RESOLUTION for n in value['resolution'])
            and type(value['margin_px']) is int and MIN_MARGIN_PX <= value['margin_px'] <= MAX_MARGIN_PX
            and value['margin_px'] < min(value['resolution'])
            and type(value['samples']) is int and 1 <= value['samples'] <= MAX_SAMPLES
            and type(value['cage_extrusion']) in (int, float) and math.isfinite(value['cage_extrusion'])
            and 0 <= value['cage_extrusion'] <= 1e6
            and type(value['max_ray_distance']) in (int, float) and math.isfinite(value['max_ray_distance'])
            and 0 <= value['max_ray_distance'] <= 1e6
            and value['normal'] == {'space': 'tangent', 'green_channel': 'positive-y'}
            and isinstance(value['uv_diagnostics'], dict)
            and value['uv_diagnostics'].get('status') == 'ok'
            and value['uv_diagnostics'].get('id') == value['inputs']['low'].get('geometry_id')
            and value['uv_diagnostics'].get('degenerate_uv_triangles') == 0
            and value['uv_diagnostics'].get('degenerate_3d_triangles') == 0
            and value['uv_diagnostics'].get('overlapping_triangle_pairs') == 0,
            'BAKE_SCHEMA', 'Bake job fields or values are invalid.')
    require(len(set(name.casefold() for name in value['outputs'].values())) == len(value['outputs']),
            'BAKE_OUTPUTS', 'Output names must be unique.')
    for role in ('high', 'low'):
        descriptor = value['inputs'][role]
        require(isinstance(descriptor, dict)
                and set(descriptor) == {'path', 'sha256', 'bytes', 'geometry_id', 'geometry_sha256', 'vertices', 'triangles'}
                and isinstance(descriptor['path'], str) and descriptor['path']
                and isinstance(descriptor['geometry_id'], str) and descriptor['geometry_id']
                and isinstance(descriptor['sha256'], str) and _DIGEST.fullmatch(descriptor['sha256'])
                and isinstance(descriptor['geometry_sha256'], str) and _DIGEST.fullmatch(descriptor['geometry_sha256'])
                and type(descriptor['bytes']) is int and descriptor['bytes'] > 0
                and type(descriptor['vertices']) is int and descriptor['vertices'] >= 3
                and type(descriptor['triangles']) is int and descriptor['triangles'] > 0,
                'BAKE_SCHEMA', f'Bake job {role} input binding is invalid.')
    require(value['inputs']['high']['geometry_sha256'] != value['inputs']['low']['geometry_sha256'],
            'BAKE_ROLE', 'High and low inputs must identify distinct geometry.')
    pixels = value['resolution'][0] * value['resolution'][1]
    require(pixels * len(value['outputs']) <= MAX_OUTPUT_PIXELS,
            'BAKE_WORK_LIMIT', 'Total output pixel work exceeds the preflight limit.')
    for name in value['outputs'].values():
        require(isinstance(name, str) and portable_name(name) == name and Path(name).suffix.lower() == '.png',
                'BAKE_OUTPUTS', 'Output names must be portable PNG filenames.')
    require(isinstance(value['output_dir'], str) and portable_name(value['output_dir']) == value['output_dir'],
            'BAKE_PATH', 'Output directory must be a portable relative path.')
    return value
