"""Export one evaluated Scene3D camera to self-contained glTF JSON."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from rig_errors import RigError, atomic_bytes, require


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'),
                       ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def export_camera(evaluation, render, destination):
    """Export one evaluated frame as camera.gltf plus a provenance sidecar."""
    require(isinstance(evaluation, dict) and isinstance(render, dict),
            'CAMERA3D_GLTF_INPUT', 'Expected an evaluated frame and render mapping.')
    require(evaluation.get('schema_version') == 1 and evaluation.get('authored_mutated') is False and
            evaluation.get('render_evaluated') is False,
            'CAMERA3D_GLTF_EVALUATION', 'Expected one unmutated evaluated Scene3D frame.')
    require(type(render.get('width')) is int and type(render.get('height')) is int and
            1 <= render['width'] <= 8192 and 1 <= render['height'] <= 8192,
            'CAMERA3D_GLTF_RASTER', 'Raster dimensions must be bounded positive integers.')
    try:
        from scene3d_evaluate import camera_matrices
        mapped = camera_matrices(evaluation, render)
        state = evaluation['nodes'][evaluation['camera']]
        camera = state['camera']
        optics = mapped['optics']['projection']
        world = mapped['world_matrix']
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise RigError('CAMERA3D_GLTF_EVALUATION', 'Evaluated camera state is incomplete or unsupported.') from exc
    require(camera['projection'] in ('perspective', 'orthographic'),
            'CAMERA3D_GLTF_PROJECTION', 'Camera projection cannot be represented in glTF.')
    require(all(math.isfinite(float(x)) for row in world for x in row),
            'CAMERA3D_GLTF_TRANSFORM', 'Camera world transform must be finite.')
    node = {'name': evaluation['camera'], 'camera': 0,
            'matrix': [float(world[r][c]) for c in range(4) for r in range(4)]}
    if optics['type'] == 'perspective':
        projection = dict(yfov=float(camera['vertical_fov']),
                          aspectRatio=render['width'] / render['height'],
                          znear=float(camera['near']), zfar=float(camera['far']))
        gltf_camera = {'name': evaluation['camera'], 'type': 'perspective', 'perspective': projection}
    elif optics['type'] == 'orthographic':
        ymag = float(camera['orthographic_height']) / 2
        xmag = ymag * render['width'] / render['height']
        gltf_camera = {'name': evaluation['camera'], 'type': 'orthographic',
                       'orthographic': dict(xmag=xmag, ymag=ymag,
                                            znear=float(camera['near']), zfar=float(camera['far']))}
    else:
        raise RigError('CAMERA3D_GLTF_PROJECTION', 'Camera optics are not supported by glTF.')
    gltf = {'asset': {'version': '2.0', 'generator': 'Creative Studio Camera3D'},
            'cameras': [gltf_camera], 'nodes': [node], 'scenes': [{'nodes': [0]}], 'scene': 0}
    payload = _json_bytes(gltf)
    source_state = {'world_matrix': world, 'camera': camera}
    sidecar = {'schema_version': 1, 'kind': 'camera3d-gltf-export',
               'frame': evaluation['frame'], 'time': evaluation['time'],
               'camera': evaluation['camera'], 'scene': evaluation['scene'], 'shot': evaluation['shot'],
               'source_state': source_state,
               'source_state_sha256': hashlib.sha256(_json_bytes(source_state)).hexdigest(),
               'gltf_file': 'camera.gltf', 'gltf_sha256': hashlib.sha256(payload).hexdigest(),
               'losses': ['Authored camera targeting and constraints are not exported.',
                          'Depth of field and unsupported optical effects are not exported.']}
    target = Path(destination)
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise RigError('CAMERA3D_GLTF_DESTINATION', 'The destination already exists; choose a new path.') from exc
    except OSError as exc:
        raise RigError('CAMERA3D_GLTF_DESTINATION', 'Cannot create the export destination.') from exc
    atomic_bytes(target / 'camera.gltf', payload)
    atomic_bytes(target / 'camera.json', _json_bytes(sidecar))
    return sidecar
