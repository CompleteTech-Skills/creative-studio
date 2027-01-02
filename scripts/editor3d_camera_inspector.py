"""Offline authored-camera inspection for native camera3d documents.

This module projects authored landmarks with camera3d reference math. It does
not render, evaluate animation/constraints, or use editor viewport navigation.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path

import camera3d_contracts
import camera3d_math


def _document(root, value, expected_kind):
    if not isinstance(value, dict) or value.get('kind') != 'camera3d-' + expected_kind:
        raise ValueError('camera3d inspector requires a camera3d-' + expected_kind + ' document')
    return camera3d_contracts.validate(value, expected_kind)


def _edited_optics(optics, edit):
    if edit is None:
        return deepcopy(optics)
    if not isinstance(edit, dict) or set(edit) != {'id', 'version', 'projection'}:
        raise ValueError('camera3d optics edit requires id, version, and projection')
    if not isinstance(edit['projection'], dict):
        raise ValueError('camera3d projection edit must be an object')
    result = deepcopy(optics)
    result['id'] = edit['id']
    result['version'] = edit['version']
    result['projection'].update(deepcopy(edit['projection']))
    camera3d_contracts.validate(result, 'optics')
    if (result['id'], result['version']) == (optics['id'], optics['version']):
        raise ValueError('camera3d edited optics must have a new identity')
    return result


def inspect_camera(root, camera, render, landmarks, *, parent_world=None,
                   optics_edit=None, viewport=None):
    """Inspect one authored camera and project named world points.

    ``camera`` and ``render`` are native documents. The camera's optics are
    resolved from its exact reference in ``root``. An edit is
    ``{'id', 'version', 'projection': {...}}``. Viewport state is returned for
    convenience but never enters the authored projection calculation.
    """
    root = Path(root)
    camera = _document(root, camera, 'camera')
    render = _document(root, render, 'render')
    if not isinstance(landmarks, dict):
        raise ValueError('camera3d landmarks must map names to world points')
    pointer = camera['optics']
    root = root.resolve(strict=True)
    optics_path = root
    for part in camera3d_contracts.portable_path(pointer['path']).parts:
        optics_path = optics_path / part
        if optics_path.is_symlink():
            raise ValueError('camera3d optics dependency contains a symlink')
    if not optics_path.is_file() or not optics_path.resolve().is_relative_to(root):
        raise ValueError('camera3d optics dependency is missing or unsafe')
    raw = camera3d_contracts._read_payload(optics_path)
    if hashlib.sha256(raw).hexdigest() != pointer['sha256']:
        raise ValueError('camera3d optics dependency is stale')
    optics = camera3d_contracts.load(optics_path)
    if (optics['kind'], optics['id'], optics['version']) != (pointer['kind'], pointer['id'], pointer['version']):
        raise ValueError('camera3d optics identity differs from camera reference')
    optics = _edited_optics(optics, optics_edit)
    p = optics['projection']
    if p['near_clip_m'] >= p['far_clip_m']:
        raise ValueError('camera3d invalid clipping planes: near must precede far')
    if camera['parent'] is not None and parent_world is None:
        raise ValueError('camera3d scene-parent world transform is required')
    world = camera3d_math.world_transform(camera['transform'], parent_world)
    projection = camera3d_math.projection_matrix(optics, render)
    projected = {}
    for name, point in landmarks.items():
        if not isinstance(name, str) or not name:
            raise ValueError('camera3d landmark names must be nonempty strings')
        item = camera3d_math.project(point, world, projection, render['width'], render['height'])
        item['clipped'] = not (p['near_clip_m'] <= item['depth_m'] <= p['far_clip_m'])
        projected[name] = item
    perspective = p['type'] == 'perspective'
    controls = {'focal_length_mm': perspective,
                'sensor_size_mm': p['type'] == 'perspective',
                'sensor_fit': p['type'] == 'perspective',
                'orthographic_height_m': not perspective,
                'shift_x': True, 'shift_y': True,
                'near_clip_m': True, 'far_clip_m': True,
                'depth_of_field': True, 'field_of_view': perspective}
    unavailable = {}
    if not perspective:
        unavailable['field_of_view'] = 'Orthographic projection has no optical field of view.'
        unavailable['focal_length_mm'] = 'Focal length applies only to perspective projection.'
        unavailable['sensor_size_mm'] = 'Sensor dimensions apply only to perspective projection.'
        unavailable['sensor_fit'] = 'Sensor fit applies only to perspective projection.'
    else:
        unavailable['orthographic_height_m'] = 'Orthographic size applies only to orthographic projection.'
    unavailable['depth_of_field_preview'] = (
        'Depth of field is authored in optics but is not represented by point projection.')
    return {'camera_id': camera['id'], 'render_id': render['id'],
            'optics': optics, 'projection_type': p['type'], 'controls': controls,
            'unavailable': unavailable,
            'field_of_view_radians': (camera3d_math.field_of_view(optics, render)
                                      if p['type'] == 'perspective' else None),
            'landmarks': projected, 'viewport': deepcopy(viewport)}
