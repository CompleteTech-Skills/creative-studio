"""Read-only resolution of exact Camera3D preset resources."""
from __future__ import annotations

from copy import deepcopy

import camera3d_contracts as contracts


def resolve_preset(root, registry, preset_identity, preset_version=None):
    """Resolve one exact preset into detached effective camera settings.

    ``preset_identity`` is either ``(id, version)``, an exact reference mapping,
    or an id accompanied by ``preset_version``. The returned ``settings`` document is derived data. Its
    references identify published resources; no resource is rewritten or
    published by this function. Parent and animation bindings remain authored
    references and are not evaluated.
    """
    documents = contracts.load_registry(root, registry)
    if isinstance(preset_identity, dict):
        if set(preset_identity) != {'id', 'version', 'path', 'sha256', 'kind'} or preset_identity['kind'] != 'camera3d-preset':
            raise ValueError('preset identity must reference camera3d-preset')
        key = (preset_identity['kind'], preset_identity['id'], preset_identity['version'])
        preset_ref = next((p for p in registry['resources']
                           if (p['kind'], p['id'], p['version']) == key), None)
        if preset_ref != preset_identity:
            raise ValueError('camera3d preset identity is not an exact registered reference')
    elif preset_version is not None or isinstance(preset_identity, (tuple, list)):
        if preset_version is None and isinstance(preset_identity, (tuple, list)) and len(preset_identity) == 2:
            preset_id, version = preset_identity
        elif preset_version is not None:
            preset_id, version = preset_identity, preset_version
        else:
            raise ValueError('preset identity must contain exact id and version')
        if not isinstance(preset_id, str) or not isinstance(version, str):
            raise ValueError('preset identity requires exact id and version strings')
        key = ('camera3d-preset', preset_id, version)
        preset_ref = next((p for p in registry['resources']
                           if (p['kind'], p['id'], p['version']) == key), None)
        if preset_ref is None:
            raise ValueError('camera3d preset identity is not registered')
    else:
        raise ValueError('preset identity must be an exact reference or (id, version)')

    preset = documents.get(key)
    if preset is None:
        raise ValueError('camera3d preset identity is not registered')
    camera_ref = preset['camera']
    camera_key = (camera_ref['kind'], camera_ref['id'], camera_ref['version'])
    camera = documents.get(camera_key)
    if camera is None:
        raise ValueError('camera3d preset source camera is unresolved')

    settings = deepcopy(camera)
    overrides = preset['overrides']
    if 'transform' in overrides:
        settings['transform'] = deepcopy(overrides['transform'])
    if 'optics' in overrides:
        settings['optics'] = deepcopy(overrides['optics'])
    contracts.validate(settings, 'camera')

    return {
        'camera': settings,
        'derived_settings': settings,
        'published_resources': {
            'preset': deepcopy(preset_ref),
            'source_camera': deepcopy(camera_ref),
            'effective_optics': deepcopy(settings['optics']),
        },
        'bindings': {
            'parent': deepcopy(settings['parent']),
            'animation': deepcopy(settings['animation']),
            'evaluated': False,
        },
    }
