"""Resolve a static Camera3D shot against an exact, verified registry snapshot.

This is a matrix/evaluated-record adapter. It does not evaluate animation,
constraints, rigs, scene files, presets, or render pixels.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

import camera3d_contracts
import camera3d_math


def _get(documents, reference):
    if reference is None:
        return None
    value = documents.get((reference['kind'], reference['id'], reference['version']))
    if value is None:
        raise ValueError('camera3d shot binding has unresolved exact reference')
    return value


def resolve_shot(registry_root, registry, shot_ref, *, evaluated_scene=None):
    """Resolve one static 3D shot into a validated ``camera3d-evaluated`` record.

    ``registry`` is a camera3d registry document. ``shot_ref`` is its exact
    camera3d-shot reference. A parented camera requires ``evaluated_scene`` with
    ``scene`` equal to the shot scene reference and ``node_transforms`` mapping
    the parent's node ID to its evaluated rigid world matrix.
    """
    documents = camera3d_contracts.load_registry(registry_root, registry)
    # The registry resolver keys documents by identity. Also verify the caller's
    # shot reference is the exact immutable pointer admitted by this registry.
    if not isinstance(shot_ref, dict) or shot_ref not in registry['resources']:
        raise ValueError('camera3d shot reference is not an exact registry resource')
    shot = _get(documents, shot_ref)
    if shot['kind'] != 'camera3d-shot':
        raise ValueError('camera3d resolver requires a camera3d-shot reference')
    native = shot['shot']
    if native['render_mode'] != '3d':
        raise ValueError('camera3d resolver rejects legacy pixel-space 2D shots')
    binding = _get(documents, native['binding'])
    camera = _get(documents, binding['camera'])
    if binding['rig'] is not None:
        raise ValueError('camera3d resolver does not support active camera rigs')
    if binding['animation'] is not None or camera['animation'] is not None:
        raise ValueError('camera3d resolver does not support camera animation')
    constraint_refs = list(binding['constraints']) + list(camera['constraints'])
    if any(_get(documents, ref)['enabled'] for ref in constraint_refs):
        raise ValueError('camera3d resolver does not support active camera constraints')

    parent_world = None
    if camera['parent'] is not None:
        if evaluated_scene is None:
            raise ValueError('camera3d parented camera requires evaluated scene transforms')
        if evaluated_scene.get('scene') != native['scene']:
            raise ValueError('camera3d evaluated scene does not match shot parent scene')
        node_id = camera['parent']['node']
        transforms = evaluated_scene.get('node_transforms')
        if not isinstance(transforms, dict) or node_id not in transforms:
            raise ValueError('camera3d evaluated scene is missing the camera parent node transform')
        parent_world = transforms[node_id]

    transform = binding['overrides'].get('transform', camera['transform'])
    optics_ref = binding['overrides'].get('optics', camera['optics'])
    optics = _get(documents, optics_ref)
    render = _get(documents, binding['render'])
    world = camera3d_math.world_transform(transform, parent=parent_world)
    view = np.linalg.inv(world)
    projection = camera3d_math.projection_matrix(optics, render)
    result = {
        'schema_version': 1,
        'kind': 'camera3d-evaluated',
        'id': shot['id'],
        'version': shot['version'],
        # Preserve the exact camera resource identity pinned by the binding.
        'camera': deepcopy(binding['camera']),
        'scene': deepcopy(native['scene']),
        'shot': deepcopy(shot_ref),
        'time': {'frame': 0, 'subframe_ticks': 0},
        'fps': deepcopy(native['fps']),
        'terminal': False,
        'duration_frames': native['duration_frames'],
        'world_matrix': world.tolist(),
        'view_matrix': view.tolist(),
        'projection_matrix': projection.tolist(),
        'projection': deepcopy(optics['projection']),
        'depth_of_field': deepcopy(optics['depth_of_field']),
        'render': deepcopy(binding['render']),
        'dependencies': [deepcopy(shot_ref), deepcopy(native['binding']),
                         deepcopy(binding['scene']), deepcopy(binding['camera']),
                         deepcopy(binding['render']), deepcopy(optics_ref)],
    }
    return camera3d_contracts.validate(result, 'evaluated')
