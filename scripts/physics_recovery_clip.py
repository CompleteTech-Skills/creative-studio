"""Bake rotational PD recovery into a native animation clip."""
from copy import deepcopy
import math

import numpy as np

from physics_active_ragdoll import PDConfig, track_joint
from rig_animation import evaluate_track, validate_animation
from rig_contracts import DEFAULT_LIMITS
from rig_errors import object_hash, timestamp


def bake_recovery_clip(rig, target_clip, configs, initial_rotations,
                       initial_angular_velocities, *, identifier=None):
    """Return ``target_clip`` with selected rotations replaced by PD recovery.

    Inputs are keyed by bone ID. Configurations share a timestep, which must
    divide the duration exactly. Simulator state zero is stored at clip time
    zero; subsequent states are stored at each step endpoint. All nonselected
    channels and clip metadata are preserved.
    """
    validate_animation(rig, target_clip)
    if not isinstance(configs, dict) or not configs:
        raise ValueError('configs must be a nonempty bone-to-PDConfig mapping')
    if not isinstance(initial_rotations, dict) or not isinstance(initial_angular_velocities, dict):
        raise ValueError('initial states must be bone-to-value mappings')
    if (set(configs) != set(initial_rotations)
            or set(configs) != set(initial_angular_velocities)):
        raise ValueError('each configured bone needs one initial rotation and angular velocity')
    bones = {bone['id'] for bone in rig.skeleton['bones']}
    if not set(configs) <= bones:
        raise ValueError('unknown recovery bone')
    if any(not isinstance(config, PDConfig) for config in configs.values()):
        raise ValueError('configs must contain PDConfig values')
    steps = {config.dt for config in configs.values()}
    if len(steps) != 1:
        raise ValueError('all recovery configurations must use the same timestep')
    dt = next(iter(steps))
    frame_step = 1.0 / target_clip['fps']
    if not math.isclose(dt, frame_step, rel_tol=0., abs_tol=1e-12):
        raise ValueError('recovery timestep must match the target clip sample interval')
    count_float = target_clip['duration'] / dt
    count = round(count_float)
    if count < 1 or not math.isclose(count_float, count, rel_tol=0., abs_tol=1e-9):
        raise ValueError('recovery timestep must divide clip duration exactly')
    key_limit = rig.manifest.get('limits', DEFAULT_LIMITS).get('keyframes', DEFAULT_LIMITS['keyframes'])
    if count > 100000 or (count + 1) * len(configs) > key_limit:
        raise ValueError('recovery bake exceeds work budget')

    target_tracks = {track['target']: track for track in target_clip['tracks']
                     if track['path'] == 'rotation'}
    if not set(configs) <= set(target_tracks):
        raise ValueError('every recovery bone needs a target rotation track')
    retained_keyframes = sum(len(track['times']) for track in target_clip['tracks']
                             if not (track['path'] == 'rotation' and track['target'] in configs))
    estimated_keyframes = retained_keyframes + (count + 1) * len(configs)
    if estimated_keyframes > key_limit:
        raise ValueError('recovery bake exceeds native clip keyframe budget')
    times = [index * dt for index in range(count + 1)]
    times[-1] = float(target_clip['duration'])
    result = deepcopy(target_clip)
    baked_tracks = {}
    for bone_id, config in configs.items():
        target_track = target_tracks[bone_id]
        targets = np.asarray([evaluate_track(target_track, time) for time in times[:-1]], dtype=float)
        simulation = track_joint(targets, initial_rotations[bone_id],
                                 initial_angular_velocities[bone_id], config)
        rotations = simulation['rotations'].copy()
        for index in range(1, len(rotations)):
            if np.dot(rotations[index - 1], rotations[index]) < 0:
                rotations[index] *= -1
        baked_tracks[bone_id] = dict(schema_version=1, target=bone_id, path='rotation',
                                     interpolation='LINEAR', times=times,
                                     values=rotations.tolist())
    result['tracks'] = [track for track in result['tracks']
                        if not (track['path'] == 'rotation' and track['target'] in configs)]
    result['tracks'].extend(baked_tracks[bone] for bone in configs)
    if identifier is not None:
        result['id'] = identifier
    provenance = deepcopy(result['provenance'])
    provenance['operation'] = 'Physics PD recovery bake'
    provenance['created_at'] = timestamp()
    provenance['input_hashes'] = {**provenance['input_hashes'],
                                  'target_clip': object_hash(target_clip)}
    result['provenance'] = provenance
    validate_animation(rig, result)
    return result
