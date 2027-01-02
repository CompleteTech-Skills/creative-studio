"""Compile the supported Animation3D bone-track subset for native glTF export.

This adapter owns only channel conversion. Constraint solving, events, contacts,
retargeting and the other Animation3D clip features remain with their owners.
"""
from copy import deepcopy
from fractions import Fraction
import numpy as np

from animation3d_contracts import validate_contract, validate_track
from animation3d_time import frame_position, rate
from rig_errors import require, sha256
from rig_models import rig_signature


def _validate_binding(clip, registry, rig):
    """Tie the clip and registry to the exact saved rig being exported."""
    binding = clip.get('rig_binding')
    require(isinstance(binding, dict), 'ANIMATION_RIG_BINDING',
            'A native glTF clip needs an explicit saved rig binding.', stage='animation3d-gltf')
    root = getattr(rig, 'root', None)
    require(root is not None, 'ANIMATION_RIG_BINDING',
            'The native rig must retain its saved source root.', stage='animation3d-gltf')
    require(binding['path'] == 'rig.json', 'ANIMATION_STALE_RIG',
            'Clip binding must refer to the native rig.json source.', stage='animation3d-gltf')
    saved_hash = sha256(root / 'rig.json')
    require(saved_hash == binding['sha256']
            and binding['id'] == rig.manifest['id'] and binding['version'] == rig.manifest['version'],
            'ANIMATION_STALE_RIG', 'Clip binding does not identify the exact saved rig.', stage='animation3d-gltf')
    reg_sources = {entry['source']['sha256'] for entry in registry.document['entries']
                   if entry.get('owner') == 'rig' and entry.get('source', {}).get('kind') == 'rig'}
    require(saved_hash in reg_sources, 'ANIMATION_STALE_RIG',
            'Target registry does not identify the exact saved rig.', stage='animation3d-gltf')
    signature = rig_signature(rig.manifest)
    require(clip['skeleton_signature'] == signature,
            'ANIMATION_STALE_RIG', 'Clip skeleton signature differs from the saved rig.', stage='animation3d-gltf')


def compile_clip(clip, registry, rig):
    """Return a detached rig containing one native clip ready for ``bake=False``.

    Animation3D key times are exact frame positions. Conversion to float32 is
    checked before export because glTF animation input accessors use float32.
    Hermite tangents cross the boundary as value/second, as required by glTF.
    """
    validate_contract(clip)
    _validate_binding(clip, registry, rig)
    rate_value = rate(clip['fps'])
    require(clip['loop_mode'] in ('once', 'loop', 'hold'), 'ANIMATION_GLTF_FEATURE',
            'Ping-pong looping is not supported by native glTF clips.', stage='animation3d-gltf')
    require(not clip['events'] and not clip['contacts'] and not clip.get('constraints')
            and not clip.get('procedural_modifiers'), 'ANIMATION_GLTF_FEATURE',
            'Events, contacts, constraints and procedural modifiers are not exported.', stage='animation3d-gltf')
    require(clip.get('root_motion') is None or
            (not clip['root_motion'].get('enabled', False)
             and clip['root_motion'].get('mode', 'in_place') == 'in_place'),
            'ANIMATION_GLTF_FEATURE', 'Root-motion extraction is not exported.', stage='animation3d-gltf')
    require(clip.get('default_speed', 1) == 1 and not clip.get('entry_pose') and not clip.get('exit_pose')
            and clip['completion_mode'] == 'hold' and not clip.get('interruption_markers')
            and clip.get('interruption_policy', 'any_frame') == 'any_frame',
            'ANIMATION_GLTF_FEATURE', 'Playback speed and pose-transition features are not exported.', stage='animation3d-gltf')

    native_tracks = []
    used_targets = set()
    for track in clip['tracks']:
        validate_track(track, clip['duration_frames'])
        if not track['enabled']:
            continue
        target = track['target']
        require(track.get('coordinate_space', 'local') == 'local', 'ANIMATION_GLTF_FEATURE',
                'Only local bone transform channels map to native glTF joint channels.', stage='animation3d-gltf')
        require(target['kind'] == 'bone' and target['property'] in ('translation', 'rotation', 'scale'),
                'ANIMATION_GLTF_TARGET', 'Only registered bone transform channels are exported.', stage='animation3d-gltf')
        registry.resolve(target)
        require(track['keys'], 'ANIMATION_GLTF_KEYS', 'An enabled channel needs at least one key.', stage='animation3d-gltf')
        channel_key = (target['bone_id'], target['property'])
        require(channel_key not in used_targets, 'ANIMATION_GLTF_DUPLICATE',
                'A native clip cannot contain duplicate bone channels.', stage='animation3d-gltf')
        used_targets.add(channel_key)
        modes = [key.get('interpolation', 'quaternion-slerp' if track['value_type'] == 'quaternion' else 'linear')
                 for key in track['keys']]
        require(len(set(modes)) == 1, 'ANIMATION_GLTF_MIXED_INTERPOLATION',
                'One glTF sampler cannot mix interpolation modes.', stage='animation3d-gltf')
        mode = modes[0]
        require(mode in ('step', 'linear', 'hermite', 'quaternion-slerp'),
                'ANIMATION_GLTF_INTERPOLATION', 'Interpolation mode is not supported.', stage='animation3d-gltf')
        seconds_exact = [frame_position(key['time']) / rate_value for key in track['keys']]
        times = np.asarray([float(value) for value in seconds_exact], dtype=np.float32)
        require(np.isfinite(times).all() and (len(times) < 2 or np.all(np.diff(times) > 0)),
                'ANIMATION_GLTF_TIME_COLLISION', 'Distinct key times collide after float32 conversion.', stage='animation3d-gltf')
        values = [key['value'] if isinstance(key['value'], list) else [key['value']] for key in track['keys']]
        interpolation = {'step': 'STEP', 'linear': 'LINEAR', 'quaternion-slerp': 'LINEAR',
                         'hermite': 'CUBICSPLINE'}[mode]
        path = target['property']
        native = dict(schema_version=1, target=target['bone_id'], path=path, times=times.astype(float).tolist(),
                      values=deepcopy(values), interpolation=interpolation)
        if mode == 'hermite':
            factor = float(rate_value)
            zero = [0.0] * len(values[0])
            def tangent(key, name):
                value = key.get(name, zero)
                components = value if isinstance(value, list) else [value]
                return [float(x) * factor for x in components]
            native['in_tangents'] = [tangent(key, 'in_tangent') for key in track['keys']]
            native['out_tangents'] = [tangent(key, 'out_tangent') for key in track['keys']]
        native_tracks.append(native)

    require(native_tracks, 'ANIMATION_GLTF_CHANNELS', 'Clip contains no enabled bone channels.', stage='animation3d-gltf')
    duration = float(Fraction(clip['duration_frames'], 1) / rate_value)
    native_clip = dict(schema_version=1, kind='hatch-3d-animation', id=clip['id'], version=clip['version'],
                       rig_id=rig.manifest['id'], skeleton_version=rig.skeleton['version'], duration=duration,
                       fps=max(1, min(60, round(float(rate_value)))), loop=clip['loop_mode'] == 'loop',
                       tracks=native_tracks, events=[], contacts=[], root_motion='in-place',
                       interruptible=False, reduced_motion_pose='neutral',
                       provenance=dict(schema_version=1, tool_version='1.0.0',
                       operation='Animation3D glTF channel compilation', created_at='1970-01-01T00:00:00Z',
                       input_hashes={}, ancestry=[]))
    detached = deepcopy(rig)
    detached.clips = {native_clip['id']: native_clip}
    from rig_animation import validate_animation
    validate_animation(detached, native_clip)
    return detached
