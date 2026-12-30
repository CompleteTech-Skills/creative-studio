"""Assemble production cast and clip records from aligned RGBA frame renders."""
from __future__ import annotations

import hashlib
import io
import math

from PIL import Image

from production_contracts import validate_cast, validate_clip

_SOCKET_COMPONENTS = {'hand': ('limb', 'grip'), 'head': ('head', 'head'), 'grip': ('accessory', 'grip')}
_CHANNELS = ('action', 'pose', 'viewpoint', 'facing', 'expression', 'intensity',
             'gaze', 'mouth', 'hand', 'costume', 'prop_state', 'contact')


def _portable_path(value):
    if (not isinstance(value, str) or not value or len(value) > 1024 or '\\' in value
            or value.startswith('/') or ':' in value
            or any(part in ('', '.', '..') for part in value.split('/'))):
        raise ValueError('frame path must be a portable relative path')
    return value


def _track_keys(track, count, name):
    if (not isinstance(track, dict) or track.get('interpolation') not in ('step', 'linear')
            or not isinstance(track.get('keys'), list) or len(track['keys']) != count):
        raise ValueError('socket sample count must match image count: ' + name)
    keys = track['keys']
    if any(not isinstance(key, dict) or type(key.get('frame')) is not int or key['frame'] != i
           for i, key in enumerate(keys)):
        raise ValueError('socket frame identities must match image frame identities: ' + name)
    if any(not isinstance(key.get('value'), list) or len(key['value']) != 2
           or any(type(value) not in (int, float) or not math.isfinite(value)
                  or abs(value) > 100000 for value in key['value']) for key in keys):
        raise ValueError('socket values must be pixel coordinate pairs: ' + name)
    return keys


def build_cast_clip_records(frames, socket_result, *, cast_id='bridge-cast',
                            character_id='bridge-character', clip_id='bridge-motion', version='1.0.0'):
    """Return schema-validated cast and clip records and PNG bytes for local assembly.

    ``frames`` contains ordered mappings with integer ``frame``, portable relative
    ``path``, decoded ``PIL.Image`` RGBA artwork, and an optional common ``pivot``.
    The socket result is the complete output of ``project_socket_tracks``. No files
    are written.
    """
    if not isinstance(frames, (list, tuple)) or not frames:
        raise ValueError('frames must be a nonempty sequence')
    if not isinstance(socket_result, dict) or type(socket_result.get('fixture')) is not bool:
        raise ValueError('socket result must include its source fixture flag')
    fps = socket_result.get('fps')
    if (not isinstance(fps, dict) or set(fps) != {'numerator', 'denominator'}
            or any(type(fps[key]) is not int for key in fps)
            or not 1 <= fps['numerator'] <= 240000 or not 1 <= fps['denominator'] <= 10000
            or fps['numerator'] > 60 * fps['denominator']):
        raise ValueError('invalid integer frame cadence')
    tracks = socket_result.get('tracks')
    if not isinstance(tracks, dict) or not tracks or set(tracks) - set(_SOCKET_COMPONENTS):
        raise ValueError('socket tracks must contain supported sockets')
    count = len(frames)
    fixture = socket_result['fixture']
    provenance = {'kind': 'fixture' if fixture else 'import',
                  'origin': 'supplied aligned RGBA frame renders', 'fixture': fixture}
    inventory, identities, dimensions, pivot, paths = [], [], None, None, set()
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict) or type(frame.get('frame')) is not int or frame['frame'] != index:
            raise ValueError('frame identities must be consecutive integers starting at zero')
        path = _portable_path(frame.get('path'))
        if path in paths:
            raise ValueError('frame image paths must be unique')
        paths.add(path)
        image = frame.get('image')
        if not isinstance(image, Image.Image) or image.mode != 'RGBA':
            raise ValueError('each frame requires a decoded RGBA image')
        if dimensions is None:
            dimensions = list(image.size)
        elif list(image.size) != dimensions:
            raise ValueError('frame image dimensions must be consistent')
        frame_pivot = frame.get('pivot', [dimensions[0] / 2, dimensions[1] / 2])
        if (not isinstance(frame_pivot, (list, tuple)) or len(frame_pivot) != 2
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in frame_pivot)
                or not all(0 <= frame_pivot[i] <= dimensions[i] for i in range(2))):
            raise ValueError('frame pivot must be a finite point inside the image viewport')
        frame_pivot = list(frame_pivot)
        if pivot is None:
            pivot = frame_pivot
        elif frame_pivot != pivot:
            raise ValueError('frame pivots must be consistent')
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        data = buffer.getvalue()
        inventory.append({'path': path, 'sha256': hashlib.sha256(data).hexdigest(),
                          'size': list(dimensions), 'provenance': dict(provenance), 'bytes': data})
        identities.append(index)
    for name, track in tracks.items():
        _track_keys(track, count, name)
    if socket_result.get('out_of_frame'):
        raise ValueError('out-of-frame socket positions cannot be assembled')

    width, height = dimensions
    drawings = {'frame-000': {'viewpoint': 'front', 'costume': 'default',
                              'image': {key: value for key, value in inventory[0].items() if key != 'bytes'},
                              'alpha': 'straight'}}
    root_anchors = {}
    components = [{'id': 'body', 'role': 'body', 'parent': None, 'parent_anchor': None,
                   'pivot': pivot, 'offset': [0, 0], 'anchors': root_anchors,
                   'z': 0, 'drawings': drawings, 'default_drawing': 'frame-000', 'visible': True}]
    component_tracks = {}
    for name, track in sorted(tracks.items()):
        role, anchor = _SOCKET_COMPONENTS[name]
        keys = _track_keys(track, count, name)
        root_anchors[name] = [0, 0]
        image_ref = {key: value for key, value in inventory[0].items() if key != 'bytes'}
        components.append({'id': name, 'role': role, 'parent': 'body', 'parent_anchor': name,
                           'pivot': [0, 0], 'offset': [0, 0], 'anchors': {anchor: [0, 0]}, 'z': 1,
                           'drawings': {'socket': {'viewpoint': 'front', 'costume': 'default',
                                                   'image': image_ref, 'alpha': 'straight'}},
                           'default_drawing': 'socket', 'visible': False})
        component_tracks[name] = {'offset': {'interpolation': track['interpolation'],
                                              'keys': [{'frame': key['frame'], 'value': list(key['value'])}
                                                       for key in keys]}}
    character_key = character_id + '@' + version
    character = {'id': character_id, 'version': version, 'name': 'Projected frame character',
                 'dimensions': {'width': width, 'height': height}, 'relative_scale': 1,
                 'identity': {'proportions': {}, 'palette': {}, 'materials': [], 'markings': [],
                              'asymmetries': [], 'allowed_facings': ['front'], 'forbid_mirror': True},
                 'views': ['front'], 'components': components,
                 'costumes': [{'id': 'default', 'differences': [],
                               'drawings': {'body': 'frame-000', **{name: 'socket' for name in tracks}}}],
                 'capabilities': {name: [] for name in _CHANNELS}, 'provenance': provenance}
    cast = {'schema_version': 1, 'kind': 'cast', 'id': cast_id, 'version': version,
            'fixture': fixture, 'characters': [character], 'props': []}
    clip = {'schema_version': 1, 'kind': 'clip', 'id': clip_id, 'version': version,
            'character': character_key, 'viewpoint': 'front', 'facing': 'front',
            'start_pose': 'start', 'end_pose': 'end', 'duration_frames': count,
            'mode': 'once', 'completion': 'hold',
            'root': {'offset': {'interpolation': 'step', 'keys': [{'frame': 0, 'value': [0, 0]}]}},
            'tracks': {'body': component_tracks}, 'contacts': [], 'events': [],
            'entry_points': [{'frame': 0, 'pose': 'start'}],
            'exit_points': [{'frame': count - 1, 'pose': 'end'}],
            'interpolation': {'max_frames': 0, 'max_offset_per_frame': 256,
                              'max_rotation_per_frame': 180},
            'interruptions': {'policy': 'never', 'frames': [], 'cancel_pose': 'start',
                              'max_transition_frames': 0},
            'displacement': [0, 0], 'requirements': {name: [] for name in _CHANNELS},
            'full_frames': [{'start_frame': index, 'end_frame': index + 1,
                             'image': {key: value for key, value in inventory[index].items() if key != 'bytes'},
                             'pivot': pivot, 'viewpoint': 'front'}
                            for index in identities]}
    validate_cast(cast, fixture=fixture)
    validate_clip(clip, {character_key: character})
    return {'cast': cast, 'clip': clip, 'images': inventory, 'fps': dict(fps)}
