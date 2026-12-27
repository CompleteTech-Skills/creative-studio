"""Reversible horizontal root motion for native clips.

The companion is a JSON-compatible value outside the clip schema. Its XZ keys
are absolute coordinates; displacement at a key is its coordinate minus the
first coordinate. Keeping absolute keys avoids rounding loss on restoration.
Tangents are derivatives per second, matching native cubic interpolation.
Contacts need time-varying target rebasing and are deliberately refused.
"""
from copy import deepcopy
import math

from rig_animation import validate_animation
from rig_errors import object_hash, require


def _root_track(rig, clip):
    return next((t for t in clip['tracks'] if t['target'] == rig.skeleton['root']
                 and t['path'] == 'translation'), None)


def _check_input(rig, clip, mode):
    require(not clip.get('contacts'), 'RIG_ROOT_MOTION_CONTACTS',
            'Root motion conversion does not support rebasing contacts.')
    validate_animation(rig, clip)
    require(clip['root_motion'] == mode, 'RIG_ROOT_MOTION_MODE',
            'Clip root motion mode does not match the requested conversion.')


def extract_root_motion(rig, clip):
    """Return (in-place clip, companion), preserving the initial XZ position."""
    _check_input(rig, clip, 'embedded')
    result = deepcopy(clip)
    track = _root_track(rig, result)
    companion = dict(version=1, rig_id=clip['rig_id'], clip_id=clip['id'],
                     root=rig.skeleton['root'], duration=clip['duration'], track=None)
    if track is not None:
        data = dict(times=deepcopy(track['times']), interpolation=track['interpolation'],
                    values=[[v[0], v[2]] for v in track['values']])
        for value in track['values']:
            value[0], value[2] = data['values'][0]
        if track['interpolation'] == 'CUBICSPLINE':
            for field in ('in_tangents', 'out_tangents'):
                data[field] = [[v[0], v[2]] for v in track[field]]
                for value in track[field]:
                    value[0] = value[2] = 0
        data['stationary_hash'] = object_hash(track)
        companion['track'] = data
    result['root_motion'] = 'in-place'
    validate_animation(rig, result)
    return result, companion


def restore_root_motion(rig, clip, companion):
    """Return an embedded clip using the companion from extraction.

    The stationary root track must be unchanged; this prevents applying timing
    or tangents to an unrelated or edited trajectory. Other channels may change.
    """
    _check_input(rig, clip, 'in-place')
    code = 'RIG_ROOT_MOTION_COMPANION'
    require(isinstance(companion, dict), code, 'Root motion companion must be an object.')
    require(companion.get('version') == 1 and companion.get('rig_id') == clip['rig_id']
            and companion.get('clip_id') == clip['id'] and companion.get('root') == rig.skeleton['root']
            and companion.get('duration') == clip['duration'] and 'track' in companion,
            code, 'Root motion companion does not match this clip.')
    result = deepcopy(clip)
    track = _root_track(rig, result)
    data = companion['track']
    require((track is None) == (data is None), code, 'Root translation track does not match companion.')
    if track is not None:
        require(isinstance(data, dict), code, 'Root motion track data must be an object.')
        require(data.get('stationary_hash') == object_hash(track)
                and data.get('times') == track['times']
                and data.get('interpolation') == track['interpolation'],
                code, 'Root translation track has changed since extraction.')
        fields = ['values'] + (['in_tangents', 'out_tangents'] if track['interpolation'] == 'CUBICSPLINE' else [])
        for field in fields:
            rows = data.get(field)
            require(isinstance(rows, list) and len(rows) == len(track['times'])
                    and all(isinstance(row, list) and len(row) == 2
                            and all(type(x) in (int, float) and math.isfinite(x) for x in row)
                            for row in rows), code, 'Invalid root motion samples or tangents.')
            for value, horizontal in zip(track[field], rows):
                value[0], value[2] = horizontal
        original = _root_track(rig, clip)['values'][0]
        require(data['values'][0] == [original[0], original[2]],
                code, 'Root motion origin does not match the in-place track.')
    result['root_motion'] = 'embedded'
    validate_animation(rig, result)
    return result
