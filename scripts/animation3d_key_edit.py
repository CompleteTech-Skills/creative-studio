"""Non-destructive exact-time key edits for validated Animation3D clips."""
from copy import deepcopy

from animation3d_contracts import KINDS, validate_contract
from animation3d_time import frame_position
from rig_errors import require


def _validated_clip(clip):
    require(isinstance(clip, dict) and clip.get('kind') == KINDS['clip'],
            'ANIMATION_KIND', 'Key edits require an animation_clip_3d.', stage='animation3d')
    validate_contract(clip)


def _track(clip, track_id):
    matches = [track for track in clip['tracks'] if track['id'] == track_id]
    require(len(matches) == 1, 'ANIMATION_REFERENCE', 'Track ID is missing or ambiguous.', stage='animation3d')
    return matches[0]


def _index_at(keys, time):
    position = frame_position(time)
    matches = [index for index, key in enumerate(keys) if frame_position(key['time']) == position]
    require(len(matches) <= 1, 'ANIMATION_DUPLICATE', 'Multiple keys occupy the requested time.', stage='animation3d')
    return matches[0] if matches else None


def _finish(clip):
    validate_contract(clip)
    return clip


def insert_key(clip, track_id, key, *, replace=False):
    """Insert a key, or replace its same-time key when replacement is explicit."""
    _validated_clip(clip)
    require(type(replace) is bool, 'ANIMATION_KEY_EDIT', 'replace must be a boolean.', stage='animation3d')
    require(isinstance(key, dict) and 'time' in key, 'ANIMATION_KEY_EDIT',
            'Inserted key must be an object with a time.', stage='animation3d')
    result = deepcopy(clip)
    keys = _track(result, track_id)['keys']
    index = _index_at(keys, key['time'])
    require(index is None or replace, 'ANIMATION_KEY_COLLISION',
            'A key already exists at this time; replacement must be explicit.', stage='animation3d')
    if index is None:
        keys.append(deepcopy(key))
    else:
        replacement = deepcopy(key)
        replacement['time'] = deepcopy(keys[index]['time'])
        keys[index] = replacement
    keys.sort(key=lambda item: frame_position(item['time']))
    return _finish(result)


def replace_key(clip, track_id, time, key):
    """Replace the key at ``time``; the replacement must retain that time."""
    _validated_clip(clip)
    require(isinstance(key, dict) and 'time' in key, 'ANIMATION_KEY_EDIT',
            'Replacement key must be an object with a time.', stage='animation3d')
    require(frame_position(time) == frame_position(key['time']),
            'ANIMATION_KEY_TIME', 'Replacement key time must match the addressed time.', stage='animation3d')
    result = deepcopy(clip)
    keys = _track(result, track_id)['keys']
    index = _index_at(keys, time)
    require(index is not None, 'ANIMATION_KEY_MISSING', 'Cannot replace a missing key.', stage='animation3d')
    keys[index] = deepcopy(key)
    return _finish(result)


def move_key(clip, track_id, from_time, to_time):
    """Move a key to an unoccupied exact time while preserving its controls."""
    _validated_clip(clip)
    result = deepcopy(clip)
    keys = _track(result, track_id)['keys']
    index = _index_at(keys, from_time)
    require(index is not None, 'ANIMATION_KEY_MISSING', 'Cannot move a missing key.', stage='animation3d')
    collision = _index_at(keys, to_time)
    require(collision is None or collision == index, 'ANIMATION_KEY_COLLISION',
            'A key already exists at the destination time.', stage='animation3d')
    keys[index]['time'] = deepcopy(to_time)
    keys.sort(key=lambda item: frame_position(item['time']))
    return _finish(result)


def remove_key(clip, track_id, time):
    """Remove a key only when doing so preserves all explicit Hermite controls."""
    _validated_clip(clip)
    result = deepcopy(clip)
    keys = _track(result, track_id)['keys']
    index = _index_at(keys, time)
    require(index is not None, 'ANIMATION_KEY_MISSING', 'Cannot remove a missing key.', stage='animation3d')
    key = keys[index]
    require(key.get('interpolation') != 'hermite' and not ({'in_tangent', 'out_tangent'} & set(key)),
            'ANIMATION_TANGENT', 'Removing this key would discard Hermite control data.', stage='animation3d')
    del keys[index]
    return _finish(result)
