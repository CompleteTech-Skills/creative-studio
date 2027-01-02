"""Reversible horizontal root motion for native clips.

The companion is a JSON-compatible value outside the clip schema. Its XZ keys
are absolute coordinates; displacement at a key is its coordinate minus the
first coordinate. Keeping absolute keys avoids rounding loss on restoration.
Tangents are derivatives per second, matching native cubic interpolation.
Contacts need time-varying target rebasing and are deliberately refused.
Fixed aim points also require rebasing when horizontal travel changes.
Travel on a limited root axis is refused because playback clamps it after
interpolation and loop accumulation. A root hinge that locks translation
and scale also prevents horizontal travel by restoring the rest translation.
Looping clips with net vertical travel are also refused: in-place playback
does not accumulate any cycle displacement.
Exact loop durations must keep the same cycle boundaries when saved as JSON.
"""
from copy import deepcopy
from decimal import Decimal
import math
from numbers import Integral, Number, Real

from rig_animation import evaluate_track, loop_seconds, validate_animation
from rig_errors import RigError, finite_json, object_hash, require


def _copy_clip_value(value):
    """Copy the clip with native numbers for JSON serialization and hashing."""
    if isinstance(value, dict):
        return {key: _copy_clip_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_clip_value(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    # Match evaluate_track for real scalars, including NumPy and Fraction.
    if isinstance(value, (Real, Decimal)):
        try:
            return float(value)
        except (OverflowError, ValueError) as error:
            raise RigError('RIG_NONFINITE', 'Clip number exceeds playback precision.') from error
    require(not isinstance(value, Number), 'RIG_SCHEMA', 'Clip numbers must be real.')
    return deepcopy(value)


def _root_track(rig, clip):
    return next((t for t in clip['tracks'] if t['target'] == rig.skeleton['root']
                 and t['path'] == 'translation'), None)


def _check_input(rig, clip, mode):
    require(not clip.get('contacts'), 'RIG_ROOT_MOTION_CONTACTS',
            'Root motion conversion does not support rebasing contacts.')
    validate_animation(rig, clip)
    require(clip['root_motion'] == mode, 'RIG_ROOT_MOTION_MODE',
            'Clip root motion mode does not match the requested conversion.')


def _has_travel(track, duration, axis):
    values = track['values']
    for i, end in enumerate(track['times'][1:]):
        if track['times'][i] >= duration:
            break
        if track['interpolation'] == 'STEP' and end > duration:
            break  # Validation tolerates keys just beyond the playback interval.
        if values[i][axis] != values[i + 1][axis]:
            return True
        # Equal endpoints can still enclose a cubic excursion.
        if track['interpolation'] == 'CUBICSPLINE':
            if track['out_tangents'][i][axis] or track['in_tangents'][i + 1][axis]:
                return True
    return False


def _check_embedded_track(rig, clip, track):
    if track is None:
        return
    constraints = rig.manifest.get('controllers', {}).get('constraints', [])
    if constraints:
        moving = {axis for axis in (0, 2) if _has_travel(track, float(clip['duration']), axis)}
        for c in constraints:
            # Playback prefers a bone target and checks the direction even at zero influence.
            if c['type'] == 'aim' and 'target' not in c:
                require(not moving, 'RIG_ROOT_MOTION_AIM',
                        'Horizontal root motion conversion cannot rebase fixed aim points.')
            if c['bone'] != rig.skeleton['root']:
                continue
            if c['type'] == 'translation':
                require(moving.isdisjoint(c.get('axes', [0, 1, 2])), 'RIG_ROOT_MOTION_LIMIT',
                        'Cannot convert root motion along a translation-limited axis.')
            elif c['type'] == 'hinge' and c.get('lock_translation_scale', False):
                require(not moving, 'RIG_ROOT_MOTION_LIMIT',
                        'Cannot convert horizontal root motion when a hinge locks root translation.')
    if clip['loop']:
        start = evaluate_track(track, 0)[1]
        end = evaluate_track(track, clip['duration'])[1]
        require(start == end, 'RIG_ROOT_MOTION_VERTICAL_LOOP',
                'Looping root motion with vertical travel cannot be converted safely.')


def extract_root_motion(rig, clip):
    """Return (in-place clip, companion), preserving the initial XZ position."""
    finite_json(clip)  # Bound recursion before copying numbers for schema comparisons.
    result = _copy_clip_value(clip)
    finite_json(result)
    _check_input(rig, clip, 'embedded')  # Validate original bounds before rounding.
    if clip['loop']:
        require(loop_seconds(clip['duration']) == loop_seconds(result['duration']),
                'RIG_ROOT_MOTION_DURATION', 'Loop duration loses precision in JSON.')
    track = _root_track(rig, result)
    _check_embedded_track(rig, result, track)
    companion = dict(version=1, rig_id=clip['rig_id'], clip_id=clip['id'],
                     root=rig.skeleton['root'], duration=result['duration'], track=None)
    if track is not None:
        data = dict(times=track['times'].copy(), interpolation=track['interpolation'],
                    values=[[v[0], v[2]] for v in track['values']])
        x, z = data['values'][0]
        track['values'] = [[x, v[1], z] for v in track['values']]
        if track['interpolation'] == 'CUBICSPLINE':
            for field in ('in_tangents', 'out_tangents'):
                data[field] = [[v[0], v[2]] for v in track[field]]
                track[field] = [[0, v[1], 0] for v in track[field]]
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
                            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                    and math.isfinite(x) for x in row)
                            for row in rows), code, 'Invalid root motion samples or tangents.')
            source_rows = _root_track(rig, clip)[field]
            track[field] = [[horizontal[0], value[1], horizontal[1]]
                            for value, horizontal in zip(source_rows, rows)]
        original = _root_track(rig, clip)['values'][0]
        require(data['values'][0] == [original[0], original[2]],
                code, 'Root motion origin does not match the in-place track.')
    _check_embedded_track(rig, result, track)
    result['root_motion'] = 'embedded'
    validate_animation(rig, result)
    return result
