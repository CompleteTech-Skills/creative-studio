"""Additive NLA v1 contracts: Bezier F-curves and layered strip timelines.

Validation checks shape, bounds and local consistency. It samples no curve, blends
no strip and resolves no clip. Importing this module loads only the standard library.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import unicodedata

from animation3d_time import MAX_FRAMES, TICKS_PER_FRAME, rate
from model3d_contracts import IDENTIFIER_PATTERN, schemas as model3d_schemas
from rig_contracts import DEFAULT_LIMITS, arr, obj, ref
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
KINDS = {name: 'nla-' + name for name in ('fcurve', 'timeline')}
LIMITS = {'keyframes': DEFAULT_LIMITS['keyframes'], 'tracks': 128, 'strips_per_track': 4096,
          'frame': MAX_FRAMES, 'value': 1e9}
# The first two are computed from neighboring keys; the last two are authored.
COMPUTED_HANDLES = ('AUTO_CLAMPED', 'VECTOR')
HANDLE_MODES = (*COMPUTED_HANDLES, 'FREE', 'ALIGNED')
EXTRAPOLATION_MODES = ('HOLD', 'CYCLE', 'CYCLE_OFFSET', 'PING_PONG')
BLEND_MODES = ('REPLACE', 'ADD', 'MULTIPLY')
# One subframe tick of the animation clock. It also covers rounding at the largest
# frame and value, so authored decimals such as 1/3 compare as intended.
TOLERANCE = 1 / TICKS_PER_FRAME


@lru_cache(maxsize=1)
def _definitions():
    # One portable path and digest contract rather than an independent policy.
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')
    frame = dict(type='number', minimum=-MAX_FRAMES, maximum=MAX_FRAMES)
    span = dict(type='number', minimum=0, maximum=2 * MAX_FRAMES)
    value = dict(type='number', minimum=-LIMITS['value'], maximum=LIMITS['value'])

    def document(name, fields):
        fields = dict(schema_version={'const': 1}, kind={'const': KINDS[name]},
                      id=identifier, version=version, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)),
                   list(fields))

    handle = {'anyOf': [obj(dict(frame=frame, value=value)), {'type': 'null'}]}
    keyframe = obj(dict(frame=frame, value=value, handle_left=handle, handle_right=handle,
                        handle_mode={'enum': list(HANDLE_MODES)}))
    extrapolation = {'enum': list(EXTRAPOLATION_MODES)}
    fcurve = document('fcurve', dict(keyframes=arr(keyframe, 1, LIMITS['keyframes']),
                                     extrapolation_before=extrapolation, extrapolation_after=extrapolation))
    strip = obj(dict(clip_id=identifier, start_frame=frame, end_frame=frame,
                     scale=dict(type='number', minimum=.001, maximum=1000),
                     repeat=dict(type='number', minimum=.001, maximum=MAX_FRAMES),
                     blend_in_frames=span, blend_out_frames=span, blend_mode={'enum': list(BLEND_MODES)},
                     influence=dict(type='number', minimum=0, maximum=1), muted=dict(type='boolean')))
    fps = obj({name: dict(type='integer', minimum=1, maximum=1_000_000) for name in ('numerator', 'denominator')})
    timeline = document('timeline', dict(fps=fps, tracks=arr(
        obj(dict(id=identifier, strips=arr(strip, 0, LIMITS['strips_per_track']))), 1, LIMITS['tracks'])))
    return dict(file=file, documents={'fcurve': fcurve, 'timeline': timeline})


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = deepcopy(_definitions())
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch NLA ' + name + ' v1',
        'description': 'Structural validation only; runtime checks key order, handles, blends and overlaps.',
        '$defs': {'file': deepcopy(definitions['file'])}, **definitions['documents'][name]}
        for name, kind in KINDS.items()}


def _aligned(left, right):
    """Whether two key-to-handle offsets form one line, within TOLERANCE per coordinate."""
    (left_frame, left_value), (right_frame, right_value) = left, right
    cross = left_frame * right_value - left_value * right_frame
    values = abs(left_value) + abs(right_value)
    # Offsets point forward in time, so only vertical handles could still fold back.
    return (abs(cross) <= TOLERANCE * (left_frame + right_frame + values) and
            left_value * right_value >= -TOLERANCE * values)


def _fcurve(value):
    keys = value['keyframes']
    require(len(keys) > 1 or value['extrapolation_before'] == value['extrapolation_after'] == 'HOLD',
            'NLA_EXTRAPOLATION', 'A cycle needs at least two keyframes.', asset='/keyframes', stage='nla')
    for index, key in enumerate(keys):
        path, frame = '/keyframes/' + str(index), key['frame']
        previous = keys[index - 1]['frame'] if index else None
        following = keys[index + 1]['frame'] if index + 1 < len(keys) else None
        require(previous is None or frame - previous > TOLERANCE, 'NLA_KEY_ORDER',
                'Keyframes must be in increasing order, more than one subframe tick apart.',
                asset=path, stage='nla', expected=previous, observed=frame)
        computed = key['handle_mode'] in COMPUTED_HANDLES
        left, right = key['handle_left'], key['handle_right']
        require((left is None) == (right is None) == computed, 'NLA_HANDLE_MODE',
                'FREE and ALIGNED keys need both handles; AUTO_CLAMPED and VECTOR handles are computed '
                'and must be null.', asset=path, stage='nla', observed=key['handle_mode'])
        if computed:
            continue
        # With both inner handles inside their segment, time never runs backward along it.
        require((previous is None or previous <= left['frame']) and left['frame'] <= frame <= right['frame'] and
                (following is None or right['frame'] <= following), 'NLA_HANDLE_TIME',
                'Handles must stay on their side of the key and within the neighboring keys.',
                asset=path, stage='nla')
        require(key['handle_mode'] != 'ALIGNED' or
                _aligned((frame - left['frame'], key['value'] - left['value']),
                         (right['frame'] - frame, right['value'] - key['value'])),
                'NLA_HANDLE_ALIGNMENT', 'ALIGNED handles must form one straight line through the key.',
                asset=path, stage='nla')


def _timeline(value):
    rate({name: int(term) for name, term in value['fps'].items()})
    names = [track['id'] for track in value['tracks']]
    require(len(names) == len(set(names)), 'NLA_DUPLICATE', 'Track IDs must be unique.', asset='/tracks', stage='nla')
    for track_index, track in enumerate(value['tracks']):
        active = []
        for index, strip in enumerate(track['strips']):
            path = f'/tracks/{track_index}/strips/{index}'
            length = strip['end_frame'] - strip['start_frame']
            require(length > TOLERANCE, 'NLA_STRIP_RANGE', 'A strip must end after it starts.', asset=path, stage='nla')
            blended = strip['blend_in_frames'] + strip['blend_out_frames']
            require(blended <= length + TOLERANCE, 'NLA_BLEND_RANGE', 'Blend-in and blend-out must fit inside the strip.',
                    asset=path, stage='nla', expected=length, observed=blended)
            if not strip['muted']:
                active.append((strip['start_frame'], strip['end_frame'], path, strip))
        # Blends fit inside their strip, so checking neighbors also rules out a third strip.
        active.sort(key=lambda item: item[:2])
        for (_, _, other, earlier), (_, _, path, later) in zip(active, active[1:]):
            overlap = earlier['end_frame'] - later['start_frame']
            if overlap <= TOLERANCE:
                continue
            crossfade = (earlier['start_frame'] < later['start_frame'] and earlier['end_frame'] < later['end_frame'] and
                         earlier['blend_mode'] == later['blend_mode'] and
                         min(earlier['blend_out_frames'], later['blend_in_frames']) >= overlap - TOLERANCE)
            require(crossfade, 'NLA_STRIP_OVERLAP',
                    'Strips on one track may overlap only as a crossfade: same blend mode, with the blend-out of the '
                    'earlier strip and the blend-in of the later one covering the whole overlap.',
                    asset=path, stage='nla', expected=overlap, observed=dict(overlaps=other))


_SEMANTICS = {'fcurve': _fcurve, 'timeline': _timeline}


def validate_contract(value):
    """Validate strict shape and local consistency; never read files or evaluate motion."""
    finite_json(value)
    name = next((name for name, kind in KINDS.items() if isinstance(value, dict) and value.get('kind') == kind), None)
    require(name is not None, 'NLA_KIND', 'Expected a versioned NLA document.', stage='nla',
            expected=list(KINDS.values()))
    try:
        from jsonschema import Draft202012Validator
        schema = schemas()[KINDS[name] + '.schema.json']  # The shared Model3D file record loads Pillow.
    except ImportError as exc:
        raise RigError('NLA_DEPENDENCY', 'Install Pillow and requirements-rig.txt for contract validation.',
                       stage='nla') from exc
    try:
        error = next(Draft202012Validator(schema).iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the message.
        raise RigError('NLA_SCHEMA', 'A number is far outside its allowed range.', stage='nla') from exc
    if error:
        raise RigError('NLA_SCHEMA', error.message[:2048], stage='nla',
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    _SEMANTICS[name](value)
    files, aliases = {}, {}
    for item in (extension['payload'] for extension in value.get('extensions', [])):
        path = portable_name(item['path'])
        alias = unicodedata.normalize('NFC', path).casefold()
        require(path == unicodedata.normalize('NFC', path) and aliases.setdefault(alias, path) == path,
                'NLA_PATH', 'Paths must use Unicode NFC and must not case-collide.', asset=path, stage='nla')
        require(files.setdefault(path, item) == item, 'NLA_HASH_CONFLICT', 'Conflicting records for the same path.',
                asset=path, stage='nla')
    return value
