"""Lightweight version-one contracts for NLA curves and timelines."""
from copy import deepcopy
from functools import lru_cache

from rig_contracts import arr, obj
from rig_errors import RigError, finite_json, require

MAX_TRACKS = 256
MAX_STRIPS = 4096
MAX_KEYS = 4096
MAX_RECORDS = MAX_KEYS
KINDS = ('nla-fcurve', 'nla-timeline')
LIMITS = dict(tracks=MAX_TRACKS, strips_per_track=MAX_STRIPS, keys=MAX_KEYS)
HANDLE_MODES = ('AUTO_CLAMPED', 'VECTOR', 'FREE', 'ALIGNED')
EXTRAPOLATIONS = ('HOLD', 'CYCLE', 'CYCLE_OFFSET', 'PING_PONG')
BLEND_MODES = ('REPLACE', 'ADD', 'MULTIPLY')


@lru_cache(maxsize=1)
def _definitions():
    number = {'type': 'number', 'minimum': -1e9, 'maximum': 1e9}
    frame = {'type': 'integer', 'minimum': 0, 'maximum': 10_000_000}
    positive = {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1e9}
    unit = {'type': 'number', 'minimum': 0, 'maximum': 1}
    point = obj(dict(frame=number, value=number))
    key = obj(dict(frame=frame, value=number, handle_left=point, handle_right=point,
                   handle_mode={'enum': list(HANDLE_MODES)}), ['frame', 'value', 'handle_left', 'handle_right', 'handle_mode'])
    fcurve = obj(dict(schema_version={'const': 1}, kind={'const': 'nla-fcurve'},
                      keys=arr(key, 0, MAX_KEYS), extrapolation={'enum': list(EXTRAPOLATIONS)}))
    strip = obj(dict(clip_id={'type': 'string', 'minLength': 1, 'maxLength': 128},
                     start_frame=frame, end_frame=frame, scale=positive,
                     repeat=positive, blend_in_frames=frame, blend_out_frames=frame,
                     blend_mode={'enum': list(BLEND_MODES)}, influence=unit, muted={'type': 'boolean'}))
    track = obj(dict(id={'type': 'string', 'minLength': 1, 'maxLength': 128},
                     strips=arr(strip, 0, MAX_STRIPS)))
    timeline = obj(dict(schema_version={'const': 1}, kind={'const': 'nla-timeline'},
                        tracks=arr(track, 0, MAX_TRACKS)))
    return {'nla-fcurve': fcurve, 'nla-timeline': timeline}


def schemas():
    """Return fresh Draft 2020-12 schemas keyed by their public file names."""
    return {kind + '.schema.json': {'$schema': 'https://json-schema.org/draft/2020-12/schema',
            'title': 'NLA ' + kind + ' v1', **deepcopy(schema)}
            for kind, schema in _definitions().items()}


def _bad(condition, code, message, where, **details):
    require(condition, code, message, asset=where, stage='nla', **details)


def _shape(value):
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise RigError('NLA_DEPENDENCY', 'Install requirements-rig.txt for contract validation.', stage='nla') from exc
    kind = value.get('kind') if isinstance(value, dict) else None
    schema = _definitions().get(kind)
    _bad(schema is not None, 'NLA_KIND', 'Expected an nla-fcurve or nla-timeline document.', '/')
    error = next(Draft202012Validator(schema).iter_errors(value), None)
    _bad(error is None, 'NLA_SCHEMA', error.message if error else 'Invalid document.', '/' + '/'.join(map(str, error.absolute_path)) if error else '/')


def validate_contract(value):
    """Validate structure and timeline relationships without changing caller data."""
    _bad(isinstance(value, dict), 'NLA_SCHEMA', 'Document must be an object.', '/')
    finite_json(value)
    _shape(value)
    if value['kind'] == 'nla-fcurve':
        previous = None
        for i, key in enumerate(value['keys']):
            _bad(previous is None or key['frame'] > previous, 'NLA_KEY_ORDER',
                 'Key frames must be strictly increasing; repeated frames are rejected.', f'/keys/{i}/frame')
            previous = key['frame']
        return value
    seen = set()
    for ti, track in enumerate(value['tracks']):
        _bad(track['id'] not in seen, 'NLA_TRACK_ID', 'Track IDs must be unique.', f'/tracks/{ti}/id')
        seen.add(track['id'])
        active = []
        strip_count = 0
        for si, strip in enumerate(track['strips']):
            strip_count += 1
            _bad(strip_count <= MAX_STRIPS, 'NLA_LIMIT', 'Track has too many strip records.', f'/tracks/{ti}/strips/{si}')
            where = f'/tracks/{ti}/strips/{si}'
            start, end = strip['start_frame'], strip['end_frame']
            _bad(end > start, 'NLA_STRIP_RANGE', 'Strip end_frame must be after start_frame.', where)
            _bad(strip['blend_in_frames'] + strip['blend_out_frames'] <= end - start,
                 'NLA_BLEND_RANGE', 'Blend lengths must fit within the strip range.', where)
            if not strip['muted'] and strip['influence'] > 0:
                for other_start, other_end, influence, other_where in active:
                    overlap = start < other_end and other_start < end
                    _bad(not (overlap and strip['influence'] != influence), 'NLA_WEIGHT_CONFLICT',
                         'Overlapping active strips on one track must have matching influence.', where,
                         expected=influence, observed=strip['influence'])
                active.append((start, end, strip['influence'], where))
    return value
