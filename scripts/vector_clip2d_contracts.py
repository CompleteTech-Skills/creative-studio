"""2D vector puppet clip v1 contract: keyframes on the bones and shape keys of one rig.

Validation checks shape, bounds, key order and easing, and, when a rig is given, that
every bone and shape key exists. It samples no curve, morphs no path and writes no
Lottie file. Importing this module loads only the standard library.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
import unicodedata

from animation3d_time import MAX_FRAMES, TICKS_PER_FRAME, rate
from rig_contracts import arr, obj, ref
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
CLIP, RIG = 'vector-puppet-clip', 'vector-puppet-rig'
EASING_MODES = ('hold', 'linear', 'cubic-bezier')
# 4352 is four properties for each of 1024 bones and a weight for each of 256 shape keys.
LIMITS = dict(tracks=4352, keyframes=50_000, frame=MAX_FRAMES, translation=1e6, rotation=360_000, scale=1000,
              handle_value=1000, file_bytes=256 * 1024**2)
# Per property: the rig list that holds its target, its range, and its value at rest.
PROPERTIES = dict(
    translation=dict(target='bones', minimum=-LIMITS['translation'], maximum=LIMITS['translation'], rest=[0, 0]),
    rotation=dict(target='bones', minimum=-LIMITS['rotation'], maximum=LIMITS['rotation'], rest=0),
    scale=dict(target='bones', minimum=-LIMITS['scale'], maximum=LIMITS['scale'], rest=[1, 1]),
    opacity=dict(target='bones', minimum=0, maximum=1, rest=1),
    weight=dict(target='shape_keys', minimum=0, maximum=1, rest=0))
# Rounding allowed where an eased value touches the end of its range, relative to that range.
RANGE_TOLERANCE = 1e-9
_END = r'(?![\s\S])'


def _nullable(schema):
    # Unlike anyOf, this lets an error point at the field inside the object.
    return dict(schema, type=[schema['type'], 'null'])


@lru_cache(maxsize=1)
def _definitions():
    identifier = dict(type='string', pattern=r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}' + _END)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)' + _END)
    # Relative and slash-separated. No component ends in a dot or space, which also excludes "." and "..".
    character = r'[^/\\:<>"|?*\x00-\x1f\x7f\ud800-\udfff'
    component = character + ']*' + character + r' .]'
    path = dict(type='string', minLength=1, maxLength=1024,
                pattern='^(?!~)' + component + '(?:/' + component + ')*' + _END)
    file = obj(dict(path=path, sha256=dict(type='string', pattern='^[0-9a-f]{64}' + _END),
                    bytes=dict(type='integer', minimum=1, maximum=LIMITS['file_bytes'])))
    handle = _nullable(obj(dict(
        time=dict(type='number', minimum=0, maximum=1),
        value=dict(type='number', minimum=-LIMITS['handle_value'], maximum=LIMITS['handle_value']))))
    keyframe = obj(dict(frame=dict(type='number', minimum=0, maximum=MAX_FRAMES),
                        value=dict(type=['number', 'array']), easing={'enum': [*EASING_MODES, None]},
                        handle_out=handle, handle_in=handle))

    def values(name):
        rule = PROPERTIES[name]
        number = dict(type='number', minimum=rule['minimum'], maximum=rule['maximum'])
        value = arr(number, 2, 2) if isinstance(rule['rest'], list) else number
        return {'if': dict(properties=dict(property={'const': name}), required=['property']),
                'then': dict(properties=dict(keyframes=dict(items=dict(properties=dict(value=value)))))}

    track = dict(obj(dict(target=identifier, property={'enum': list(PROPERTIES)},
                          keyframes=arr(keyframe, 1, LIMITS['keyframes']))),
                 allOf=[values(name) for name in PROPERTIES])
    fps = obj({name: dict(type='integer', minimum=1, maximum=1_000_000) for name in ('numerator', 'denominator')})
    fields = dict(schema_version=dict(type='integer', const=1), kind={'const': CLIP}, id=identifier, version=version,
                  rig=identifier, fps=fps, duration_frames=dict(type='integer', minimum=1, maximum=MAX_FRAMES),
                  tracks=arr(track, 0, LIMITS['tracks']))
    # The Model3D extension list: later work can attach payloads without a new version.
    clip = obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)),
               list(fields))
    # The part of a rig that a clip refers to. The rig's own contract checks the rest.
    named = dict(type='array', items=dict(type='object', properties=dict(id=identifier), required=['id']))
    rig = dict(type='object', properties=dict(schema_version=dict(type='integer', const=1), kind={'const': RIG},
                                              id=identifier, bones=named, shape_keys=named),
               required=['schema_version', 'kind', 'id', 'bones', 'shape_keys'])
    return dict(file=file, clip=clip, rig=rig)


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = deepcopy(_definitions())
    return {CLIP + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch ' + CLIP + ' v1',
        'description': 'Structural validation only; runtime also checks key order, easing, eased ranges and the rig.',
        '$defs': {'file': definitions['file']}, **definitions['clip']}}


def _check(condition, code, message, asset, **details):
    # Assets are JSON pointers: they show where the problem is without repeating a name from the document.
    require(condition, 'VECTOR_CLIP2D_' + code, message, asset=asset, stage='vector-clip2d', **details)


def _structure(value, schema, code):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('VECTOR_CLIP2D_DEPENDENCY', 'Install jsonschema from requirements-delivery.txt or '
                       'requirements-rig.txt for contract validation.', stage='vector-clip2d') from exc
    # JSON Schema calls 8.0 an integer; exporters need the JSON spelling to be one too.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    try:
        error = next(validators.extend(Draft202012Validator, type_checker=strict)(schema).iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError(code, 'A number is far outside its allowed range.', stage='vector-clip2d') from exc
    if error is None:
        return
    # Library messages repeat the rejected value or field name. Only a missing field's name comes from the schema.
    message, expected = 'This value is not valid here.', {error.validator: error.validator_value}
    if error.validator == 'required':
        message, expected = error.message, None
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', list(error.schema['properties'])
    raise RigError(code, message, stage='vector-clip2d', expected=expected,
                   asset=''.join(f'/{part}' for part in error.absolute_path))


def frame_ticks(frame):
    """Return a key's frame on the animation clock, rounded to the nearest tick with ties to even."""
    return round(frame * TICKS_PER_FRAME)


def _components(value):
    return value if isinstance(value, list) else [value]


def _easing_range(p1, p2):
    # The derivative divided by three is a*u² + 2*b*u + p1.
    a, b = 1 + 3 * p1 - 3 * p2, p2 - 2 * p1
    values = [0, 1]
    if a == 0:
        roots = (-p1 / (2 * b),) if b else ()
    else:
        discriminant = b * b - a * p1
        if discriminant <= 0:  # No change of direction.
            return 0, 1
        # Avoid subtracting nearly equal numbers when one root is close to zero.
        q = -b - math.copysign(math.sqrt(discriminant), b)
        roots = (q / a, p1 / q)
    for u in roots:
        if 0 < u < 1:
            values.append(3 * u * (1 - u) * ((1 - u) * p1 + u * p2) + u ** 3)
    return min(values), max(values)


def _track(track, last_tick, asset):
    rule, keys = PROPERTIES[track['property']], track['keyframes']
    slack = RANGE_TOLERANCE * (rule['maximum'] - rule['minimum'])
    previous = -1
    for index, key in enumerate(keys):
        where, tick = f'{asset}/keyframes/{index}', frame_ticks(key['frame'])
        _check(tick > previous, 'KEY_ORDER', 'Keyframes must be in increasing order, at least one tick apart.',
               where + '/frame')
        _check(tick <= last_tick, 'KEY_RANGE', 'A keyframe cannot come after the end of the clip.', where + '/frame')
        previous = tick
        final = index + 1 == len(keys)
        _check((key['easing'] is None) == final, 'EASING',
               'Every keyframe needs an easing to the next one, and the last keyframe has none.', where + '/easing')
        for name in ('handle_out', 'handle_in'):
            _check((key[name] is None) == (key['easing'] != 'cubic-bezier'), 'HANDLES',
                   'A cubic-bezier keyframe needs both handles; any other has none.', f'{where}/{name}')
        if key['easing'] == 'cubic-bezier':
            bounds = _easing_range(key['handle_out']['value'], key['handle_in']['value'])
            for start, end in zip(_components(key['value']), _components(keys[index + 1]['value'])):
                for y in bounds:
                    eased = start + y * (end - start)
                    _check(rule['minimum'] - slack <= eased <= rule['maximum'] + slack, 'EASED_RANGE',
                           'This easing takes the property outside its range.', where)


def file_references(value):
    """Yield (JSON pointer, file record) for every file a structurally valid clip declares."""
    for index, extension in enumerate(value.get('extensions', [])):
        yield f'/extensions/{index}/payload', extension['payload']


def _files(value):
    files, aliases = {}, {}
    for asset, item in file_references(value):
        path = item['path']
        try:
            portable = portable_name(path, profile='scene3d') == unicodedata.normalize('NFC', path)
        except RigError:
            portable = False
        _check(portable and aliases.setdefault(path.casefold(), path) == path, 'PATH',
               'Paths must be portable, use Unicode NFC and not differ only by letter case.', asset)
        _check(files.setdefault(path, item) == item, 'HASH_CONFLICT', 'Conflicting records for the same path.', asset)


def _count_keyframes(value):
    """Refuse too many keyframes before the much slower schema check looks at each one."""
    tracks = value.get('tracks')
    lists = [track.get('keyframes') for track in tracks if isinstance(track, dict)] if isinstance(tracks, list) else []
    count = sum(len(keys) for keys in lists if isinstance(keys, list))
    _check(count <= LIMITS['keyframes'], 'LIMIT', 'The clip has too many keyframes.', '/tracks',
           expected=LIMITS['keyframes'], observed=count)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read a declared file or resolve the rig."""
    finite_json(value)
    require(isinstance(value, dict) and value.get('kind') == CLIP, 'VECTOR_CLIP2D_KIND',
            'Expected a versioned 2D vector puppet clip.', stage='vector-clip2d', expected=CLIP)
    _count_keyframes(value)
    _structure(value, schemas()[CLIP + '.schema.json'], 'VECTOR_CLIP2D_SCHEMA')
    try:
        rate(value['fps'])
    except RigError as exc:
        raise RigError(exc.report['code'], exc.report['message'], stage='vector-clip2d', asset='/fps') from exc
    seen = set()
    for index, track in enumerate(value['tracks']):
        # The property also tells a bone from a shape key with the same ID.
        target = track['target'], track['property']
        _check(target not in seen, 'DUPLICATE', 'Two tracks drive the same property of the same target.',
               f'/tracks/{index}')
        seen.add(target)
        _track(track, value['duration_frames'] * TICKS_PER_FRAME, f'/tracks/{index}')
    _files(value)
    return value


def validate_against_rig(value, rig):
    """Also check that rig is the one the clip names and has every bone and shape key it drives.

    Only the rig's kind and IDs are read. This does not show that the rig itself is valid.
    """
    validate_contract(value)
    finite_json(rig)
    _structure(rig, _definitions()['rig'], 'VECTOR_CLIP2D_RIG')
    _check(value['rig'] == rig['id'], 'RIG_ID', 'The clip was made for another rig.', '/rig')
    known = {name: {item['id'] for item in rig[name]} for name in ('bones', 'shape_keys')}
    for index, track in enumerate(value['tracks']):
        name = PROPERTIES[track['property']]['target']
        _check(track['target'] in known[name], 'REFERENCE',
               'The rig has no such ' + ('bone.' if name == 'bones' else 'shape key.'), f'/tracks/{index}/target')
    return value


def pose_matrix(pivot, translation=(0, 0), rotation=0, scale=(1, 1)):
    """Return the SVG [a, b, c, d, e, f] that a pose puts between a bone's rest matrix and its artwork.

    It is translate(pivot + translation) x rotate(rotation) x scale(scale) x translate(-pivot).
    At rest it is exactly the identity.
    """
    (px, py), (tx, ty), (sx, sy) = pivot, translation, scale
    angle = math.radians(math.fmod(rotation, 360))
    cosine, sine = math.cos(angle), math.sin(angle)
    a, b, c, d = cosine * sx, sine * sx, -sine * sy, cosine * sy
    return [a, b, c, d, px + tx - (a * px + c * py), py + ty - (b * px + d * py)]
