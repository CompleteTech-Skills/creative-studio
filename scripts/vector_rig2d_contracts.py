"""2D vector rig v1 contracts: puppet rigs, Lottie export profiles and 9-slice UI packs.

Validation checks shape, bounds and references inside one document. It parses no
SVG, moves no bone, writes no Lottie file and draws no pixel. Importing this module
loads only the standard library.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
from pathlib import PurePosixPath
import unicodedata

from animation3d_time import rate
from rig_contracts import arr, obj, ref
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
RIG, PROFILE, NINE_SLICE = KINDS = ('vector-puppet-rig', 'lottie-export-profile', 'nine-slice-ui-pack')
COORDINATES = dict(x='right', y='down', unit='svg-user-unit', matrix='svg-abcdef')
PIVOT_SOURCES = ('authored', 'svg-attribute', 'decomposition', 'bounds-center')
VERTEX_MODES = ('corner', 'smooth')
STROKE_WIDTH_MODES = ('transform', 'uniform', 'fixed')
# What an SVG can hold and this rig cannot. A binder lists what it left out.
OMITTED_FEATURES = ('blend-mode', 'clip-path', 'dash-pattern', 'filter', 'gradient', 'group-opacity', 'image',
                    'marker', 'mask', 'paint-order', 'pattern', 'text', 'unsupported-feature')
LAYER_MODES = ('per-bone', 'per-path')
EASING_MODES = ('hold', 'linear', 'cubic-bezier')
UNSUPPORTED_FEATURE_POLICIES = ('reject',)
NINE_SLICE_SUFFIXES = {'svg': '.svg', 'png': '.png'}
SIDES = ('left', 'top', 'right', 'bottom')
LIMITS = dict(bones=1024, paths=4096, subpaths=1024, vertices=50_000, shape_keys=256, coordinate=1e6,
              frames=1024, scales=8, scale=16, pixels_per_side=16384, pixels=2**26, file_bytes=256 * 1024**2)
# Sine of the largest bend at a smooth vertex, about half a degree. SVG files round coordinates.
SMOOTH_TOLERANCE = .01
# Smallest |determinant| of a bone matrix, relative to the sum of its squared terms.
FLAT_TOLERANCE = 1e-9
_END = r'(?![\s\S])'


def _nullable(schema):
    return {'anyOf': [schema, {'type': 'null'}]}


@lru_cache(maxsize=1)
def _definitions():
    identifier = dict(type='string', pattern=r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}' + _END)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)' + _END)
    label = dict(type='string', minLength=1, maxLength=1024,
                 pattern=r'^[^\x00-\x1f\x7f\ud800-\udfff]+' + _END)
    # Relative and slash-separated. No component ends in a dot or space, which also excludes "." and "..".
    character = r'[^/\\:<>"|?*\x00-\x1f\x7f\ud800-\udfff'
    component = character + ']*' + character + r' .]'
    path = dict(type='string', minLength=1, maxLength=1024,
                pattern='^(?!~)' + component + '(?:/' + component + ')*' + _END)
    file = obj(dict(path=path, sha256=dict(type='string', pattern='^[0-9a-f]{64}' + _END),
                    bytes=dict(type='integer', minimum=1, maximum=LIMITS['file_bytes'])))
    number = dict(type='number', minimum=-LIMITS['coordinate'], maximum=LIMITS['coordinate'])
    positive = dict(type='number', exclusiveMinimum=0, maximum=LIMITS['coordinate'])
    fraction = dict(type='number', minimum=0, maximum=1)
    pixels = dict(type='integer', minimum=1, maximum=LIMITS['pixels_per_side'])
    point = arr(number, 2, 2)

    def document(kind, fields):
        fields = dict(schema_version=dict(type='integer', const=1), kind={'const': kind},
                      id=identifier, version=version, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)),
                   list(fields))

    vertex = obj(dict(point=point, handle_in=point, handle_out=point, mode={'enum': list(VERTEX_MODES)}))
    outline = arr(obj(dict(closed=dict(type='boolean'), vertices=arr(vertex, 2, LIMITS['vertices']))),
                  1, LIMITS['subpaths'])
    color = dict(type='string', pattern='^#[0-9a-fA-F]{6}' + _END)
    bone = obj(dict(id=identifier, parent=_nullable(identifier), svg_id=_nullable(label),
                    matrix=arr(number, 6, 6), pivot=point, pivot_source={'enum': list(PIVOT_SOURCES)}))
    shape = obj(dict(
        id=identifier, bone=identifier, svg_id=_nullable(label), outline=ref('outline'),
        fill=_nullable(obj(dict(color=color, opacity=fraction, rule={'enum': ['nonzero', 'evenodd']}))),
        stroke=_nullable(obj(dict(
            color=color, opacity=fraction, width=positive, width_mode={'enum': list(STROKE_WIDTH_MODES)},
            cap={'enum': ['butt', 'round', 'square']}, join={'enum': ['miter', 'round', 'bevel']},
            miter_limit=dict(type='number', minimum=1, maximum=LIMITS['coordinate']))))))
    shape_key = obj(dict(id=identifier, targets=arr(obj(dict(path=identifier, outline=ref('outline'))),
                                                    1, LIMITS['paths'])))
    rig = document(RIG, dict(
        coordinates={'const': COORDINATES}, source=_nullable(ref('file')),
        view_box={'type': 'array', 'prefixItems': [number, number, positive, positive], 'items': False,
                  'minItems': 4},
        bones=arr(bone, 1, LIMITS['bones']), paths=arr(shape, 1, LIMITS['paths']),
        shape_keys=arr(shape_key, 0, LIMITS['shape_keys']),
        omitted_features=arr(obj(dict(feature={'enum': list(OMITTED_FEATURES)}, svg_id=_nullable(label))),
                             0, LIMITS['paths'])))

    fps = obj({name: dict(type='integer', minimum=1, maximum=1_000_000) for name in ('numerator', 'denominator')})
    profile = document(PROFILE, dict(
        fps=fps, width=pixels, height=pixels,
        layer_mapping=obj(dict(mode={'enum': list(LAYER_MODES)}, names=arr(
            obj(dict(rig_id=identifier, layer_name=label)), 0, LIMITS['paths']))),
        easing_modes=dict(arr({'enum': list(EASING_MODES)}, 1, len(EASING_MODES)), uniqueItems=True),
        unsupported_features={'enum': list(UNSUPPORTED_FEATURE_POLICIES)}))

    # maximum comes before multipleOf, so that a huge integer is refused without being divided.
    scale = dict(type='number', exclusiveMinimum=0, maximum=LIMITS['scale'], multipleOf=.25)
    sides = obj({side: dict(type='integer', minimum=0, maximum=LIMITS['pixels_per_side']) for side in SIDES})
    frame = obj(dict(id=identifier, source=obj(dict(format={'enum': list(NINE_SLICE_SUFFIXES)}, file=ref('file'))),
                     width=pixels, height=pixels, margins=sides, padding=sides))
    pack = document(NINE_SLICE, dict(scales=arr(scale, 1, LIMITS['scales']), frames=arr(frame, 1, LIMITS['frames'])))
    return dict(shared={RIG: dict(file=file, outline=outline), PROFILE: dict(file=file),
                        NINE_SLICE: dict(file=file)},
                documents={RIG: rig, PROFILE: profile, NINE_SLICE: pack})


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = deepcopy(_definitions())
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch ' + kind + ' v1',
        'description': 'Structural validation only; runtime also checks references, hierarchy, curves and pixel sizes.',
        '$defs': definitions['shared'][kind], **document}
        for kind, document in definitions['documents'].items()}


def _check(condition, code, message, asset, **details):
    # Assets are JSON pointers: they show where the problem is without repeating a name from the document.
    require(condition, 'VECTOR_RIG2D_' + code, message, asset=asset, stage='vector-rig2d', **details)


def _unique(values, asset, message):
    seen = set()
    for index, value in enumerate(values):
        _check(value is None or value not in seen, 'DUPLICATE', message, asset.format(index))
        seen.add(value)


def _hierarchy(bones):
    parents = {bone['id']: bone['parent'] for bone in bones}
    finished = set()
    for index, bone in enumerate(bones):
        parent = bone['parent']
        _check(parent is None or parent in parents, 'REFERENCE', 'The parent bone does not exist.',
               f'/bones/{index}/parent')
        trail, current = set(), bone['id']
        while current is not None and current not in finished:
            _check(current not in trail, 'CYCLE', 'Bone parents form a cycle.', f'/bones/{index}/parent')
            trail.add(current)
            current = parents.get(current)
        finished |= trail


def _smooth(vertex):
    """Whether both handles lie on one line through the point, on opposite sides of it."""
    (x, y), (in_x, in_y), (out_x, out_y) = vertex['point'], vertex['handle_in'], vertex['handle_out']
    before, after = (x - in_x, y - in_y), (out_x - x, out_y - y)
    lengths = math.hypot(*before), math.hypot(*after)
    if not all(lengths):
        return False
    (ax, ay), (bx, by) = ((dx / length, dy / length) for (dx, dy), length in zip((before, after), lengths))
    return abs(ax * by - ay * bx) <= SMOOTH_TOLERANCE and ax * bx + ay * by > 0


def _outline(subpaths, asset):
    """Check one outline and return its vertex count."""
    for number, subpath in enumerate(subpaths):
        vertices = subpath['vertices']
        for index, vertex in enumerate(vertices):
            where = f'{asset}/{number}/vertices/{index}'
            ends = [] if subpath['closed'] else [
                name for name, end in (('handle_in', index == 0), ('handle_out', index == len(vertices) - 1)) if end]
            _check(all(vertex[name] == vertex['point'] for name in ends), 'OPEN_END',
                   'The unused handle at the end of an open subpath must equal its point.', where)
            _check(vertex['mode'] == 'corner' or not ends and _smooth(vertex), 'SMOOTH_VERTEX',
                   'A smooth vertex needs two handles on one straight line, on opposite sides of its point.', where)
    return sum(len(subpath['vertices']) for subpath in subpaths)


def _rig(value):
    bones, paths = value['bones'], value['paths']
    for name in ('bones', 'paths', 'shape_keys'):
        _unique((item['id'] for item in value[name]), '/' + name + '/{}/id', 'IDs must be unique.')
    _hierarchy(bones)
    for index, bone in enumerate(bones):
        a, b, c, d = bone['matrix'][:4]
        _check(abs(a * d - b * c) > FLAT_TOLERANCE * (a * a + b * b + c * c + d * d), 'FLAT_MATRIX',
               'The bone matrix flattens its artwork to a line or a point.', f'/bones/{index}/matrix')
    known = {bone['id'] for bone in bones}
    vertices = 0
    for index, path in enumerate(paths):
        _check(path['bone'] in known, 'REFERENCE', 'The bone of this path does not exist.', f'/paths/{index}/bone')
        vertices += _outline(path['outline'], f'/paths/{index}/outline')
    for name in ('bones', 'paths'):
        _unique((item['svg_id'] for item in value[name]), '/' + name + '/{}/svg_id',
                'Two bones, or two paths, cannot come from one SVG element.')
    outlines = {path['id']: [subpath['closed'] for subpath in path['outline']] for path in paths}
    for index, key in enumerate(value['shape_keys']):
        where = f'/shape_keys/{index}/targets/'
        _unique((target['path'] for target in key['targets']), where + '{}/path', 'A shape key lists each path once.')
        for number, target in enumerate(key['targets']):
            _check(target['path'] in outlines, 'REFERENCE', 'The path of this target does not exist.',
                   f'{where}{number}/path')
            _check([subpath['closed'] for subpath in target['outline']] == outlines[target['path']], 'SHAPE_KEY',
                   'A target needs as many subpaths as its path, open and closed in the same order.',
                   f'{where}{number}/outline')
            vertices += _outline(target['outline'], f'{where}{number}/outline')
    _check(vertices <= LIMITS['vertices'], 'LIMIT', 'The rig has too many vertices.', '/paths',
           expected=LIMITS['vertices'], observed=vertices)


def _profile(value):
    try:
        rate(value['fps'])
    except RigError as exc:
        raise RigError(exc.report['code'], exc.report['message'], stage='vector-rig2d', asset='/fps') from exc
    for name in ('rig_id', 'layer_name'):
        _unique((item[name] for item in value['layer_mapping']['names']), '/layer_mapping/names/{}/' + name,
                'Name each layer once, and give each layer its own name.')


def _nine_slice(value):
    _unique((frame['id'] for frame in value['frames']), '/frames/{}/id', 'IDs must be unique.')
    _unique(value['scales'], '/scales/{}', 'List each scale once.')
    for index, frame in enumerate(value['frames']):
        where = f'/frames/{index}'
        _check(PurePosixPath(frame['source']['file']['path']).suffix.lower() ==
               NINE_SLICE_SUFFIXES[frame['source']['format']], 'FORMAT',
               'The file suffix does not match the declared format.', where + '/source')
        for name, message in (('margins', 'Opposite margins must leave at least one pixel to stretch between them.'),
                              ('padding', 'Opposite paddings must leave at least one pixel for content.')):
            for first, last, size in (('left', 'right', 'width'), ('top', 'bottom', 'height')):
                used = frame[name][first] + frame[name][last]
                _check(used < frame[size], 'MARGINS' if name == 'margins' else 'PADDING', message, f'{where}/{name}')
        for scale in value['scales']:
            lengths = [frame['width'], frame['height'], *frame['margins'].values(), *frame['padding'].values()]
            _check(all((length * scale).is_integer() if isinstance(scale, float) else True for length in lengths),
                   'PIXEL_GRID', 'The size, margins and padding must be whole pixels at every scale.', where)
            width, height = frame['width'] * scale, frame['height'] * scale
            _check(max(width, height) <= LIMITS['pixels_per_side'] and width * height <= LIMITS['pixels'], 'LIMIT',
                   'The frame is too large at this scale.', where,
                   expected={name: LIMITS[name] for name in ('pixels_per_side', 'pixels')})


_SEMANTICS = {RIG: _rig, PROFILE: _profile, NINE_SLICE: _nine_slice}


def file_references(value):
    """Yield (JSON pointer, file record) for every file a structurally valid document declares."""
    if value.get('source'):
        yield '/source', value['source']
    for index, frame in enumerate(value.get('frames', [])):
        yield f'/frames/{index}/source/file', frame['source']['file']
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


def _pointer(path):
    return ''.join('/' + str(part).replace('~', '~0').replace('/', '~1') for part in path)


def _structure(value, schema):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('VECTOR_RIG2D_DEPENDENCY', 'Install jsonschema from requirements-delivery.txt or '
                       'requirements-rig.txt for contract validation.', stage='vector-rig2d') from exc
    # JSON Schema calls 8.0 an integer; exporters need the JSON spelling to be one too.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    try:
        error = next(validators.extend(Draft202012Validator, type_checker=strict)(schema).iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('VECTOR_RIG2D_SCHEMA', 'A number is far outside its allowed range.',
                       stage='vector-rig2d') from exc
    if error is None:
        return
    # Library messages repeat the rejected value or field name. Only a missing field's name comes from the schema.
    message, expected = 'This value is not valid here.', {error.validator: error.validator_value}
    if error.validator == 'required':
        message, expected = error.message, None
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', list(error.schema['properties'])
    raise RigError('VECTOR_RIG2D_SCHEMA', message, stage='vector-rig2d', expected=expected,
                   asset=_pointer(error.absolute_path))


def validate_contract(value):
    """Validate strict shape and internal consistency; never read a declared file."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'VECTOR_RIG2D_KIND', 'Expected a versioned 2D vector rig document.',
            stage='vector-rig2d', expected=list(KINDS))
    _structure(value, schemas()[kind + '.schema.json'])
    _SEMANTICS[kind](value)
    _files(value)
    return value
