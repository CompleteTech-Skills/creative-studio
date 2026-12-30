"""Stereo rig and 360 panorama v1 contracts; importing them loads only the standard library.

They extend the Camera3D documents and never replace them: lens, transform and
animation stay in the referenced camera. Validation checks shape, bounds and
internal consistency. It computes no eye image, reprojects nothing and renders nothing.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import json
import math
import unicodedata

from camera3d_contracts import (ID, MAX_BYTES, PATH, SHA, VERSION as SEMVER, _problem, _read_payload, arr,
                                definitions, enum, nullable, obj, portable_path)
from rig_errors import RigError, decode_json, finite_json, require

VERSION = '1.0.0'
STAGE = 'camera3d-stereo'
STEREO_RIG, PANO360 = KINDS = ('stereo-camera-rig', 'pano360-spec')
CAMERA = 'camera3d-camera'
PROJECTION_MODES = ('off_axis', 'parallel')
DEFAULT_IPD_M = .063
MAX_SIDE = MAX_DIMENSION = 16384  # The largest Camera3D raster side.
MAX_PIXELS = 2 ** 28  # The largest Camera3D render budget.
MAX_FILE_BYTES = 256 * 1024 ** 2
# The first eye is the left half, the upper half, or the red filter of an anaglyph.
EYES = ('left', 'right')
# Camera-local axes, as in Camera3D: +X right, +Y up, -Z forward. Each face is the plain,
# unmirrored view of a camera with these axes, so right = forward x up.
CUBE_FACES = {
    '+X': dict(forward=(1, 0, 0), up=(0, 1, 0), right=(0, 0, 1)),
    '-X': dict(forward=(-1, 0, 0), up=(0, 1, 0), right=(0, 0, -1)),
    '+Y': dict(forward=(0, 1, 0), up=(0, 0, 1), right=(1, 0, 0)),
    '-Y': dict(forward=(0, -1, 0), up=(0, 0, -1), right=(1, 0, 0)),
    '+Z': dict(forward=(0, 0, 1), up=(0, 1, 0), right=(-1, 0, 0)),
    '-Z': dict(forward=(0, 0, -1), up=(0, 1, 0), right=(1, 0, 0))}
# What one view covers, and its width divided by its height; None leaves the shape free.
VIEW_ASPECTS = {'perspective': None, 'equirectangular': 2, 'half_equirectangular': 1, 'fisheye_equidistant': 1}
# Views in storage order, the projections a view may use, and whether a half-size packing exists.
LAYOUTS = {
    'equirectangular_2_1': dict(views=('panorama',), projections=('equirectangular',), half_packing=False),
    'cubemap_6': dict(views=tuple(CUBE_FACES), projections=('perspective',), half_packing=False),
    'vr180_sbs': dict(views=EYES, projections=('half_equirectangular', 'fisheye_equidistant'), half_packing=False),
    'stereo_sbs': dict(views=EYES, projections=('perspective', 'equirectangular'), half_packing=True),
    'stereo_tb': dict(views=EYES, projections=('perspective', 'equirectangular'), half_packing=True),
    'anaglyph': dict(views=EYES, projections=('perspective', 'equirectangular'), half_packing=False)}
EYE_PLACEMENTS = ('fixed', 'turning')
PACKINGS = ('full', 'half')


@lru_cache(maxsize=1)
def _definitions():
    reference = definitions()['reference']['properties']
    file = obj(dict(path=PATH, sha256=SHA, bytes=dict(type='integer', minimum=1, maximum=MAX_FILE_BYTES)))
    side = dict(type='integer', minimum=1, maximum=MAX_SIDE)

    def distance(maximum=1e9):
        # Blender refuses a clip distance below a micrometer.
        return dict(type='number', minimum=1e-6, maximum=maximum)

    def link(*kinds):
        return nullable(obj(dict(reference, kind=enum(*kinds))))

    def angle(limit):
        return dict(type='number', minimum=-limit, maximum=limit)

    def document(kind, fields, optional=()):
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind}, id=ID, version=SEMVER,
                      **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=ID, payload=file)), 0, 32)),
                   [name for name in fields if name not in optional])

    return {
        STEREO_RIG: document(STEREO_RIG, dict(
            camera=link(CAMERA), projection_mode=enum(*PROJECTION_MODES),
            # Ten meters allows wide landscape rigs but refuses 63, a distance in millimeters.
            ipd_m=dict(distance(10), default=DEFAULT_IPD_M),
            convergence_distance_m=nullable(distance()),
            comfort_max_disparity_deg=dict(type='number', exclusiveMinimum=0, maximum=180),
            near_clip_m=distance(), far_clip_m=distance()), optional=('ipd_m',)),
        PANO360: document(PANO360, dict(
            camera=link(CAMERA, STEREO_RIG), layout=enum(*LAYOUTS), view_projection=enum(*VIEW_ASPECTS),
            eye_placement=nullable(enum(*EYE_PLACEMENTS)),
            view_width_px=side, view_height_px=side, packing=nullable(enum(*PACKINGS)),
            horizon=nullable(obj(dict(
                level={'type': 'boolean'},
                tilt_rad=nullable(obj(dict(pitch=angle(math.pi / 2), roll=angle(math.pi)))))))))}


def contract_schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime checks distances, layouts, sizes and referenced files.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def file_references(value):
    """Return (location, record) for each file a structurally valid document declares."""
    files = [('/camera', value['camera'])]
    files += [(f'/extensions/{index}/payload', item['payload'])
              for index, item in enumerate(value.get('extensions', []))]
    return [(where, item) for where, item in files if item is not None]


def eye_offsets_m(rig, longitude_rad=0.):
    """Camera-local offsets before pole merging. Use zero longitude for fixed eyes."""
    x, z = math.cos(longitude_rad), math.sin(longitude_rad)
    half = rig.get('ipd_m', DEFAULT_IPD_M) / 2
    return {eye: (sign * half * x, 0., sign * half * z) for eye, sign in zip(EYES, (-1, 1))}


def output_size_px(spec):
    """Return (number of images, width, height) of the finished output of a valid spec."""
    layout, width, height = spec['layout'], spec['view_width_px'], spec['view_height_px']
    if spec['packing'] != 'half':
        width *= 2 if layout in ('vr180_sbs', 'stereo_sbs') else 1
        height *= 2 if layout == 'stereo_tb' else 1
    return len(CUBE_FACES) if layout == 'cubemap_6' else 1, width, height


def _check(condition, code, message, where, **details):
    require(condition, code, message, asset=where, stage=STAGE, **details)


def _stereo_rig(value):
    near, convergence = value['near_clip_m'], value['convergence_distance_m']
    _check(near < value['far_clip_m'], 'STEREO_CLIP', 'The near clip distance must be below the far one.',
           '/far_clip_m')
    _check((convergence is None) == (value['projection_mode'] == 'parallel'), 'STEREO_CONVERGENCE',
           'An off_axis rig needs a convergence distance; a parallel rig has none, so it must be null.',
           '/convergence_distance_m')
    _check(convergence is None or convergence > near, 'STEREO_CONVERGENCE',
           'The convergence distance must be above the near clip distance.', '/convergence_distance_m')


def _pano360(value):
    layout, projection = LAYOUTS[value['layout']], value['view_projection']
    width, height, packing = value['view_width_px'], value['view_height_px'], value['packing']
    _check(projection in layout['projections'], 'PANO360_PROJECTION', 'This layout does not hold such views.',
           '/view_projection', expected=list(layout['projections']))
    if layout['views'] != EYES:
        placements = (None,)
    elif projection == 'perspective':
        placements = ('fixed',)
    elif projection == 'equirectangular':
        placements = ('turning',)
    else:  # Both VR180 projections support real lens pairs and spherical stereo.
        placements = EYE_PLACEMENTS
    _check(value['eye_placement'] in placements, 'PANO360_EYE_PLACEMENT',
           'This eye placement does not fit the layout and projection.', '/eye_placement', expected=list(placements))
    cube = value['layout'] == 'cubemap_6'
    aspect = 1 if cube else VIEW_ASPECTS[projection]
    _check(aspect is None or width == aspect * height, 'PANO360_SIZE',
           'The view has the wrong shape for its layout and projection.', '/view_width_px',
           expected=dict(width_over_height=aspect))
    _check((packing is not None) == layout['half_packing'], 'PANO360_PACKING',
           'stereo_sbs and stereo_tb need a packing; every other layout has none, so it must be null.', '/packing',
           expected=list(PACKINGS) if layout['half_packing'] else None)
    halved = '/view_width_px' if value['layout'] == 'stereo_sbs' else '/view_height_px'
    _check(packing != 'half' or (width if halved == '/view_width_px' else height) % 2 == 0, 'PANO360_SIZE',
           'Half packing needs an even number of pixels on the halved side.', halved)
    pixels = len(layout['views']) * width * height
    _check(pixels <= MAX_PIXELS, 'PANO360_LIMIT', 'All views together exceed the pixel limit.', '/',
           expected=MAX_PIXELS, observed=pixels)
    longest = max(output_size_px(value)[1:])
    _check(longest <= MAX_SIDE, 'PANO360_LIMIT', 'The finished image exceeds the side limit.', '/',
           expected=MAX_SIDE, observed=longest)
    camera, wanted = value['camera'], STEREO_RIG if layout['views'] == EYES else CAMERA
    _check(camera is None or camera['kind'] == wanted, 'PANO360_CAMERA',
           'Layouts with two eyes reference a stereo rig; the others reference a camera.', '/camera/kind',
           expected=wanted)
    horizon, spherical = value['horizon'], cube or projection != 'perspective'
    _check((horizon is not None) == spherical, 'PANO360_HORIZON',
           'Panoramas need a horizon setting; flat views have none, so it must be null.', '/horizon')
    _check(horizon is None or not horizon['level'] or camera is None or horizon['tilt_rad'] is None,
           'PANO360_HORIZON', 'When leveling with a camera or rig reference, tilt_rad must be null.',
           '/horizon/tilt_rad')


_SEMANTICS = {STEREO_RIG: _stereo_rig, PANO360: _pano360}


def _schema_check(value, kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('STEREO_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE, asset='/') from exc
    # JSON Schema calls 1024.0 an integer, but a consumer cannot use it as an image size.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    validator = validators.extend(Draft202012Validator, type_checker=strict)(contract_schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('STEREO_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE, asset='/') from exc
    if error is None:
        return
    while error.validator == 'anyOf':  # Only nullable fields use it, and the value is not null.
        error = next(item for item in error.context if item.schema_path[0] == 0)
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    message, expected = 'This value is not valid here.', {error.validator: error.validator_value}
    if error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = dict(required=[name for name in error.validator_value if name not in error.instance])
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', dict(properties=list(error.schema['properties']))
    elif error.validator == 'pattern':
        expected = None  # A long expression would not help.
    raise RigError('STEREO_SCHEMA', message, stage=STAGE, asset='/' + '/'.join(map(str, error.absolute_path)),
                   expected=expected)


def register_path(paths, item, where):
    """Require one spelling and digest per portable path under a shared root."""
    key = unicodedata.normalize('NFC', item['path']).casefold()
    # None reserves a directory. A file always stores its original spelling and digest.
    parent = key.rpartition('/')[0]
    while parent:
        _check(paths.setdefault(parent, None) is None, 'STEREO_PATH',
               'A file cannot also be a directory.', where)
        parent = parent.rpartition('/')[0]
    entry = (item['path'], item['sha256'])
    _check(paths.setdefault(key, entry) == entry, 'STEREO_PATH',
           'This path conflicts with a directory or another file declaration.', where)
    return key


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files or render."""
    try:
        finite_json(value)
    except RigError as exc:
        # The shared JSON check has no schema-safe field names to report.
        raise RigError(exc.report['code'], exc.report['message'], stage=STAGE, asset='/') from None
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'STEREO_KIND', 'Expected a stereo-camera-rig or pano360-spec document.', stage=STAGE,
            asset='/kind' if isinstance(value, dict) else '/', expected=list(KINDS))
    _schema_check(value, kind)
    _SEMANTICS[kind](value)
    paths = {}
    for where, item in file_references(value):
        try:
            portable_path(item['path'])
        except ValueError:
            raise RigError('STEREO_PATH', 'Use a relative path that is portable to every system.', stage=STAGE,
                           asset=where) from None
        register_path(paths, item, where)
    return value


# The original, standalone v1 requests have no identity or file references.
# Their public schemas(), validate() and load() API also runs in stock Python.
def _request_schema(kind, fields):
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': kind + ' v1',
            **obj(dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind}, **fields))}


_REQUESTS = {
    STEREO_RIG: _request_schema(STEREO_RIG, {
        'ipd_m': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1e9, 'default': DEFAULT_IPD_M},
        'convergence_distance_m': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1e9},
        'projection_mode': enum(*PROJECTION_MODES),
        'comfort_max_disparity_deg': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 180},
        'near_clip_m': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1e9},
        'far_clip_m': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1e9},
    }),
    PANO360: _request_schema(PANO360, {
        'layout': enum(*LAYOUTS),
        'width': {'type': 'integer', 'minimum': 1, 'maximum': MAX_SIDE},
        'height': {'type': 'integer', 'minimum': 1, 'maximum': MAX_SIDE},
        'horizon_level_stabilization': {'type': 'boolean'},
    }),
}


def schemas():
    """Return independent structural schemas for standalone requests."""
    return {kind + '.schema.json': deepcopy(schema) for kind, schema in _REQUESTS.items()}


_REQUEST_FIELDS = {name for schema in _REQUESTS.values() for name in schema['properties']}
_REQUEST_SETTINGS = _REQUEST_FIELDS - {'kind', 'schema_version'}
_DOCUMENT_ONLY = {name for schema in _definitions().values() for name in schema['properties']} - _REQUEST_FIELDS


def is_request(value):
    """Route by format, leaving missing and unsupported fields to the validator."""
    if not isinstance(value, dict) or not _DOCUMENT_ONLY.isdisjoint(value):
        return False
    # Settings also identify a standalone request when its kind is missing or invalid.
    return value.get('kind') in KINDS or not _REQUEST_SETTINGS.isdisjoint(value)


def _decimal(token):
    try:
        return Decimal(token)
    except InvalidOperation:
        # Defer the error until the field and record format are known.
        return Decimal('NaN')


def _check_decimal_overflow(value, asset):
    """Check all JSON decimals once the caller knows the record format."""
    if isinstance(value, Decimal) and value.is_finite():
        _check(math.isfinite(float(value)), 'RIG_NONFINITE', 'Numbers must be finite.', asset)
    elif isinstance(value, dict):
        for item in value.values():
            _check_decimal_overflow(item, asset)
    elif isinstance(value, list):
        for item in value:
            _check_decimal_overflow(item, asset)


def _convert_numbers(value, schema, where=''):
    """Check original JSON decimals before ordinary validation checks the rounded floats."""
    if 'anyOf' in schema:  # Only nullable fields use anyOf.
        schema = schema['anyOf'][0]
    if isinstance(value, dict):
        for name, field in schema.get('properties', {}).items():
            if name in value:
                value[name] = _convert_numbers(value[name], field, where + '/' + name)
    elif isinstance(value, list) and 'items' in schema:
        for index, item in enumerate(value):
            value[index] = _convert_numbers(item, schema['items'], f'{where}/{index}')
    elif isinstance(value, Decimal):
        _check(value.is_finite(), 'STEREO_SCHEMA', 'Invalid decimal exponent.', where)
        if schema.get('type') == 'integer':
            _check(value == value.to_integral_value(), 'STEREO_SCHEMA', 'Expected a whole number.', where)
        for bound, invalid in (('minimum', Decimal.__lt__), ('maximum', Decimal.__gt__),
                               ('exclusiveMinimum', Decimal.__le__)):
            if bound in schema and invalid(value, Decimal(str(schema[bound]))):
                raise RigError('STEREO_SCHEMA', 'Number violates ' + bound + '.', stage=STAGE, asset=where)
        return float(value)
    return value


def decode_record(payload):
    """Preserve exact decimals until the request or document schema is known."""
    return decode_json(payload, max_bytes=MAX_BYTES, parse_float=_decimal)


def validate_document(value, *, asset='/'):
    """Validate a decoded camera document, including original decimal bounds."""
    _check_decimal_overflow(value, asset)
    if isinstance(value, dict) and value.get('kind') in KINDS:
        _convert_numbers(value, _definitions()[value['kind']])
    return validate_contract(value)


def validate_request(value):
    """Validate a decoded standalone request and return ordinary JSON numbers."""
    _check_decimal_overflow(value, '/')
    if isinstance(value, dict) and value.get('kind') in KINDS:
        try:
            _convert_numbers(value, _REQUESTS[value['kind']])
        except RigError as exc:
            message = exc.report['message']
            if exc.report['code'] != 'STEREO_SCHEMA':
                raise
            field = exc.report['asset'].lstrip('/').replace('/', '.')
            if message == 'Expected a whole number.':
                message = 'must be an integer'
            elif message.startswith('Number violates '):
                message = 'violates ' + message[len('Number violates '):].rstrip('.')
            else:
                message = message.rstrip('.')
            raise ValueError('Stereo schema: ' + field + ' ' + message) from None
    return validate(value)


def validate(value):
    """Validate a standalone request, including cross-field and total pixel limits."""
    finite_json(value)
    # Reject unknown fields before serialization. Their decimals have no schema to convert them.
    kind = value.get('kind') if isinstance(value, dict) else None
    if not isinstance(kind, str) or kind not in _REQUESTS:
        raise ValueError('Unknown stereo contract kind')
    problem = _problem(value, _REQUESTS[kind], {}, kind)
    if problem:
        raise ValueError('Stereo schema: ' + problem)
    try:
        data = json.dumps(value, allow_nan=False, ensure_ascii=True).encode('ascii')
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('Expected bounded JSON data') from exc
    if len(data) > MAX_BYTES:
        raise ValueError('Document exceeds 8 MiB')
    if kind == STEREO_RIG:
        if value['far_clip_m'] <= value['near_clip_m']:
            raise ValueError('far clip must be beyond near clip')
        if value['convergence_distance_m'] <= value['near_clip_m']:
            raise ValueError('convergence must be beyond near clip')
    else:
        layout, width, height = value['layout'], int(value['width']), int(value['height'])
        square = layout in ('cubemap_6', 'vr180_sbs')
        if (width != height if square else width != 2 * height):
            raise ValueError('Invalid dimensions for panorama layout')
        views = len(LAYOUTS[layout]['views'])
        if width * height * views > MAX_PIXELS:
            raise ValueError('Total panorama pixel budget exceeded')
    return value


def load(path):
    return validate_request(decode_record(_read_payload(path)))
