"""Offline v1 stereo and panorama validation, without rendering or packing.

For panoramas width and height describe one face or one eye, before packing.
Equirectangular eyes are 2:1, VR180 eyes are square, and cube faces are square.
Budgets count six cube faces or two stereo eyes, including anaglyph inputs.
"""
from copy import deepcopy
from decimal import Decimal, InvalidOperation
import json

from camera3d_contracts import _problem, _read_payload
from rig_errors import decode_json, finite_json

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 268435456
MAX_DIMENSION = 16384


def _object(kind, fields):
    properties = dict(schema_version={'type': 'integer', 'const': 1},
                      kind={'const': kind}, **fields)
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema',
            'title': kind + ' v1', 'type': 'object', 'properties': properties,
            'required': list(properties), 'additionalProperties': False}


_SCHEMAS = {
    'stereo-camera-rig': _object('stereo-camera-rig', {
        'ipd_m': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1e9, 'default': 0.063},
        'convergence_distance_m': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1e9},
        'projection_mode': {'enum': ['off_axis', 'parallel']},
        'comfort_max_disparity_deg': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 180},
        'near_clip_m': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1e9},
        'far_clip_m': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1e9},
    }),
    'pano360-spec': _object('pano360-spec', {
        'layout': {'enum': ['equirectangular_2_1', 'cubemap_6', 'vr180_sbs',
                            'stereo_sbs', 'stereo_tb', 'anaglyph']},
        'width': {'type': 'integer', 'minimum': 1, 'maximum': MAX_DIMENSION},
        'height': {'type': 'integer', 'minimum': 1, 'maximum': MAX_DIMENSION},
        'horizon_level_stabilization': {'type': 'boolean'},
    }),
}


def schemas():
    """Return independent draft 2020-12 structural schemas (semantic checks follow)."""
    return {kind + '.schema.json': deepcopy(schema) for kind, schema in _SCHEMAS.items()}


class _JsonFloat(float):
    """Keep the original decimal for admission checks on JSON numbers."""
    def __new__(cls, token):
        value = super().__new__(cls, token)
        try:
            value.exact = Decimal(token)
        except InvalidOperation as exc:
            raise ValueError('JSON number cannot be represented as a decimal') from exc
        return value

    def __lt__(self, other):
        return self.exact < _exact(other)

    def __le__(self, other):
        return self.exact <= _exact(other)

    def __gt__(self, other):
        return self.exact > _exact(other)

    def __ge__(self, other):
        return self.exact >= _exact(other)


def _exact(value):
    return value.exact if isinstance(value, _JsonFloat) else value


def _check_exact_numbers(value, schema):
    if not isinstance(value, dict):
        return
    for name, field in schema['properties'].items():
        number = value.get(name)
        if not isinstance(number, _JsonFloat):
            continue
        exact = number.exact
        if field.get('type') == 'integer' and exact != exact.to_integral_value():
            raise ValueError('Stereo schema: ' + name + ' must be an integer')
        for key, invalid in (('minimum', lambda x, y: x < y),
                             ('maximum', lambda x, y: x > y),
                             ('exclusiveMinimum', lambda x, y: x <= y)):
            if key in field and invalid(exact, field[key]):
                raise ValueError('Stereo schema: ' + name + ' violates ' + key)


def validate(value):
    """Admit a complete contract, including cross-field and total pixel limits."""
    finite_json(value)
    try:
        data = json.dumps(value, allow_nan=False, ensure_ascii=True).encode('ascii')
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('Expected bounded JSON data') from exc
    if len(data) > MAX_BYTES:
        raise ValueError('Document exceeds 8 MiB')
    kind = value.get('kind') if isinstance(value, dict) else None
    if not isinstance(kind, str) or kind not in _SCHEMAS:
        raise ValueError('Unknown stereo contract kind')
    _check_exact_numbers(value, _SCHEMAS[kind])
    problem = _problem(value, _SCHEMAS[kind], {}, kind)
    if problem:
        raise ValueError('Stereo schema: ' + problem)
    if kind == 'stereo-camera-rig':
        if _exact(value['far_clip_m']) <= _exact(value['near_clip_m']):
            raise ValueError('far clip must be beyond near clip')
        if _exact(value['convergence_distance_m']) <= _exact(value['near_clip_m']):
            raise ValueError('convergence must be beyond near clip')
    else:
        layout, width, height = value['layout'], int(value['width']), int(value['height'])
        square = layout in ('cubemap_6', 'vr180_sbs')
        if (width != height if square else width != 2 * height):
            raise ValueError('Invalid dimensions for panorama layout')
        views = 6 if layout == 'cubemap_6' else 1 if layout == 'equirectangular_2_1' else 2
        if width * height * views > MAX_PIXELS:
            raise ValueError('Total panorama pixel budget exceeded')
    return value


def load(path):
    return validate(decode_json(_read_payload(path), max_bytes=MAX_BYTES, parse_float=_JsonFloat))
