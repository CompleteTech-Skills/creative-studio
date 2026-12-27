"""Offline v1 stereo and panorama validation, without rendering or packing.

For panoramas width and height describe one face or one eye, before packing.
Equirectangular eyes are 2:1, VR180 eyes are square, and cube faces are square.
Budgets count six cube faces or two stereo eyes, including anaglyph inputs.
"""
from copy import deepcopy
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
    problem = _problem(value, _SCHEMAS[kind], {}, kind)
    if problem:
        raise ValueError('Stereo schema: ' + problem)
    if kind == 'stereo-camera-rig':
        if value['far_clip_m'] <= value['near_clip_m']:
            raise ValueError('far clip must be beyond near clip')
        if value['convergence_distance_m'] <= value['near_clip_m']:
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
    return validate(decode_json(_read_payload(path), max_bytes=MAX_BYTES))
