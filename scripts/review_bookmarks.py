"""Version 1 offline review exchange records.

The two documents contain ordered ``bookmarks`` or ``annotations`` arrays.
Labels and pin IDs are limited to 128 characters, mode and severity to 64,
notes to 4096, and each collection to 1000 records. Modes and severities are
nonempty authored strings: no viewer-specific vocabulary is assumed here.
Schema validation covers shape; the public validators also enforce finite
numbers, camera geometry, unit normals (absolute tolerance 1e-6), and unique
pin IDs. Use the load/dump helpers to enforce both parts of the contract.
"""
import json
import math
from fractions import Fraction

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError


_VECTOR = {'type': 'array', 'minItems': 3, 'maxItems': 3,
           'items': {'type': 'number'}}
_LABEL = {'type': 'string', 'minLength': 1, 'maxLength': 128}
_SHORT = {'type': 'string', 'minLength': 1, 'maxLength': 64}
_BOOKMARK = {
    'type': 'object', 'additionalProperties': False,
    'required': ['label', 'position', 'target', 'up', 'fov_deg', 'projection', 'active_mode'],
    'properties': {
        'label': _LABEL, 'position': _VECTOR, 'target': _VECTOR, 'up': _VECTOR,
        'fov_deg': {'type': 'number', 'exclusiveMinimum': 0, 'exclusiveMaximum': 180},
        'projection': {'enum': ['perspective', 'orthographic']}, 'active_mode': _SHORT,
    },
}
_ANNOTATION = {
    'type': 'object', 'additionalProperties': False,
    'required': ['pin_id', 'world_pos', 'surface_normal', 'severity', 'note', 'resolved'],
    'properties': {
        'pin_id': _LABEL, 'world_pos': _VECTOR, 'surface_normal': _VECTOR,
        'severity': _SHORT, 'note': {'type': 'string', 'maxLength': 4096},
        'resolved': {'type': 'boolean'},
    },
}


def _schema(name, item):
    return {
        '$schema': 'https://json-schema.org/draft/2020-12/schema',
        'type': 'object', 'additionalProperties': False,
        'required': ['schema_version', name],
        'properties': {'schema_version': {'type': 'integer', 'const': 1},
                       name: {'type': 'array', 'maxItems': 1000, 'items': item}},
    }


BOOKMARKS_SCHEMA = _schema('bookmarks', _BOOKMARK)
ANNOTATIONS_SCHEMA = _schema('annotations', _ANNOTATION)


def _shape(value, schema):
    try:
        Draft202012Validator(schema).validate(value)
    except ValidationError as exc:
        raise ValueError(f'invalid review document: {exc.message}') from exc


def _finite(number):
    try:
        return math.isfinite(number)
    except (OverflowError, TypeError):
        return False


def _authored_text(item, keys):
    for key in keys:
        if any(0xD800 <= ord(char) <= 0xDFFF for char in item[key]):
            raise ValueError(f'{key} must contain valid Unicode scalar values')


def validate_bookmarks(value):
    """Validate a bookmark document, returning it unchanged or raising ValueError."""
    _shape(value, BOOKMARKS_SCHEMA)
    for item in value['bookmarks']:
        _authored_text(item, ('label', 'active_mode'))
        if not all(_finite(n) for key in ('position', 'target', 'up') for n in item[key]) or not _finite(item['fov_deg']):
            raise ValueError('camera values must be finite')
        differences = [Fraction(t) - Fraction(p)
                       for p, t in zip(item['position'], item['target'])]
        try:
            direction = [float(n) for n in differences]
        except OverflowError:
            # Opposite large coordinates can overflow on subtraction.
            scale = max(abs(n) for n in differences)
            direction = [float(n / scale) for n in differences]
        up = item['up']
        dscale = max(abs(n) for n in direction)
        uscale = max(abs(n) for n in up)
        if not dscale or not uscale:
            raise ValueError('camera direction and up must be nonzero')
        d = [n / dscale for n in direction]
        u = [n / uscale for n in up]
        dlen, ulen = math.hypot(*d), math.hypot(*u)
        d = [n / dlen for n in d]
        u = [n / ulen for n in u]
        cross = [d[1]*u[2]-d[2]*u[1], d[2]*u[0]-d[0]*u[2], d[0]*u[1]-d[1]*u[0]]
        if math.hypot(*cross) <= 1e-10:
            raise ValueError('camera up must not be parallel to view direction')
    return value


def validate_annotations(value):
    """Validate an annotation document, returning it unchanged or raising ValueError."""
    _shape(value, ANNOTATIONS_SCHEMA)
    ids = set()
    for item in value['annotations']:
        _authored_text(item, ('pin_id', 'severity', 'note'))
        if item['pin_id'] in ids:
            raise ValueError('duplicate pin ID')
        ids.add(item['pin_id'])
        if not all(_finite(n) for key in ('world_pos', 'surface_normal') for n in item[key]):
            raise ValueError('pin values must be finite')
        if not math.isclose(math.hypot(*item['surface_normal']), 1.0, rel_tol=0, abs_tol=1e-6):
            raise ValueError('surface normal must be unit length')
    return value


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError('nonfinite JSON number: ' + value)


def _loads(text, validate):
    return validate(json.loads(text, object_pairs_hook=_pairs, parse_constant=_invalid_constant))


def _dumps(value, validate):
    return json.dumps(validate(value), ensure_ascii=False, allow_nan=False)


def loads_bookmarks(text):
    return _loads(text, validate_bookmarks)


def dumps_bookmarks(value):
    return _dumps(value, validate_bookmarks)


def loads_annotations(text):
    return _loads(text, validate_annotations)


def dumps_annotations(value):
    return _dumps(value, validate_annotations)
