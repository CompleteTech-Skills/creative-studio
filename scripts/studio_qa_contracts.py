"""Declarative Studio QA rubric contract; validation does not evaluate artwork."""
from __future__ import annotations

from decimal import Decimal
from decimal import InvalidOperation
import math

from jsonschema import Draft202012Validator, validators
from rig_errors import RigError, finite_json

MAX_BYTES = 1024 * 1024


def decimal_number(token):
    """Parse JSON decimals without losing threshold precision."""
    try:
        value = Decimal(token)
    except InvalidOperation as exc:
        raise RigError('RIG_NONFINITE', 'Number exceeds the supported range.') from exc
    if not math.isfinite(float(value)):
        raise RigError('RIG_NONFINITE', 'Numbers must be finite.')
    return value


def _object(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


def _number(minimum=0, maximum=None, exclusive=False):
    result = {'type': 'number', 'exclusiveMinimum' if exclusive else 'minimum': minimum}
    if maximum is not None:
        result['maximum'] = maximum
    return result


def _range(unit, maximum=None, positive=False, integer=False):
    number = _number(0, maximum, positive)
    if integer:
        number['type'] = 'integer'
    fields = {'min': number, 'max': dict(number)}
    if unit:
        fields['unit'] = {'const': unit}
    return _object(fields)


# Each threshold is named for its quantity and uses a fixed unit where needed.
THRESHOLDS = {
    'transparent_zero_rgb': _object({'max_pixels': {'type': 'integer', 'minimum': 0}}),
    'cell_margin_bleed': _object({'min_margin_px': {'type': 'integer', 'minimum': 0}}),
    'loop_diff_bounds': _range('ratio', 1),
    'core_component_count': _range(None, integer=True),
    'chroma_key_residue': _object({'max_pixels': {'type': 'integer', 'minimum': 0}}),
    'max_clipped_pct': _object({'max_pct': _number(0, 100)}),
    'manifold_watertight': _object({'required': {'const': True}}),
    'texel_density': _range('pixels_per_meter', positive=True),
    'bone_weight_norm': _object({'max_error': _number(0, 1)}),
    'aabb_scale_m': _range('meters', positive=True),
}

RUBRIC_SCHEMA = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    'title': 'Studio QA rubric',
    **_object({
        'kind': {'const': 'studio-qa-rubric'},
        'schema_version': {'const': 1, 'type': 'integer'},
        'evidence_scope': {'enum': ['fixture_gate', 'production_visual_review']},
        'rules': {'type': 'array', 'minItems': 1, 'maxItems': 256, 'items': {'oneOf': [
            _object({'id': {'type': 'string', 'minLength': 1, 'maxLength': 128,
                            'pattern': r'^[a-zA-Z0-9][a-zA-Z0-9_.-]*(?![\s\S])'},
                     'rule': {'const': name}, 'threshold': threshold})
            for name, threshold in THRESHOLDS.items()
        ]}},
    }),
}


def _is_integer(checker, value):
    if isinstance(value, Decimal):
        return value.is_finite() and value == value.to_integral_value()
    return Draft202012Validator.TYPE_CHECKER.is_type(value, 'integer')


RubricValidator = validators.extend(
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine('integer', _is_integer),
)


def _finite_decimals(value):
    if isinstance(value, Decimal):
        if not value.is_finite() or not math.isfinite(float(value)):
            raise RigError('RIG_NONFINITE', 'Numbers must be finite.')
    elif isinstance(value, dict):
        for child in value.values():
            _finite_decimals(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _finite_decimals(child)


def validate_rubric(document):
    """Validate structure and cross-field constraints, raising RigError on failure."""
    finite_json(document)
    _finite_decimals(document)
    error = next(RubricValidator(RUBRIC_SCHEMA).iter_errors(document), None)
    if error:
        location = '/'.join(str(part) for part in error.absolute_path) or '<root>'
        raise RigError('STUDIO_QA_SCHEMA', f'Invalid rubric at {location}: {error.message}', stage='studio-qa')
    ids = set()
    for rule in document['rules']:
        if rule['id'] in ids:
            raise RigError('STUDIO_QA_DUPLICATE_ID', 'Rule identifiers must be unique.', stage='studio-qa')
        ids.add(rule['id'])
        threshold = rule['threshold']
        if 'min' in threshold and threshold['min'] > threshold['max']:
            raise RigError('STUDIO_QA_RANGE', 'Threshold minimum exceeds maximum.', stage='studio-qa')
