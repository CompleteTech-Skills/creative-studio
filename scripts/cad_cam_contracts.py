"""Draft 2020-12 fabrication request contracts; dimensions are in millimetres.

Rotation is either a nonempty subset of the four orthogonal angles or a
positive step in degrees up to 360. Cross-field constraints are checked by
validate_spec after schema validation.
"""
from copy import deepcopy
from decimal import Decimal, MAX_EMAX, localcontext

from jsonschema import Draft202012Validator, validators
from rig_errors import RigError, RoundedJsonInteger, finite_json

MAX_JSON_BYTES = 65536
MAX_VALUE = 1e9
POSITIVE = {'type': 'number', 'exclusiveMinimum': 0, 'maximum': MAX_VALUE}
NONNEGATIVE = {'type': 'number', 'minimum': 0, 'maximum': MAX_VALUE}
FRACTION = {'type': 'number', 'minimum': 0, 'maximum': 1}


def document(kind, fields, optional=()):
    properties = {'schema_version': {'const': 1}, 'kind': {'const': kind}, **fields}
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema',
            'type': 'object', 'properties': properties,
            'required': [key for key in properties if key not in optional],
            'additionalProperties': False}


SCHEMAS = {
    'cnc-toolpath-spec': document('cnc-toolpath-spec', {
        'stock_mm': {'type': 'array', 'items': POSITIVE, 'minItems': 3, 'maxItems': 3,
                     'description': 'Stock width, height and depth in mm.'},
        'cutter_diameter_mm': POSITIVE,
        'step_over': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 0.9},
        'step_down_mm': POSITIVE, 'feed_mm_per_min': POSITIVE, 'plunge_mm_per_min': POSITIVE,
        'tabs': {'type': 'object', 'properties': {
            'count': {'type': 'integer', 'minimum': 0, 'maximum': 10000}, 'width_mm': NONNEGATIVE},
            'required': ['count', 'width_mm'], 'additionalProperties': False,
            'if': {'properties': {'count': {'minimum': 1}}, 'required': ['count']},
            'then': {'properties': {'width_mm': {'exclusiveMinimum': 0}}}},
        'dialect': {'enum': ['grbl', 'linuxcnc']}}),
    'sheet-nest-spec': document('sheet-nest-spec', {
        'width_mm': POSITIVE, 'height_mm': POSITIVE, 'kerf_mm': NONNEGATIVE,
        'edge_margin_mm': NONNEGATIVE,
        'rotations_deg': {'type': 'array', 'items': {'enum': [0, 90, 180, 270]},
                          'minItems': 1, 'maxItems': 4, 'uniqueItems': True},
        'rotation_step_deg': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 360}},
        optional=('rotations_deg', 'rotation_step_deg')),
    'fff-support-estimate': document('fff-support-estimate', {
        'overhang_angle_deg': {'type': 'number', 'minimum': 0, 'maximum': 90},
        'nozzle_diameter_mm': POSITIVE, 'layer_height_mm': POSITIVE, 'infill': FRACTION,
        'support_style': {'enum': ['pillar', 'tree']}}),
}
SCHEMAS['sheet-nest-spec']['oneOf'] = [
    {'required': ['rotations_deg'], 'not': {'required': ['rotation_step_deg']}},
    {'required': ['rotation_step_deg'], 'not': {'required': ['rotations_deg']}}]

# JSON Schema treats exact integral decimal spellings as integers. The default
# type checker recognizes integral floats, but not Decimal instances.
_types = Draft202012Validator.TYPE_CHECKER
_types = _types.redefine('integer', lambda checker, value:
                         (isinstance(value, Decimal) and value.is_finite() and
                          value == value.to_integral_value()) or
                         Draft202012Validator.TYPE_CHECKER.is_type(value, 'integer'))


def _maximum(validator, maximum, instance, schema):
    # Direct Python callers may supply floats; interpret their usual JSON
    # spelling consistently with the exact JSON decoder.
    if isinstance(maximum, Decimal) and isinstance(instance, float):
        instance = Decimal(str(instance))
    yield from Draft202012Validator.VALIDATORS['maximum'](validator, maximum, instance, schema)


_ExactValidator = validators.extend(Draft202012Validator, {'maximum': _maximum}, type_checker=_types)
_VALIDATION_SCHEMAS = deepcopy(SCHEMAS)
_VALIDATION_SCHEMAS['cnc-toolpath-spec']['properties']['step_over']['maximum'] = Decimal('0.9')


def schema(kind):
    """Return an independent schema suitable for offline use."""
    return deepcopy(SCHEMAS[kind])


def validate_spec(spec):
    finite_json(spec)
    if not isinstance(spec, dict) or not isinstance(spec.get('kind'), str) or spec['kind'] not in SCHEMAS:
        raise RigError('CAD_CAM_KIND', 'Expected a supported fabrication request kind.')
    kind = spec['kind']
    discrete = [('/schema_version', spec.get('schema_version'))]
    tabs = spec.get('tabs')
    if kind == 'cnc-toolpath-spec' and isinstance(tabs, dict):
        discrete.append(('/tabs/count', tabs.get('count')))
    rotations = spec.get('rotations_deg')
    if kind == 'sheet-nest-spec' and isinstance(rotations, list):
        discrete.extend((f'/rotations_deg/{index}', value)
                        for index, value in enumerate(rotations))
    for path, value in discrete:
        if isinstance(value, RoundedJsonInteger):
            raise RigError('CAD_CAM_SCHEMA', 'Discrete value must not be rounded.', asset=path)
    error = next(_ExactValidator(_VALIDATION_SCHEMAS[kind]).iter_errors(spec), None)
    if error is not None:
        path = '/' + '/'.join(str(part) for part in error.absolute_path)
        raise RigError('CAD_CAM_SCHEMA', error.message, asset=path)
    if kind == 'sheet-nest-spec':
        margin = spec['edge_margin_mm']
        if isinstance(margin, Decimal):
            # Double at exponent zero to avoid underflow even at the smallest
            # parsed exponents. Allow one extra digit for a carry.
            sign, digits, exponent = margin.as_tuple()
            with localcontext(prec=len(digits) + 1, Emax=MAX_EMAX, clamp=0):
                doubled = Decimal((sign, digits, 0)) * 2
            double_margin = Decimal((sign, doubled.as_tuple().digits, exponent))
        else:
            double_margin = margin * 2
        if double_margin >= spec['width_mm'] or double_margin >= spec['height_mm']:
            raise RigError('CAD_CAM_SHEET_AREA', 'Edge margins must leave positive sheet width and height.')
    return {'ok': True, 'kind': kind, 'schema_version': 1}
