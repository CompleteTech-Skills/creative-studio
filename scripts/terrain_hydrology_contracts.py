"""Version 1 terrain request contracts; validation requires only the standard library.

Intervals are inclusive [minimum, maximum]. Elevation uses caller units, slope
and aspect use degrees, and moisture and channel weights are normalized.
"""
import math

CHANNELS = ('rock', 'alpine_snow', 'forest', 'meadow', 'riparian_sand')
MAX_DROPLETS = 10_000_000


def _object(properties, required=None):
    return {'type': 'object', 'properties': properties, 'additionalProperties': False,
            'required': list(properties if required is None else required)}


def _number(low=None, high=None):
    result = {'type': 'number'}
    if low is not None:
        result['minimum'] = low
    if high is not None:
        result['maximum'] = high
    return result


def _interval(low=None, high=None):
    return {'type': 'array', 'minItems': 2, 'maxItems': 2, 'items': _number(low, high)}


def schemas():
    """Return fresh draft 2020-12 structural schemas keyed by request kind.

    Runtime validation also enforces finite numbers, ordered intervals, and
    weights summing to one within an absolute tolerance of 1e-9.
    """
    grid = {'grid_width': {'type': 'integer', 'minimum': 2, 'maximum': 2048},
            'grid_height': {'type': 'integer', 'minimum': 2, 'maximum': 2048}}
    common = {'schema_version': {'type': 'integer', 'const': 1}}
    kinds = {
        'terrain-erosion-spec': {**grid,
            'droplet_count': {'type': 'integer', 'minimum': 0, 'maximum': MAX_DROPLETS},
            'inertia': _number(0, 1), 'sediment_capacity': _number(0),
            'erode_speed': _number(0, 1), 'deposit_speed': _number(0, 1),
            'evaporation': _number(0, 1),
            'talus_angle_deg': {'type': 'number', 'exclusiveMinimum': 0, 'exclusiveMaximum': 90},
            'seed': {'type': 'integer', 'minimum': 0, 'maximum': 2**32 - 1}},
        'hydrology-watershed-spec': {**grid, 'pit_fill_tolerance': _number(0),
            'min_stream_accumulation': {'type': 'integer', 'minimum': 1},
            'export_strahler_order': {'type': 'boolean'}},
        'biome-splat-profile': {'rules': {'type': 'array', 'minItems': 1,
            'maxItems': 256, 'items': _object({
                'elevation': _interval(), 'slope': _interval(0, 90),
                'aspect': _interval(0, 360), 'moisture': _interval(0, 1),
                'weights': {**_object({name: _number(0, 1) for name in CHANNELS}, []),
                            'minProperties': 1}})}}}
    return {kind: {'$schema': 'https://json-schema.org/draft/2020-12/schema',
                   'title': kind, **_object({**common, 'kind': {'const': kind, 'type': 'string'}, **fields})}
            for kind, fields in kinds.items()}


def _check(value, schema, path):
    def fail(message):
        raise ValueError(f'{path}: {message}')

    kind = schema.get('type')
    matches = {'object': lambda v: type(v) is dict, 'array': lambda v: type(v) is list,
               'integer': lambda v: type(v) is int or (type(v) is float and v.is_integer()),
               'number': lambda v: type(v) in (int, float),
               'string': lambda v: type(v) is str, 'boolean': lambda v: type(v) is bool}
    if kind and not matches[kind](value):
        fail(f'expected {kind}')
    if 'const' in schema and value != schema['const']:
        fail('unexpected value')
    if kind in ('number', 'integer'):
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            fail('number must be finite')
        for keyword, condition in (('minimum', lambda x: value >= x),
                                   ('maximum', lambda x: value <= x),
                                   ('exclusiveMinimum', lambda x: value > x),
                                   ('exclusiveMaximum', lambda x: value < x)):
            if keyword in schema and not condition(schema[keyword]):
                fail(f'violates {keyword} {schema[keyword]}')
    elif kind == 'object':
        props = schema['properties']
        if set(value) - set(props) or set(schema.get('required', [])) - set(value):
            fail('unexpected or missing properties')
        if len(value) < schema.get('minProperties', 0):
            fail('too few properties')
        for key, item in value.items():
            _check(item, props[key], f'{path}.{key}')
    elif kind == 'array':
        if len(value) < schema.get('minItems', 0) or len(value) > schema.get('maxItems', float('inf')):
            fail('invalid array length')
        for index, item in enumerate(value):
            _check(item, schema['items'], f'{path}[{index}]')


def validate(request):
    """Validate a request or raise ValueError; return the original request."""
    if type(request) is not dict or type(request.get('kind')) is not str:
        raise ValueError('request must have a recognized kind')
    schema = schemas().get(request['kind'])
    if schema is None:
        raise ValueError('unknown request kind')
    _check(request, schema, '$')
    if request['kind'] == 'biome-splat-profile':
        for index, rule in enumerate(request['rules']):
            for name in ('elevation', 'slope', 'aspect', 'moisture'):
                if rule[name][0] > rule[name][1]:
                    raise ValueError(f'$.rules[{index}].{name}: minimum exceeds maximum')
            if not math.isclose(math.fsum(rule['weights'].values()), 1.0, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f'$.rules[{index}].weights: weights must sum to 1')
    return request
