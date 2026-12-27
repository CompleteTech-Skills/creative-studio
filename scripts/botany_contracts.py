"""Version 1 tree and wind records. These contracts do not generate geometry or motion."""
from __future__ import annotations

import math
import operator
from decimal import Decimal, InvalidOperation
from rig_errors import RigError, finite_json, require

TREE, WIND = KINDS = ('botany-tree-spec', 'botany-wind-spec')
PRESETS = ('pine_conifer', 'broadleaf_oak', 'bonsai', 'palm', 'desert_shrub')
PHYLLOTAXIS = ('alternate', 'opposite', 'whorled', 'fibonacci')
LIMITS = dict(depth=12, max_segments=25000, harmonics=64, record_bytes=1024 * 1024)


class JsonFloat(float):
    """Retain a JSON number's spelling for exact schema comparisons."""
    def __new__(cls, token):
        value = super().__new__(cls, token)
        value.token = token
        return value


def _decimal(value):
    token = value.token if isinstance(value, JsonFloat) else str(value)
    try:
        return Decimal(token)
    except InvalidOperation:
        # A finite float with an exponent too small for Decimal is effectively
        # infinitesimal for every bound in these schemas; retain its sign.
        mantissa = token.lower().split('e', 1)[0]
        if not any(ch in '123456789' for ch in mantissa):
            return Decimal(0)
        return Decimal('-1e-1000') if token.startswith('-') else Decimal('1e-1000')


def _object(properties):
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)


def schemas():
    """Return fresh Draft 2020-12 schemas; direction normalization is checked separately."""
    number = lambda **bounds: dict(type='number', **bounds)
    unit_interval = number(minimum=0, maximum=1)
    bias = number(minimum=-1, maximum=1)
    common = dict(schema_version=dict(type='integer', const=1))
    tree = _object(dict(common, kind={'const': TREE}, seed=dict(type='integer', minimum=0, maximum=2**32-1),
                        preset=dict(enum=list(PRESETS)), depth=dict(type='integer', minimum=1, maximum=12),
                        max_segments=dict(type='integer', minimum=1, maximum=25000),
                        stem_radius_m=number(exclusiveMinimum=0), radius_exponent=number(minimum=1.5, maximum=3),
                        apical_dominance=unit_interval, gravitropism=bias, phototropism=bias,
                        phyllotaxis=dict(enum=list(PHYLLOTAXIS)), units={'const': 'm'}))
    harmonic = _object(dict(multiplier=dict(type='integer', minimum=1), amplitude=number(minimum=0),
                            phase=number(description='Phase in radians.')))
    wind = _object(dict(common, kind={'const': WIND}, loop_period_s=number(exclusiveMinimum=0),
                        direction=dict(type='array', minItems=2, maxItems=2, items=bias,
                                       description='Horizontal unit vector [X, Z].'),
                        harmonics=dict(type='array', minItems=1, maxItems=LIMITS['harmonics'], items=harmonic),
                        phase_weights=_object(dict(trunk=unit_interval, branch=unit_interval, leaf=unit_interval)),
                        units={'const': 's'}))
    return {kind + '.schema.json': dict(document, **{'$schema': 'https://json-schema.org/draft/2020-12/schema',
                                                      'title': kind + ' v1'})
            for kind, document in ((TREE, tree), (WIND, wind))}


def validate_contract(value):
    """Check structure, finite values and unit direction; return the input unchanged."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'BOTANY_KIND', 'Expected a tree or wind record.', stage='botany')
    try:
        from jsonschema import Draft202012Validator, ValidationError, validators
    except ImportError as exc:
        raise RigError('BOTANY_DEPENDENCY', 'Install the repository JSON Schema dependency.', stage='botany') from exc
    def integer(checker, item):
        if type(item) is int:
            return True
        if isinstance(item, float):
            number = _decimal(item)
            return number == number.to_integral_value()
        return False

    types = Draft202012Validator.TYPE_CHECKER.redefine('integer', integer)
    def bound(comparison):
        def check(validator, limit, instance, schema):
            if validator.is_type(instance, 'number') and comparison(_decimal(instance), _decimal(limit)):
                yield ValidationError('This number is outside its allowed range.')
        return check

    bounds = {name: bound(comparison) for name, comparison in (
        ('minimum', operator.lt), ('maximum', operator.gt),
        ('exclusiveMinimum', operator.le), ('exclusiveMaximum', operator.ge))}
    validator = validators.extend(Draft202012Validator, validators=bounds, type_checker=types)(
        schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except (ValueError, OverflowError):
        raise RigError('BOTANY_SCHEMA', 'A value is outside its allowed range.', stage='botany') from None
    require(error is None, 'BOTANY_SCHEMA', 'Record does not match its schema.', stage='botany')
    if kind == WIND:
        require(abs(math.hypot(*value['direction']) - 1) <= 1e-6, 'BOTANY_DIRECTION',
                'Wind direction must be a unit horizontal vector.', stage='botany', asset='/direction')
    return value
