"""Bounded structural contracts for photometry requests; no numerical backend.

Schemas describe individual fields. validate() also checks relationships between
fields and rejects nonfinite numbers, which JSON Schema cannot express portably.
Decimal values are limited to 1024 digits and an exponent from -1000 to 1000
to bound exact arithmetic; the CLI also limits decimal tokens to 1024 characters.
"""
from decimal import Decimal
from fractions import Fraction
import math

from rig_errors import RigError, require

MAX_SAMPLES = 10001
KINDS = ('ies-luminaire-spec', 'spectral-illuminant-spec', 'exposure-scope-config')


def schemas():
    number = {'type': 'number'}
    nonnegative = {'type': 'number', 'minimum': 0}
    positive = {'type': 'number', 'exclusiveMinimum': 0}
    wave = {'type': 'number', 'minimum': 380, 'maximum': 780}
    fields = {
        KINDS[0]: dict(standard={'enum': ['LM-63-1995', 'LM-63-2002']},
                       candela_multiplier=nonnegative, luminous_flux_lumens=nonnegative,
                       tilt_policy={'enum': ['none', 'include', 'external']},
                       symmetry={'enum': ['axial', 'quadrant', 'bilateral', 'full']}),
        KINDS[1]: dict(wavelength_start_nm=wave, wavelength_end_nm=wave,
                       d_lambda_nm=positive,
                       weights={'type': 'array', 'minItems': 1, 'maxItems': MAX_SAMPLES,
                                'items': nonnegative},
                       observer={'enum': ['CIE_1931_2DEG', 'CIE_1964_10DEG']},
                       color_space={'enum': ['Linear_Rec709', 'ACEScg']}),
        KINDS[2]: dict(scope={'enum': ['false_color_ire', 'rgb_waveform', 'vectorscope']},
                       ev100=number, iso=positive, f_stop=positive, shutter_seconds=positive,
                       clipping_min=number, clipping_max=number),
    }
    result = {}
    for kind, props in fields.items():
        props = {'schema_version': {'const': 1, 'type': 'integer'},
                 'kind': {'const': kind}, **props}
        result[kind] = {'$schema': 'https://json-schema.org/draft/2020-12/schema',
                        'type': 'object', 'properties': props,
                        'required': list(props), 'additionalProperties': False}
    return result


def bounded_decimal(value):
    """Limit exact decimal arithmetic independently of the input byte limit."""
    return (value.is_finite() and len(value.as_tuple().digits) <= 1024
            and abs(value.as_tuple().exponent) <= 1000)


def _field(value, rule):
    if 'const' in rule:
        if rule.get('type') == 'integer':
            return (not isinstance(value, bool) and isinstance(value, (int, float, Decimal))
                    and (not isinstance(value, Decimal) or bounded_decimal(value))
                    and value == rule['const'])
        return type(value) is type(rule['const']) and value == rule['const']
    if 'enum' in rule:
        return isinstance(value, str) and value in rule['enum']
    if rule.get('type') == 'number':
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            return False
        if isinstance(value, Decimal) and not bounded_decimal(value):
            return False
        if isinstance(value, float) and not math.isfinite(value):
            return False
        return (('minimum' not in rule or value >= rule['minimum']) and
                ('maximum' not in rule or value <= rule['maximum']) and
                ('exclusiveMinimum' not in rule or value > rule['exclusiveMinimum']))
    if rule.get('type') == 'array':
        return (isinstance(value, list) and rule['minItems'] <= len(value) <= rule['maxItems']
                and all(_field(item, rule['items']) for item in value))
    return False


def _grid_fraction(value):
    # Only floats need their decimal spelling to avoid binary rounding artifacts.
    return Fraction(str(value) if isinstance(value, float) else value)


def validate(value):
    """Validate a request in memory, raising RigError on rejection."""
    require(isinstance(value, dict), 'PHOTOMETRY_SCHEMA', 'Expected a request object.')
    kind = value.get('kind')
    require(isinstance(kind, str) and kind in KINDS, 'PHOTOMETRY_KIND', 'Unsupported request kind.')
    properties = schemas()[kind]['properties']
    require(value.keys() == properties.keys(), 'PHOTOMETRY_SCHEMA', 'Request fields must match the contract.')
    for name, rule in properties.items():
        require(_field(value[name], rule), 'PHOTOMETRY_SCHEMA', 'Invalid field: ' + name)
    if kind == KINDS[1]:
        start, end, step = (_grid_fraction(value[name]) for name in
                            ('wavelength_start_nm', 'wavelength_end_nm', 'd_lambda_nm'))
        # Exact decimal fractions avoid rounding at grid endpoints.
        require(end >= start and start + step * (len(value['weights']) - 1) == end,
                'PHOTOMETRY_GRID', 'Weights must cover the wavelength interval at the stated step.')
    elif kind == KINDS[2]:
        require(value['clipping_min'] < value['clipping_max'], 'PHOTOMETRY_CLIPPING',
                'Clipping minimum must be less than maximum.')
    return value
