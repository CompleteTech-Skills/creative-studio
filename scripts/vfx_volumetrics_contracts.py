"""Declarative v1 cloud and particle records; no simulation or cache generation.

Cloud dimensions count voxels; density_scale and absorption are non-negative.
Particle positions and radii are in meters, velocities in meters per second,
frame numbers are integers, and iso_level is a positive density threshold.
The schemas describe structure; validate_contract also enforces aggregate limits.
"""
from copy import deepcopy
import math

from rig_contracts import obj
from rig_errors import RigError, finite_json, require

VERSION = '1.0.0'
CLOUD, SPLASH = KINDS = ('volume-cloud-field', 'particle-splash-cache')
DEFAULT_LIMITS = dict(voxels=16_777_216, particles=250_000, frames=10_000,
                      input_bytes=32 * 1024 * 1024)
STAGE = 'vfx-volumetrics'


def schemas():
    number = dict(type='number')
    nonnegative = dict(type='number', minimum=0)
    positive = dict(type='number', exclusiveMinimum=0)
    vector = dict(type='array', minItems=3, maxItems=3, items=number)
    frame = obj(dict(frame=dict(type='integer', minimum=0),
                     points=dict(type='array', maxItems=DEFAULT_LIMITS['particles'], items=vector),
                     radii=dict(type='array', maxItems=DEFAULT_LIMITS['particles'], items=positive),
                     velocities=dict(type='array', maxItems=DEFAULT_LIMITS['particles'], items=vector)),
                required=['frame', 'points', 'radii'])
    common = dict(schema_version=dict(type='integer', const=1))
    cloud = obj(dict(**common, kind={'const': CLOUD},
                     dimensions=dict(type='array', minItems=3, maxItems=3,
                                     items=dict(type='integer', minimum=1, maximum=DEFAULT_LIMITS['voxels'])),
                     seed=dict(type='integer', minimum=0, maximum=2**63-1),
                     noise=dict(enum=['worley', 'perlin', 'worley-perlin']),
                     density_scale=nonnegative, absorption=nonnegative,
                     anisotropy=dict(type='number', minimum=-0.95, maximum=0.95),
                     scattering_albedo=dict(type='number', minimum=0, maximum=1)))
    splash = obj(dict(**common, kind={'const': SPLASH}, iso_level=positive,
                      velocity_export=dict(enum=['none', 'per-particle']),
                      frames=dict(type='array', minItems=1, maxItems=DEFAULT_LIMITS['frames'], items=frame)))
    return {kind + '.schema.json': dict(deepcopy(schema),
            **{'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': kind + ' v1'})
            for kind, schema in ((CLOUD, cloud), (SPLASH, splash))}


def _check(condition, message, asset='/'):
    require(condition, 'VFX_VOLUMETRICS_CONTRACT', message, stage=STAGE, asset=asset)


def _json_integer(value):
    return type(value) is int or (type(value) is float and math.isfinite(value) and value.is_integer())


def _preflight(value):
    """Reject aggregate work before walking or validating individual payload elements."""
    if not isinstance(value, dict):
        return
    if value.get('kind') == CLOUD:
        dimensions = value.get('dimensions')
        if isinstance(dimensions, list) and len(dimensions) == 3 and all(_json_integer(x) and x > 0 for x in dimensions):
            product = 1
            for dimension in dimensions:
                _check(dimension <= DEFAULT_LIMITS['voxels'] // product, 'Voxel count exceeds the limit.', '/dimensions')
                product *= int(dimension)
    if value.get('kind') == SPLASH:
        frames = value.get('frames')
        if isinstance(frames, list):
            _check(len(frames) <= DEFAULT_LIMITS['frames'], 'Frame count exceeds the limit.', '/frames')
            # Include every attribute array, even if counts do not agree.
            counts = dict(points=0, radii=0, velocities=0)
            for frame in frames:
                if isinstance(frame, dict):
                    for field in counts:
                        items = frame.get(field)
                        if isinstance(items, list):
                            counts[field] += len(items)
                            _check(counts[field] <= DEFAULT_LIMITS['particles'],
                                   'Aggregate particle attributes exceed the limit.', '/frames')


def validate_contract(value):
    """Validate an in-memory record; caller must bound its encoded input before parsing."""
    _preflight(value)
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    _check(isinstance(kind, str) and kind in KINDS, 'Unknown contract kind.', '/kind')
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('VFX_VOLUMETRICS_DEPENDENCY', 'Install requirements-rig.txt.', stage=STAGE) from exc
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: _json_integer(item))
    strict = strict.redefine('number', lambda checker, item: type(item) is int or
                             (type(item) is float and math.isfinite(item)))
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except (ValueError, OverflowError):
        raise RigError('VFX_VOLUMETRICS_CONTRACT', 'A number is outside the supported range.', stage=STAGE) from None
    if error is not None:
        raise RigError('VFX_VOLUMETRICS_CONTRACT', 'Invalid contract structure or value.', stage=STAGE,
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    if kind == SPLASH:
        last = -1
        for index, frame in enumerate(value['frames']):
            where = f'/frames/{index}'
            _check(frame['frame'] > last, 'Frame numbers must increase.', where + '/frame')
            last = frame['frame']
            count = len(frame['points'])
            _check(len(frame['radii']) == count, 'Radii must match point count.', where + '/radii')
            velocities = frame.get('velocities')
            if value['velocity_export'] == 'per-particle':
                _check(velocities is not None and len(velocities) == count,
                       'Velocities must match point count.', where + '/velocities')
            else:
                _check(velocities is None, 'Velocities require per-particle export.', where + '/velocities')
    return value
