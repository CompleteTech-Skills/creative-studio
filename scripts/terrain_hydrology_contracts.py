"""Terrain v1 contracts: droplet erosion, D8 watersheds and biome splat profiles.

Importing this module loads only the standard library. Validation checks shape, bounds
and internal consistency. It reads no heightfield, moves no water and paints no map.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math

from model3d_contracts import IDENTIFIER_PATTERN
from rig_contracts import obj
from rig_errors import RigError, finite_json, require

VERSION = '1.0.0'
STAGE = 'terrain-hydrology'
EROSION, WATERSHED, BIOMES = KINDS = ('terrain-erosion-spec', 'hydrology-watershed-spec', 'biome-splat-profile')
# Splat map order: the first four are R, G, B and A, the fifth is the extra channel.
CHANNELS = ('rock', 'alpine_snow', 'forest', 'meadow', 'riparian_sand')
# The grid of scene3d_terrain.Heightfield: heights[row, column] in meters along +Y. Columns run
# along +X and rows along +Z. With +X east and +Y up, a right-handed world has north at -Z.
AXES = dict(column='+X', row='+Z', up='+Y', east='+X', north='-Z')
# (column step, row step), clockwise from east. The first of equally steep neighbors receives the water.
D8_NEIGHBORS = dict(E=(1, 0), SE=(1, 1), S=(0, 1), SW=(-1, 1), W=(-1, 0), NW=(-1, -1), N=(0, -1), NE=(1, -1))
MAX_SIDE = 2048
LIMITS = dict(grid_side_samples=MAX_SIDE, grid_side_m=1e6, droplets=MAX_SIDE**2, steps_per_droplet=4096,
              # One droplet for each sample of the largest grid, for 64 steps.
              droplet_steps=64 * MAX_SIDE**2, thermal_iterations=100_000, biome_rules=64, elevation_m=10_000)
# A floor instead of "above zero", so that dividing by a size cannot overflow.
SMALLEST_M = 1e-6
# Allows five weights that are each rounded to six decimals.
WEIGHT_SUM_TOLERANCE = 5e-6


def _nullable(schema):
    return dict(schema, type=[schema['type'], 'null'])


@lru_cache(maxsize=1)
def _definitions():
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')

    def number(low, high, meaning):
        return dict(type='number', minimum=low, maximum=high, description=meaning)

    def integer(low, high, meaning):
        return dict(type='integer', minimum=low, maximum=high, description=meaning)

    def document(kind, fields):
        return obj(dict(schema_version=dict(type='integer', const=1), kind={'const': kind}, id=identifier,
                        version=version, **fields))

    grid = dict(obj(dict(
        columns=integer(2, MAX_SIDE, 'Height samples along X.'),
        rows=integer(2, MAX_SIDE, 'Height samples along Z.'),
        width_m=number(SMALLEST_M, LIMITS['grid_side_m'], 'Distance along X from the first column to the last.'),
        depth_m=number(SMALLEST_M, LIMITS['grid_side_m'], 'Distance along Z from the first row to the last.'))),
        description='The heightfield this record is made for. Samples lie on the edges, as in Scene3D terrain.')

    erosion = document(EROSION, dict(
        grid=grid,
        seed=integer(0, 2**32 - 1, 'The only source of randomness.'),
        droplet_count=integer(0, LIMITS['droplets'], 'Droplets that fall on the whole grid. 0 skips water erosion.'),
        max_steps_per_droplet=integer(1, LIMITS['steps_per_droplet'], 'A droplet stops after this many steps.'),
        inertia=dict(type='number', minimum=0, exclusiveMaximum=1,
                     description='Share of the old direction that a droplet keeps in each step. 0 always runs '
                                 'straight downhill.'),
        sediment_capacity=number(0, 1000, 'Sediment that a droplet can carry for each meter it falls in a step, at '
                                          'its starting speed and with all its water.'),
        erode_speed=number(0, 1, 'Share of the free capacity that a droplet picks up in each step.'),
        deposit_speed=number(0, 1, 'Share of the sediment above the capacity that a droplet drops in each step.'),
        evaporation=number(0, 1, 'Share of its water that a droplet loses in each step.'),
        talus_angle_deg=dict(type='number', exclusiveMinimum=0, exclusiveMaximum=90,
                             description='Steepest slope that loose material keeps, measured from level ground.'),
        max_thermal_iterations=integer(0, LIMITS['thermal_iterations'],
                                       'Passes over the grid in which steeper slopes may slip. 0 skips slippage.')))

    watershed = document(WATERSHED, dict(
        grid=grid,
        pit_fill_tolerance_m=number(1e-9, 1, 'Least fall between two samples along the way out of a filled pit, so '
                                             'that its water keeps moving. Not part of the lake depth.'),
        min_accumulation_cells=integer(1, MAX_SIDE**2, 'A sample belongs to a stream when at least this many samples '
                                                       'drain through it, itself included.'),
        export_strahler_order={'type': 'boolean', 'description': 'Whether to export the Strahler order of streams.'}))

    def band(low, high, meaning):
        return _nullable(dict(obj(dict(
            minimum=_nullable(number(low, high, 'Start of the full effect. Null when there is no lower end.')),
            maximum=_nullable(number(low, high, 'End of the full effect. Null when there is no upper end.')),
            falloff=number(0, high - low, 'Distance outside each end over which the effect fades to nothing.'))),
            description=meaning + ' Null when it does not matter.'))

    weights = obj({name: dict(type='number', minimum=0, maximum=1) for name in CHANNELS})
    aspect = _nullable(dict(obj(dict(
        center_deg=dict(type='number', minimum=0, exclusiveMaximum=360,
                        description='Compass direction: 0 north (-Z), 90 east (+X), 180 south, 270 west.'),
        half_width_deg=dict(type='number', minimum=0, exclusiveMaximum=180,
                            description='The effect is full up to this far to either side of the center.'),
        falloff_deg=number(0, 180, 'Angle beyond that over which the effect fades to nothing.'))),
        description='Direction that the slope faces, which is downhill. Null when it does not matter.'))
    rule = obj(dict(
        id=identifier,
        elevation_m=band(-LIMITS['elevation_m'], LIMITS['elevation_m'], 'Height of the ground.'),
        slope_deg=band(0, 90, 'Slope of the ground, from 0 for level to 90 for vertical.'),
        aspect=aspect,
        moisture=band(0, 1, 'Moisture from 0 for dry to 1 for the edge of water.'),
        weights=dict(weights, description='Channels of ground that meets every condition. They add up to 1.')))
    biomes = document(BIOMES, dict(
        moisture_source=_nullable(dict(obj(dict(
            water_reach_m=number(SMALLEST_M, LIMITS['grid_side_m'],
                                 'Distance from the nearest stream or lake at which its moisture has fallen to 0.'),
            wetness_index=_nullable(dict(obj(dict(
                dry=number(-100, 100, 'Topographic wetness index that counts as moisture 0.'),
                wet=number(-100, 100, 'Topographic wetness index that counts as moisture 1.'))),
                description='Null when only the distance to water counts.')))),
            description='How moisture follows from the streams and lakes. Null when no rule uses moisture.')),
        rules=dict(type='array', minItems=1, maxItems=LIMITS['biome_rules'], items=rule,
                   description='Their order has no effect.'),
        default_weights=dict(weights, description='Channels of ground that no rule covers. They add up to 1.')))
    return {EROSION: erosion, WATERSHED: watershed, BIOMES: biomes}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime also checks values against each other.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def cell_size_m(grid):
    """Return the distance between neighboring samples along X and along Z."""
    return grid['width_m'] / (grid['columns'] - 1), grid['depth_m'] / (grid['rows'] - 1)


def _check(condition, code, message, where, **details):
    # Report the place in the document, never a name from it: a name may be private.
    require(condition, 'TERRAIN_' + code, message, asset=where, stage=STAGE, **details)


def _erosion(value):
    steps = value['droplet_count'] * value['max_steps_per_droplet']
    _check(steps <= LIMITS['droplet_steps'], 'LIMIT', 'All droplets together may take too many steps.',
           '/max_steps_per_droplet', expected=LIMITS['droplet_steps'], observed=steps)


def _watershed(value):
    samples = value['grid']['columns'] * value['grid']['rows']
    _check(value['min_accumulation_cells'] <= samples, 'THRESHOLD',
           'No stream can collect more samples than the grid has.', '/min_accumulation_cells', expected=samples,
           observed=value['min_accumulation_cells'])


def _weights(value, where):
    total = math.fsum(value.values())
    _check(abs(total - 1) <= WEIGHT_SUM_TOLERANCE, 'WEIGHTS', 'The channel weights must add up to 1.', where,
           expected=1, observed=total)


def _band(value, where):
    low, high, falloff = value['minimum'], value['maximum'], value['falloff']
    _check(low is not None or high is not None, 'BAND',
           'A condition without either end has no effect, so it must be null.', where)
    if low is not None and high is not None:
        _check(low <= high, 'BAND', 'The minimum must not be above the maximum.', where)
        _check(low < high or falloff > 0, 'BAND', 'A single value needs a falloff, or almost no ground matches.', where)


def _biomes(value):
    source, seen = value['moisture_source'], set()
    index = source and source['wetness_index']
    _check(not index or index['dry'] < index['wet'], 'MOISTURE', 'The dry index must be below the wet one.',
           '/moisture_source/wetness_index')
    _weights(value['default_weights'], '/default_weights')
    for position, rule in enumerate(value['rules']):
        where = f'/rules/{position}'
        _check(rule['id'] not in seen, 'DUPLICATE', 'Rule IDs must be unique.', where + '/id')
        seen.add(rule['id'])
        bands = [name for name in ('elevation_m', 'slope_deg', 'moisture') if rule[name] is not None]
        _check(bands or rule['aspect'] is not None, 'RULE',
               'A rule needs a condition. default_weights covers the remaining ground.', where)
        for name in bands:
            _band(rule[name], f'{where}/{name}')
        _check(rule['moisture'] is None or source is not None, 'MOISTURE',
               'A rule uses moisture, so moisture_source must not be null.', where + '/moisture')
        aspect, slope = rule['aspect'], rule['slope_deg']
        if aspect is not None:
            _check(0 < aspect['half_width_deg'] + aspect['falloff_deg'] <= 180, 'ASPECT',
                   'The half width and the falloff must add up to more than 0 and at most 180 degrees.',
                   where + '/aspect')
            # Level ground faces nowhere, so the rule has to fade out before the direction is undefined.
            _check(slope is not None and slope['minimum'] is not None and slope['minimum'] > 0
                   and slope['falloff'] <= slope['minimum'], 'ASPECT',
                   'Level ground faces no direction. A rule with an aspect needs a slope minimum above 0 '
                   'and a slope falloff that is not larger.', where + '/slope_deg')
        _weights(rule['weights'], where + '/weights')


_SEMANTICS = {EROSION: _erosion, WATERSHED: _watershed, BIOMES: _biomes}


def _check_schema(value, kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('TERRAIN_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 512.0 an integer, but it cannot be used as an array size.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('TERRAIN_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from None
    if error is None:
        return
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    message, expected = 'This value is not valid here.', {error.validator: error.validator_value}
    if error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = dict(required=[name for name in error.validator_value if name not in error.instance])
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', dict(properties=list(error.schema['properties']))
    raise RigError('TERRAIN_SCHEMA', message, stage=STAGE, asset='/' + '/'.join(map(str, error.absolute_path)),
                   expected=expected)


def validate_contract(value):
    """Validate strict shape and internal consistency; return the same record."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'TERRAIN_KIND', 'Expected a versioned terrain document.', stage=STAGE,
            expected=list(KINDS))
    _check_schema(value, kind)
    _SEMANTICS[kind](value)
    return value
