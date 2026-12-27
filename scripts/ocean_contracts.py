"""Ocean wave and floating body v1 contracts; importing them loads only the standard library.

Validation checks shape, bounds and internal consistency. It builds no water surface and moves no body.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
import random

from camera3d_contracts import ID, PATH, SHA, VERSION as SEMVER, arr, enum, integer, nullable, obj, portable_path
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'ocean'
WAVE, BODY = KINDS = ('ocean-wave-spec', 'buoyancy-body-spec')
SOLVERS = GERSTNER, PHILLIPS, JONSWAP = ('gerstner_trochoid', 'phillips_fft', 'jonswap_fft')
# The fields that belong to some solvers only. They are null for the others.
SOLVER_FIELDS = dict(fetch_m=(JONSWAP,), peak_enhancement=(JONSWAP,), choppiness=(PHILLIPS, JONSWAP),
                     wave_count=(GERSTNER,), steepness=(GERSTNER,))
HULL_FORMATS = ('.glb', '.obj')
# Values for authors. No field has a default, so a missing one is an error.
STANDARD_GRAVITY_M_S2 = -9.80665
SEAWATER_KG_M3 = 1025.0
PHILLIPS_ALPHA = .0081
# Dimensionless fetch, g * fetch / wind^2, at which the peak of JONSWAP reaches that of a fully grown sea:
# 22 / fetch^(1/3) = 0.877 / 1.026. Its lower end is that of the JONSWAP measurements.
FETCH_RATIO = (.1, (22 * 1.026 / .877) ** 3)
# A tile holds this many of the wind's main waves. With fewer, a spectrum on the grid misses its height.
TILE_WAVES = {GERSTNER: 1, PHILLIPS: 2, JONSWAP: 2}
EDGES_PER_WAVE = 8
# A hull lighter than this share of the water that its box could displace was given in the wrong unit.
LIGHTEST_SHARE = 1e-5
LIMITS = dict(grid_resolution=256, domain_extent_m=10_000, loop_period_s=3600, wind_speed_m_s=50, wavelength_m=1000,
              fetch_m=5_000_000, wave_count=64, steepness=.95, mass_kg=1e9, fluid_density_kg_m3=20_000,
              coordinate_m=1000, inertia_kg_m2=1e15, drag_area_m2=1e6, angular_drag_m5=1e12, damping_per_s=100,
              extensions=32, record_bytes=1024 ** 2, file_bytes=256 * 1024 ** 2, total_bytes=1024 ** 3)
MINIMUMS = dict(grid_resolution=8, domain_extent_m=.1, wind_speed_m_s=.5, wavelength_m=.05, directional_spread_rad=.2,
                mass_kg=1e-4, fluid_density_kg_m3=50)
# Every record repeats its block, so a reader never has to guess a unit, a direction or a sign.
_AXES = dict(unit='meter', axes='right-handed-y-up-z-forward', gravity='acceleration-along-plus-y-so-down-is-negative')
CONVENTIONS = {
    WAVE: dict(_AXES, azimuth='about-plus-y-from-plus-z-toward-plus-x-where-wind-and-waves-go',
               height='amplitude*cos(k.x-omega*t+phase)', dispersion='deep-water-omega^2=g*k-in-whole-cycles-per-loop',
               wind='10-meters-above-the-water', level='y=0-is-calm-water', time_zero='start-of-the-loop'),
    BODY: dict(_AXES, hull='bow-plus-z-and-port-plus-x-in-the-coordinates-of-its-file',
               buoyancy='-density*gravity*submerged_volume-along-plus-y-at-the-center-of-buoyancy',
               torque='(center_of_buoyancy-center_of_mass)-cross-force', inertia='about-the-center-of-mass',
               drag='against-the-motion-relative-to-the-water')}


@lru_cache(maxsize=1)
def _definitions():
    file = obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS['file_bytes'])))

    def described(schema, meaning):
        return dict(schema, description=meaning)

    def number(low, high, meaning):
        return dict(type='number', minimum=low, maximum=high, description=meaning)

    def limited(name, meaning):
        return number(MINIMUMS.get(name, 0), LIMITS[name], meaning)

    def triple(high, meaning, low=0):
        return described(arr(dict(type='number', minimum=low, maximum=high), 3, 3), meaning)

    def document(kind, fields):
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind}, id=ID, version=SEMVER,
                      conventions={'const': CONVENTIONS[kind]}, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        extensions = arr(obj(dict(namespace=ID, payload=file)), 0, LIMITS['extensions'])
        return obj(dict(fields, extensions=extensions), fields)

    gravity = number(-50, -.1, 'Acceleration along +Y in meters per second squared. -9.80665 on Earth.')
    far = LIMITS['coordinate_m']
    spectra = 'Only for phillips_fft and jonswap_fft, otherwise null.'
    return {
        WAVE: document(WAVE, dict(
            solver=described(enum(*SOLVERS), 'How the waves are chosen and what sets their height.'),
            grid_resolution=described(integer(MINIMUMS['grid_resolution'], LIMITS['grid_resolution']),
                                      'Samples along each side of the square tile.'),
            domain_extent_m=limited('domain_extent_m', 'Side of the tile, which repeats along X and Z.'),
            loop_period_s=dict(type='number', exclusiveMinimum=0, maximum=LIMITS['loop_period_s'],
                               description='The surface repeats exactly after this many seconds.'),
            gravity_m_s2=gravity,
            wind_speed_m_s=limited('wind_speed_m_s', 'Speed 10 m above the water. It sets the length of the waves.'),
            wind_azimuth_rad=number(-2 * math.pi, 2 * math.pi, 'Where wind and waves go: 0 is +Z, pi/2 is +X.'),
            directional_spread_rad=number(MINIMUMS['directional_spread_rad'], 1.4, 'Standard deviation of the '
                                          'directions of the waves around the wind.'),
            min_wavelength_m=limited('wavelength_m', 'Shorter waves are left out of the surface.'),
            fetch_m=nullable(number(1, LIMITS['fetch_m'], 'Length of open water that the wind has blown over. Only '
                                                          'for jonswap_fft, otherwise null.')),
            peak_enhancement=nullable(number(1, 7, 'The factor gamma of the peak, 3.3 on average. Only for '
                                                   'jonswap_fft, otherwise null.')),
            choppiness=nullable(number(0, 1, 'Share of the sideways motion of real water. 1 is a real wave, 0 only '
                                             'moves up and down. ' + spectra)),
            wave_count=nullable(described(integer(1, LIMITS['wave_count']), 'Number of waves. Only for '
                                          'gerstner_trochoid, otherwise null.')),
            steepness=nullable(number(0, LIMITS['steepness'], 'Sum of wavenumber times amplitude over all waves. '
                                      '0 is calm water, and crests would fold from 1 on. Only for gerstner_trochoid, '
                                      'otherwise null.')),
            seed=described(integer(0, 2 ** 32 - 1), 'The only source of randomness. It sets the phases.'))),
        BODY: document(BODY, dict(
            hull=obj(dict(
                file=described(file, 'A .glb or .obj file with the closed outer surface of the hull, in meters.'),
                min_corner_m=triple(far, 'Smallest x, y and z of the mesh.', -far),
                max_corner_m=triple(far, 'Greatest x, y and z of the mesh.', -far))),
            fluid_density_kg_m3=limited('fluid_density_kg_m3', 'Seawater has about 1025, fresh water 1000.'),
            gravity_m_s2=gravity,
            mass_kg=limited('mass_kg', 'Everything that floats, cargo and trapped air included.'),
            center_of_mass_m=triple(far, 'x, y and z in the coordinates of the mesh, not from its middle.', -far),
            inertia_kg_m2=nullable(described(
                arr(triple(LIMITS['inertia_kg_m2'], 'One row.', -LIMITS['inertia_kg_m2']), 3, 3),
                'Inertia tensor about the center of mass, along the axes of the mesh. Null for a hull that is filled '
                'evenly.')),
            linear_drag_area_m2=triple(LIMITS['drag_area_m2'], 'Drag coefficient times area for motion along x, y '
                                                               'and z of the hull, all of it under water.'),
            angular_drag_m5=triple(LIMITS['angular_drag_m5'], 'The same for turning about x, y and z of the hull.'),
            linear_damping_per_s=triple(LIMITS['damping_per_s'], 'Resistance in proportion to the speed along x, y '
                                        'and z of the hull, per mass. It lets a body come to rest.'),
            angular_damping_per_s=triple(LIMITS['damping_per_s'], 'The same for turning about x, y and z of the '
                                         'hull, per inertia.')))}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime checks wavelengths, loops, buoyancy, inertia and files.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def file_references(value):
    """Return (location, record) for each file a structurally valid document declares."""
    hull = [('/hull/file', value['hull']['file'])] if value['kind'] == BODY else []
    return hull + [(f'/extensions/{index}/payload', item['payload'])
                   for index, item in enumerate(value.get('extensions', []))]


def _check(condition, code, message, where, **details):
    require(condition, 'OCEAN_' + code, message, asset=where, stage=STAGE, **details)


# What a wave record means in numbers, for the steps that use it

def peak_frequency(spec):
    """Return the angular frequency in rad/s at which the wind of a record puts most energy into its waves."""
    gravity, wind = -spec['gravity_m_s2'], spec['wind_speed_m_s']
    if spec['solver'] == JONSWAP:
        return 22 * (gravity ** 2 / (wind * spec['fetch_m'])) ** (1 / 3)
    return .8 ** .25 * gravity / wind


def spectral_density(spec, k):
    """Return the variance of the height per area of wavenumbers, in m^4, summed over all directions.

    Multiply by the share of a direction, per radian, to get the density at one wave vector.
    """
    gravity, wind = -spec['gravity_m_s2'], spec['wind_speed_m_s']
    if spec['solver'] != JONSWAP:
        return PHILLIPS_ALPHA / 2 * math.exp(-(gravity / (wind ** 2 * k)) ** 2) / k ** 4
    omega, peak = math.sqrt(gravity * k), peak_frequency(spec)
    alpha = .076 * (wind ** 2 / (spec['fetch_m'] * gravity)) ** .22
    width = .07 if omega <= peak else .09
    enhancement = spec['peak_enhancement'] ** math.exp(-((omega - peak) / (width * peak)) ** 2 / 2)
    # alpha * g^2 / omega^5 per frequency, times d(omega)/dk = omega / (2 k), divided by k for the ring.
    return alpha / 2 * math.exp(-1.25 * (peak / omega) ** 4) * enhancement / k ** 4


def direction_share(spread_rad, cosine):
    """Return the share of the energy per radian at an angle to the wind with this cosine: N * cos(angle / 2)^(2 s)."""
    power = 2 / spread_rad ** 2 - 1
    scale = math.exp(math.lgamma(power + 1) - math.lgamma(power + .5)) / (2 * math.sqrt(math.pi))
    return scale * max(0., (1 + cosine) / 2) ** power


def cycles_per_loop(spec, k):
    """Return how often a wave of this wavenumber passes in one loop: a whole number, a half rounds up, at least 1."""
    return max(1, math.floor(math.sqrt(-spec['gravity_m_s2'] * k) * spec['loop_period_s'] / (2 * math.pi) + .5 + 1e-9))


def _ring_order(size):
    """Yield every pair of whole numbers except (0, 0): square rings from the inside out, then by the first number."""
    for ring in range(1, size + 1):
        for first in range(-ring, ring + 1):
            for second in range(-ring, ring + 1) if abs(first) == ring else (-ring, ring):
                yield first, second


def _wave_limit(spec):
    """Return the greatest n_x^2 + n_z^2 of a wave that is not shorter than min_wavelength_m."""
    return math.floor((spec['domain_extent_m'] / spec['min_wavelength_m']) ** 2 * (1 + 1e-9))


def wave_components(spec):
    """Return the waves of a valid ocean-wave-spec as (n_x, n_z, cycles, amplitude_m, phase_rad).

    n_x and n_z count the waves along the sides of the tile, so k = 2 * pi / domain_extent_m * (n_x, n_z)
    points the way the wave goes. cycles counts them during the loop: omega = 2 * pi * cycles / loop_period_s.
    """
    step, limit, count = 2 * math.pi / spec['domain_extent_m'], _wave_limit(spec), spec['wave_count']
    wind_x, wind_z = math.sin(spec['wind_azimuth_rad']), math.cos(spec['wind_azimuth_rad'])
    draw, waves = random.Random(spec['seed']).random, []
    for n_x, n_z in _ring_order(math.isqrt(limit)):
        phase, square = 2 * math.pi * draw(), n_x * n_x + n_z * n_z  # A skipped place uses up its number too.
        if square <= limit:
            length = math.sqrt(square)
            k = step * length
            density = spectral_density(spec, k) * direction_share(spec['directional_spread_rad'],
                                                                 (n_x * wind_x + n_z * wind_z) / length)
            waves.append((n_x, n_z, cycles_per_loop(spec, k), step * math.sqrt(2 * density), phase))
    if spec['solver'] == GERSTNER:
        def slope(wave):
            return step * math.hypot(wave[0], wave[1]) * wave[3]

        # Nine digits, so that waves which mirror each other stay in order on every platform.
        chosen = set(sorted(range(len(waves)), key=lambda index: (-float(f'{slope(waves[index]):.8e}'), index))[:count])
        waves = [wave for index, wave in enumerate(waves) if index in chosen]
        scale = spec['steepness'] / math.fsum(map(slope, waves))
        waves = [(*wave[:3], wave[3] * scale, wave[4]) for wave in waves]
    return waves


def surface_point(spec, waves, x, z, seconds):
    """Return where the water that rests at (x, 0, z) is at a time: the definition, one point at a time."""
    step, sideways = 2 * math.pi / spec['domain_extent_m'], 1 if spec['choppiness'] is None else spec['choppiness']
    points = []
    for n_x, n_z, cycles, amplitude, phase in waves:
        angle = step * (n_x * x + n_z * z) - 2 * math.pi * cycles * seconds / spec['loop_period_s'] + phase
        shift = sideways * amplitude * math.sin(angle) / math.hypot(n_x, n_z)
        points.append((-n_x * shift, amplitude * math.cos(angle), -n_z * shift))
    dx, dy, dz = (math.fsum(part) for part in zip(*points))
    return x + dx, dy, z + dz


def describe_sea(spec):
    """Return the main sizes of the sea of a valid ocean-wave-spec."""
    waves, peak = wave_components(spec), peak_frequency(spec)
    shortest = spec['domain_extent_m'] / math.sqrt(max(wave[0] ** 2 + wave[1] ** 2 for wave in waves))
    return dict(waves=len(waves), peak_wavelength_m=-2 * math.pi * spec['gravity_m_s2'] / peak ** 2,
                peak_period_s=2 * math.pi / peak, shortest_wavelength_m=shortest,
                significant_wave_height_m=4 * math.sqrt(math.fsum(wave[3] ** 2 for wave in waves) / 2),
                max_hull_edge_m=shortest / EDGES_PER_WAVE)


# What a body record means in numbers

def buoyancy(body, submerged_volume_m3, center_of_buoyancy_m, center_of_mass_m):
    """Return (force in N, torque in N m about the center of mass) in world axes; both centers are world positions."""
    lift = -body['fluid_density_kg_m3'] * body['gravity_m_s2'] * submerged_volume_m3
    x, _, z = (a - b for a, b in zip(center_of_buoyancy_m, center_of_mass_m))
    return [0., lift, 0.], [-z * lift, 0., x * lift]  # (x, y, z) cross (0, lift, 0)


def water_resistance(body, submerged_share, velocity_m_s, angular_velocity_rad_s, inertia_kg_m2):
    """Return (force in N, torque in N m about the center of mass) in hull axes.

    The velocities are those of the body relative to the water, in hull axes. submerged_share is the
    submerged volume divided by the whole volume of the hull.
    """
    half = body['fluid_density_kg_m3'] / 2

    def resist(areas, rates, speeds, momentum):
        return [-submerged_share * (half * area * abs(speed) * speed + rate * part)
                for area, rate, speed, part in zip(areas, rates, speeds, momentum)]

    spin = [math.fsum(a * b for a, b in zip(row, angular_velocity_rad_s)) for row in inertia_kg_m2]
    return (resist(body['linear_drag_area_m2'], body['linear_damping_per_s'], velocity_m_s,
                   [body['mass_kg'] * speed for speed in velocity_m_s]),
            resist(body['angular_drag_m5'], body['angular_damping_per_s'], angular_velocity_rad_s, spin))


# Checks of a record

def _wave(value):
    solver, extent, shortest = value['solver'], value['domain_extent_m'], value['min_wavelength_m']
    for name, solvers in SOLVER_FIELDS.items():
        _check((value[name] is not None) == (solver in solvers), 'SOLVER', 'This solver needs a value here.'
               if solver in solvers else 'This solver does not use this field, so it must be null.', '/' + name)
    # Half the samples or more in one wave: the grid would show a longer wave instead.
    finest = extent / ((value['grid_resolution'] - 1) // 2)
    _check(shortest >= finest * (1 - 1e-9), 'GRID', 'The grid is too coarse for waves this short.',
           '/min_wavelength_m', expected=dict(minimum=finest), observed=shortest)
    gravity, wind = -value['gravity_m_s2'], value['wind_speed_m_s']
    if solver == JONSWAP:
        least, most = (ratio * wind ** 2 / gravity for ratio in FETCH_RATIO)
        _check(least <= value['fetch_m'] <= most, 'FETCH', 'JONSWAP does not describe this fetch at this wind. Beyond '
               'the maximum, the sea is fully grown.', '/fetch_m', expected=dict(minimum=least, maximum=most),
               observed=value['fetch_m'])
    peak = peak_frequency(value)
    period, length, tiles = 2 * math.pi / peak, 2 * math.pi * gravity / peak ** 2, TILE_WAVES[solver]
    _check(extent >= tiles * length * (1 - 1e-9), 'EXTENT', 'The tile is too small for the main waves of this wind. '
           'Enlarge it or lower the wind.', '/domain_extent_m', expected=dict(minimum=tiles * length), observed=extent)
    _check(shortest <= length / tiles * (1 + 1e-9), 'WAVELENGTH', 'This would leave out the main waves of this wind.',
           '/min_wavelength_m', expected=dict(maximum=length / tiles), observed=shortest)
    _check(value['loop_period_s'] >= period * (1 - 1e-9), 'LOOP', 'The main waves of this wind need longer than the '
           'loop to pass once, so they would run too fast.', '/loop_period_s', expected=dict(minimum=period),
           observed=value['loop_period_s'])
    if solver == GERSTNER:
        limit = _wave_limit(value)
        size = math.isqrt(limit)
        waves = sum(2 * math.isqrt(limit - first * first) + 1 for first in range(-size, size + 1)) - 1
        _check(value['wave_count'] <= waves, 'COUNT', 'Fewer different waves than this fit on the tile.',
               '/wave_count', expected=dict(maximum=waves), observed=value['wave_count'])


def _inertia(rows, mass, sides):
    where = '/inertia_kg_m2'
    largest = max(abs(item) for row in rows for item in row)
    _check(largest > 0, 'INERTIA', 'A body that floats has an inertia about every axis.', where)
    # Twice the diagonal in every direction leaves room for a mast that is not part of the hull.
    most = 4 * mass * math.fsum(side ** 2 for side in sides)
    _check(largest <= most, 'INERTIA', 'This inertia is too great for the mass and size of the hull. Check its unit.',
           where, expected=dict(maximum=most), observed=largest)
    (a, b, c), (b2, d, e), (c2, e2, f) = [[item / largest for item in row] for row in rows]
    slack = 1e-9
    _check(max(abs(b - b2), abs(c - c2), abs(e - e2)) <= slack, 'INERTIA', 'The tensor must be symmetric.', where)
    # No principal moment exceeds the sum of the other two: trace / 2 * identity - tensor has no negative eigenvalue.
    x, y, z = ((a + d + f) / 2 - part for part in (a, d, f))
    _check(min(x, y, z, x * y - b * b, x * z - c * c, y * z - e * e,
               x * y * z - 2 * b * c * e - x * e * e - y * c * c - z * b * b) >= -slack, 'INERTIA',
           'No real body has these moments: one exceeds the sum of the other two.', where)
    # No moment is negative now, so the determinant shows whether one of them is 0.
    _check(a * d * f + 2 * b * c * e - a * e * e - d * c * c - f * b * b > slack, 'INERTIA',
           'A body that floats has an inertia about every axis.', where)


def _body(value):
    hull, mass = value['hull'], value['mass_kg']
    _check(hull['file']['path'].lower().endswith(HULL_FORMATS), 'HULL', 'The hull must be a .glb or .obj file, which '
           'needs no other file for its shape.', '/hull/file', expected=list(HULL_FORMATS))
    corners = list(zip(hull['min_corner_m'], hull['max_corner_m']))
    for axis, (low, high) in enumerate(corners):
        _check(low < high, 'HULL', 'The greatest coordinate must be above the smallest.', f'/hull/max_corner_m/{axis}',
               expected=dict(above=low), observed=high)
    sides = [high - low for low, high in corners]
    for axis, ((low, high), here) in enumerate(zip(corners, value['center_of_mass_m'])):
        _check(low <= here <= high, 'MASS', 'The center of mass is outside the box around the hull.',
               f'/center_of_mass_m/{axis}', expected=dict(minimum=low, maximum=high), observed=here)
    most = value['fluid_density_kg_m3'] * math.prod(sides)
    _check(mass < most, 'FLOAT', 'This body sinks: it is heavier than the water that the box around it holds.',
           '/mass_kg', expected=dict(below=most), observed=mass)
    _check(mass >= LIGHTEST_SHARE * most, 'FLOAT', 'This body is far too light for its size. Check the units of the '
           'hull and the mass.', '/mass_kg', expected=dict(minimum=LIGHTEST_SHARE * most), observed=mass)
    if value['inertia_kg_m2'] is not None:
        _inertia(value['inertia_kg_m2'], mass, sides)


_SEMANTICS = {WAVE: _wave, BODY: _body}


def check_pair(wave, body):
    """Check that a valid wave record and a valid body record describe the same place."""
    _check(wave['gravity_m_s2'] == body['gravity_m_s2'], 'GRAVITY', 'The waves and the body need the same gravity.',
           '/gravity_m_s2', expected=wave['gravity_m_s2'], observed=body['gravity_m_s2'])


def _schema_check(value, kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('OCEAN_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 64.0 an integer, but a consumer cannot count with it. Decimals do not mix with floats.
    strict = Draft202012Validator.TYPE_CHECKER.redefine_many(dict(
        integer=lambda checker, item: type(item) is int,
        number=lambda checker, item: isinstance(item, (int, float)) and not isinstance(item, bool)))
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('OCEAN_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
    if error is None:
        return
    while error.validator == 'anyOf':  # Only nullable fields use it, and the value is not null.
        error = next(item for item in error.context if item.schema_path[0] == 0)
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    message, expected = 'This value is not valid here.', {error.validator: error.validator_value}
    if error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = dict(required=[name for name in error.validator_value if name not in error.instance])
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', dict(properties=list(error.schema['properties']))
    elif error.validator == 'pattern':
        expected = None  # A long expression would not help.
    raise RigError('OCEAN_SCHEMA', message, stage=STAGE,
                   asset='/' + '/'.join(map(str, error.absolute_path)), expected=expected)


def _files(value):
    files = {}
    for where, item in file_references(value):
        try:
            portable_path(item['path'])
            portable_name(item['path'])  # Also refuses names that are not valid UTF-8.
        except ValueError:
            raise RigError('OCEAN_PATH', 'Use a relative path that is portable to every system.', stage=STAGE,
                           asset=where) from None
        first = files.setdefault(item['path'].casefold(), item)
        _check(first == item, 'PATH', 'Two records disagree about one file, or their paths differ only in case.', where)
    total = sum(item['bytes'] for item in files.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read a file, build a surface or move a body."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'OCEAN_KIND', 'Expected one of the two ocean record kinds.', stage=STAGE,
            expected=list(KINDS))
    _schema_check(value, kind)
    _SEMANTICS[kind](value)
    _files(value)
    return value
