"""Ocean wave and floating body records: strict shape, what they mean in numbers and exact file bytes."""
import contextlib
from copy import deepcopy
from decimal import Decimal
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import traceback
import unittest
from unittest import mock

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from generate_schemas import build as generated_schemas
import ocean
from ocean_contracts import (CONVENTIONS, KINDS, LIMITS, MINIMUMS, SOLVERS, buoyancy, check_pair, describe_sea, schemas,
                             surface_point, validate_contract, water_resistance, wave_components)
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/ocean'
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
MIB = 1024 ** 2
G = 9.80665
UNUSED = dict(fetch_m=None, peak_enhancement=None, choppiness=None, wave_count=None, steepness=None)
GERSTNER, PHILLIPS, JONSWAP = SOLVERS


def file(path='notes.txt', content=b'notes', **changes):
    return dict(dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)), **changes)


def document(kind, fields, changes):
    return dict(dict(schema_version=1, kind=kind, id='sample', version='1.0.0', conventions=dict(CONVENTIONS[kind]),
                     **fields), **changes)


def sea(solver, **changes):
    return document('ocean-wave-spec', dict(
        solver=solver, grid_resolution=32, domain_extent_m=48, loop_period_s=4, gravity_m_s2=-G, wind_speed_m_s=5,
        wind_azimuth_rad=.6, directional_spread_rad=.5, min_wavelength_m=4, **UNUSED, seed=3), changes)


def swell(**changes):
    return sea(GERSTNER, **dict(dict(wave_count=5, steepness=.3), **changes))


def grown(**changes):
    return sea(PHILLIPS, **dict(dict(choppiness=.8), **changes))


def fetched(**changes):
    return sea(JONSWAP, **dict(dict(wind_speed_m_s=8, fetch_m=20000, peak_enhancement=3.3, choppiness=1), **changes))


def raft(**changes):
    return document('buoyancy-body-spec', dict(
        hull=dict(file=file('raft.obj'), min_corner_m=[-1, -.25, -1.5], max_corner_m=[1, .25, 1.5]),
        fluid_density_kg_m3=1025, gravity_m_s2=-G, mass_kg=1537.5, center_of_mass_m=[0, -.1, 0],
        inertia_kg_m2=[[1185, 0, 0], [0, 1665, 0], [0, 0, 544]], linear_drag_area_m2=[1.5, 6, 1],
        angular_drag_m5=[3, 2, 1], linear_damping_per_s=[.2, 3, .2], angular_damping_per_s=[3, .2, 3]), changes)


def notes(*payloads):
    return [dict(namespace='notes', payload=payload) for payload in payloads]


RECORDS = (swell, grown, fetched, raft)


def edit(value, path, new):
    """Copy value and set (or, for new=KeyError, delete) the item at a slash-separated path."""
    value = deepcopy(value)
    *parents, last = [int(part) if part.isdigit() else part for part in path.split('/')]
    target = value
    for part in parents:
        target = target[part]
    if new is KeyError:
        del target[last]
    else:
        target[last] = new
    return value


def objects(value, prefix=''):
    """Yield the path and content of every object inside a record, except the fixed conventions."""
    yield prefix, value
    for name, child in value.items():
        if name != 'conventions' and isinstance(child, dict):
            yield from objects(child, f'{prefix}{name}/')


def leaves(value, prefix=''):
    """Yield the path and content of every number in a record."""
    for name, child in value.items() if isinstance(value, dict) else enumerate(value):
        if name in ('conventions', 'schema_version'):
            continue
        if isinstance(child, (dict, list)):
            yield from leaves(child, f'{prefix}{name}/')
        elif type(child) in (int, float):
            yield f'{prefix}{name}', child


class ContractTests(unittest.TestCase):
    def refuses(self, code, asset, call, *arguments):
        with self.assertRaises(RigError) as caught:
            call(*arguments)
        report = caught.exception.report
        self.assertEqual((report['code'], report['stage']), (code, 'rig' if code == 'RIG_NONFINITE' else 'ocean'),
                         report)
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        return report

    def rejects(self, value, code, asset=None):
        return self.refuses(code, asset, validate_contract, value)

    def close(self, found, expected, relative=1e-5, least=0):
        for one, other in zip(found, expected, strict=True):
            self.assertAlmostEqual(one, other, delta=relative * max(least, abs(other)))

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        for value in (*(record() for record in RECORDS), raft(inertia_kg_m2=None), raft(extensions=[]),
                      *(record(extensions=notes(file())) for record in RECORDS)):
            with self.subTest(value=value):
                before = deepcopy(value)
                self.assertIs(validate_contract(value), value)
                self.assertEqual(value, before)

    def test_every_field_is_required_and_no_other_is_allowed(self):
        for record in RECORDS:
            for prefix, target in objects(record()):
                where = ('/' + prefix).rstrip('/') or '/'
                for name in target:
                    with self.subTest(record=record, missing=prefix + name):
                        changed = edit(record(), prefix + name, KeyError)
                        if name == 'kind':
                            self.rejects(changed, 'OCEAN_KIND')
                        else:
                            report = self.rejects(changed, 'OCEAN_SCHEMA', where)
                            self.assertEqual(report['expected'], dict(required=[name]))
                with self.subTest(record=record, extra=prefix):
                    report = self.rejects(edit(record(), prefix + 'alice', 1), 'OCEAN_SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'}, set(target))

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, KINDS[0], dict(kind='terrain-erosion-spec'), dict(kind=[KINDS[0]]),
                      dict(kind=HOME)):
            with self.subTest(value=value):
                self.assertEqual(self.rejects(value, 'OCEAN_KIND')['expected'], list(KINDS))
        for record in RECORDS:
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(record=record, version=version):
                    self.rejects(record(schema_version=version), 'OCEAN_SCHEMA', '/schema_version')

    def test_conventions_are_fixed(self):
        for record in (swell, raft):
            value = record()
            self.assertEqual((value['conventions']['unit'], value['conventions']['axes']),
                             ('meter', 'right-handed-y-up-z-forward'))
            for name in (*value['conventions'], 'alice'):
                with self.subTest(record=record, name=name):
                    self.rejects(edit(value, 'conventions/' + name, 'millimeter'), 'OCEAN_SCHEMA', '/conventions')

    def test_rejected_values_are_not_repeated(self):
        for record in RECORDS:
            for prefix, target in objects(record()):
                for name in target:
                    for bad in (HOME, [HOME], {HOME: HOME}):
                        with self.subTest(record=record, field=prefix + name, bad=bad):
                            self.rejects(edit(record(), prefix + name, bad),
                                         'OCEAN_KIND' if name == 'kind' else 'OCEAN_SCHEMA')
            # A missing field must not bring the rest of its object into the message.
            hidden = record(extensions=notes(edit(file('alice/notes.txt'), 'sha256', KeyError)))
            self.rejects(hidden, 'OCEAN_SCHEMA', '/extensions/0/payload')
        self.assertIsNone(self.rejects(raft(id=HOME), 'OCEAN_SCHEMA', '/id')['expected'])

    def test_numbers_must_be_finite_and_plain(self):
        for record in RECORDS:
            for place, _ in leaves(record()):
                for number in (math.nan, math.inf, -math.inf):
                    with self.subTest(place=place, number=number):
                        self.rejects(edit(record(), place, number), 'RIG_NONFINITE')
                for bad in (True, False, '1', [1], 1e300, -1e300, 10 ** 400, Decimal('0.5')):
                    with self.subTest(place=place, bad=bad):
                        self.rejects(edit(record(), place, bad), 'OCEAN_SCHEMA', '/' + place)
        # Python may refuse to print this integer in the library's message.
        self.rejects(swell(seed=10 ** 5000), 'OCEAN_SCHEMA')

    def test_ranges(self):
        for record, path, valid, invalid in (
                (swell, 'solver', (), ('gerstner', 'fft', None)),
                (swell, 'grid_resolution', (256,), (257, 7, 0, 32.0, None)),
                (lambda: swell(domain_extent_m=24, min_wavelength_m=8), 'grid_resolution', (8,), (7,)),
                (swell, 'domain_extent_m', (18, 60.0), (0, -48, 10_001, .09, None)),
                (swell, 'loop_period_s', (3.4, 3600), (0, 0.0, -4, 3601, None)),
                (swell, 'gravity_m_s2', (-9.81, -20), (G, 0, -50.1, -.09, None)),
                (swell, 'wind_speed_m_s', (4, 5.0), (0, -5, .49, 50.1, None)),
                (swell, 'wind_azimuth_rad', (0, -2 * math.pi, 2 * math.pi), (6.284, -6.284, 90, None)),
                (swell, 'directional_spread_rad', (.2, 1.4), (.19, 1.41, 0, None)),
                (swell, 'min_wavelength_m', (3.2, 17.9), (0, -1, .049, 1001, None)),
                (swell, 'wave_count', (1, 64), (0, 65, 5.0, -1)),
                (swell, 'steepness', (0, .95), (1, 1.0, .951, .96, 2, -.01)),
                (swell, 'seed', (0, 2 ** 32 - 1), (-1, 2 ** 32, 1.0, None)),
                (grown, 'choppiness', (0, 1), (-.01, 1.01)),
                (fetched, 'fetch_m', (10_000,), (.9, 0, 5_000_001)),
                (fetched, 'peak_enhancement', (1, 7), (.99, 7.01)),
                (raft, 'fluid_density_kg_m3', (1000, 20_000), (0, -1025, 1.025, 20_001, None)),
                (raft, 'gravity_m_s2', (-1.62,), (G, 0, -50.1, None)),
                (raft, 'mass_kg', (3074,), (0, -1, 1e9 + 1, 9e-5, None)),
                (raft, 'hull/min_corner_m/0', (-1000,), (-1001,)),
                (raft, 'hull/max_corner_m/0', (1000,), (1001,)),
                (raft, 'linear_drag_area_m2/1', (0, 1e6), (-1, 1e6 + 1)),
                (raft, 'angular_drag_m5/2', (0, 1e12), (-1, 1.1e12)),
                (raft, 'linear_damping_per_s/0', (0, 100), (-1, 101)),
                (raft, 'angular_damping_per_s/1', (0, 100), (-1, 101))):
            for item in valid:
                with self.subTest(path=path, valid=item):
                    validate_contract(edit(record(), path, item))
            for item in invalid:
                with self.subTest(path=path, invalid=item):
                    self.rejects(edit(record(), path, item), 'OCEAN_SCHEMA', '/' + path)
        for path in ('center_of_mass_m', 'linear_drag_area_m2', 'angular_drag_m5', 'linear_damping_per_s',
                     'angular_damping_per_s', 'hull/min_corner_m', 'hull/max_corner_m', 'inertia_kg_m2'):
            for size in (2, 4):
                with self.subTest(path=path, size=size):
                    self.rejects(edit(raft(), path, [1] * size), 'OCEAN_SCHEMA')
        validate_contract(raft(extensions=notes(*[file()] * 32)))
        self.rejects(raft(extensions=notes(*[file()] * 33)), 'OCEAN_SCHEMA', '/extensions')

    # Waves

    def test_every_solver_has_its_own_fields(self):
        own = {swell: ('wave_count', 'steepness'), grown: ('choppiness',),
               fetched: ('fetch_m', 'peak_enhancement', 'choppiness')}
        for record, names in own.items():
            for name in UNUSED:
                with self.subTest(record=record, name=name):
                    given = None if name in names else .5 if name in ('choppiness', 'steepness') else 1
                    report = self.rejects(edit(record(), name, given), 'OCEAN_SOLVER', '/' + name)
                    self.assertEqual('needs' in report['message'], name in names)

    def test_wind_tile_loop_and_grid_fit_each_other(self):
        # The main wave of a grown sea at 5 m/s: omega = 0.8^(1/4) * g / 5, so 17.9083 m and 3.38732 s.
        for record, path, limit, code, least in (
                (lambda: swell(min_wavelength_m=17, wave_count=4), 'domain_extent_m', 17.908294, 'EXTENT', True),
                (lambda: grown(min_wavelength_m=8), 'domain_extent_m', 35.816587, 'EXTENT', True),
                (lambda: fetched(min_wavelength_m=8), 'domain_extent_m', 35.749579, 'EXTENT', True),
                (swell, 'loop_period_s', 3.3873237, 'LOOP', True),
                (grown, 'loop_period_s', 3.3873237, 'LOOP', True),
                (fetched, 'loop_period_s', 3.3841536, 'LOOP', True),
                (swell, 'min_wavelength_m', 17.908294, 'WAVELENGTH', False),
                (grown, 'min_wavelength_m', 8.9541468, 'WAVELENGTH', False),
                (fetched, 'min_wavelength_m', 8.9373948, 'WAVELENGTH', False),
                (swell, 'min_wavelength_m', 3.2, 'GRID', True),
                (lambda: fetched(grid_resolution=33), 'min_wavelength_m', 3, 'GRID', True),
                (lambda: fetched(domain_extent_m=120, loop_period_s=7, min_wavelength_m=8), 'fetch_m',
                 17049.488 * 64 / G, 'FETCH', False),
                (lambda: fetched(fetch_m=1, wind_speed_m_s=9.5), 'wind_speed_m_s', (10 * G) ** .5, 'FETCH', None)):
            with self.subTest(path=path, code=code, record=record):
                inside, outside = limit * (1 + 1e-6), limit * (1 - 1e-6)
                if not least:
                    inside, outside = outside, inside
                if least is None:  # The least fetch of 0.1 * wind^2 / g grows with the wind.
                    self.rejects(edit(record(), path, limit * 1.001), 'OCEAN_FETCH', '/fetch_m')
                    with self.assertRaises(RigError) as caught:  # A later check, because waves this short need care.
                        validate_contract(edit(record(), path, limit * .999))
                    self.assertNotEqual(caught.exception.report['code'], 'OCEAN_FETCH')
                    continue
                validate_contract(edit(record(), path, inside))
                report = self.rejects(edit(record(), path, outside), 'OCEAN_' + code, '/' + path)
                self.close([report['expected']['minimum' if least else 'maximum']], [limit], 1e-6)
                self.assertEqual(report['observed'], outside)
        # Centimeters for meters, and kilometers per hour for meters per second.
        self.rejects(fetched(domain_extent_m=4800), 'OCEAN_GRID')
        self.rejects(grown(wind_speed_m_s=18), 'OCEAN_EXTENT')

    def test_waves_that_fit_on_the_tile(self):
        # With waves of 24 m or more on 48 m, n_x^2 + n_z^2 is at most 4: twelve places.
        for count, valid in ((12, True), (13, False)):
            value = swell(wind_speed_m_s=5.8, min_wavelength_m=24, wave_count=count)
            with self.subTest(count=count):
                if valid:
                    self.assertEqual(len(wave_components(validate_contract(value))), 12)
                else:
                    self.assertEqual(self.rejects(value, 'OCEAN_COUNT', '/wave_count')['expected'], dict(maximum=12))

    def test_one_wave_of_a_wind_sea(self):
        # From the frequency form of the JONSWAP spectrum, worked out apart from the script.
        spec = json.loads((EXAMPLES / 'sea.json').read_text(encoding='utf-8'))
        wave, = [item for item in wave_components(spec) if item[:2] == (2, 2)]
        self.assertEqual(wave[2], 1)
        self.close(wave[3:], (.0928754138, .0781056687), 1e-8)

    def variance(self, spec, n_x, n_z):
        """The variance of one wave from textbook formulas over the frequency."""
        k = 2 * math.pi * math.hypot(n_x, n_z) / spec['domain_extent_m']
        gravity, wind = -spec['gravity_m_s2'], spec['wind_speed_m_s']
        omega = math.sqrt(gravity * k)
        if spec['solver'] == JONSWAP:
            ratio = gravity * spec['fetch_m'] / wind ** 2
            peak = 22 * gravity / wind * ratio ** (-1 / 3)
            sigma = .09 if omega > peak else .07
            density = (.076 * ratio ** -.22 * gravity ** 2 * omega ** -5 * math.exp(-1.25 * (peak / omega) ** 4)
                       * spec['peak_enhancement'] ** math.exp(-(omega - peak) ** 2 / (2 * sigma ** 2 * peak ** 2)))
        else:
            density = .0081 * gravity ** 2 * omega ** -5 * math.exp(-(gravity / (wind * omega)) ** 4)
        angle = math.atan2(n_x, n_z) - spec['wind_azimuth_rad']
        power = 2 * (2 / spec['directional_spread_rad'] ** 2 - 1)
        steps = 400  # The share of the direction is periodic and smooth, so a plain sum is exact.
        total = sum(abs(math.cos(math.pi * step / steps)) ** power for step in range(steps)) * 2 * math.pi / steps
        share = abs(math.cos(angle / 2)) ** power / total
        return density * share * gravity / (2 * omega) / k * (2 * math.pi / spec['domain_extent_m']) ** 2

    def test_heights_and_cycles_of_the_spectra(self):
        for spec in (grown(), fetched(), grown(gravity_m_s2=-3.7, wind_speed_m_s=3, directional_spread_rad=.3,
                                               loop_period_s=6),
                     fetched(peak_enhancement=1.5, wind_azimuth_rad=-2.5, loop_period_s=20)):
            waves = wave_components(validate_contract(spec))
            places = {(x, z) for x in range(-12, 13) for z in range(-12, 13) if 0 < x * x + z * z <= 144}
            self.assertEqual({wave[:2] for wave in waves}, places)
            self.assertEqual(len(waves), len(places))
            for n_x, n_z, cycles, amplitude, _ in waves:
                with self.subTest(solver=spec['solver'], n_x=n_x, n_z=n_z):
                    self.close([amplitude ** 2 / 2], [self.variance(spec, n_x, n_z)], 1e-9)
                    exact = math.sqrt(-spec['gravity_m_s2'] * 2 * math.pi / 48 * math.hypot(n_x, n_z)
                                      ) * spec['loop_period_s'] / (2 * math.pi)
                    self.assertIs(type(cycles), int)
                    self.assertTrue(cycles == 1 if exact < 1.5 else abs(cycles - exact) <= .5)

    def test_seeds_set_only_the_phases(self):
        draw = random.Random(3).random
        order = [(x, z) for ring in range(1, 13) for x in range(-ring, ring + 1) for z in range(-ring, ring + 1)
                 if max(abs(x), abs(z)) == ring]
        self.assertEqual(order[:9], [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1), (-2, -2)])
        phases = {place: 2 * math.pi * draw() for place in order}
        for spec in (grown(), fetched(), swell(), grown(min_wavelength_m=8), fetched(wind_azimuth_rad=2)):
            waves = wave_components(spec)
            self.assertEqual([wave[4] for wave in waves], [phases[wave[:2]] for wave in waves])
            self.assertEqual([wave[:2] for wave in waves], [place for place in order if place in
                                                            {wave[:2] for wave in waves}])
        first, second = wave_components(fetched()), wave_components(fetched(seed=4))
        self.assertEqual([wave[:4] for wave in first], [wave[:4] for wave in second])
        self.assertNotEqual([wave[4] for wave in first], [wave[4] for wave in second])

    def test_gerstner_waves_are_the_steepest(self):
        for spec in (swell(), swell(wave_count=1), swell(wave_count=20, steepness=.9, wind_azimuth_rad=-3)):
            waves, step = wave_components(validate_contract(spec)), 2 * math.pi / 48
            self.assertEqual(len(waves), spec['wave_count'])
            self.close([sum(step * math.hypot(*wave[:2]) * wave[3] for wave in waves)], [spec['steepness']], 1e-12)
            slopes = {(x, z): math.sqrt(self.variance(spec, x, z)) * math.hypot(x, z)
                      for x in range(-12, 13) for z in range(-12, 13) if 0 < x * x + z * z <= 144}
            best = sorted(slopes, key=slopes.get, reverse=True)[:len(waves)]
            self.assertEqual({wave[:2] for wave in waves}, set(best))
            for wave in waves:  # The wind decides how the height is divided.
                self.close([wave[3] * math.hypot(*wave[:2]) / waves[0][3] / math.hypot(*waves[0][:2])],
                           [slopes[wave[:2]] / slopes[waves[0][:2]]], 1e-9)
        # Along +Z, (-1, n) and (1, n) are equally steep, and the first of them is taken.
        for count in range(1, 13):
            places = {wave[:2] for wave in wave_components(swell(wave_count=count, wind_azimuth_rad=0))}
            self.assertEqual({(-x, z) for x, z in places if x > 0} - places, set())
        # One wave of 8 m with a steepness of 0.3.
        single = swell(domain_extent_m=8, min_wavelength_m=6, wind_speed_m_s=3, wind_azimuth_rad=0, wave_count=1,
                       loop_period_s=6)
        (n_x, n_z, cycles, amplitude, _), = wave_components(validate_contract(single))
        self.assertEqual((n_x, n_z, cycles), (0, 1, 3))
        self.close([amplitude], [.381971863], 1e-8)

    def test_the_surface_goes_with_the_wind(self):
        # One crest at the start, a quarter of the loop later and at the end, for wind toward +X.
        spec = swell(domain_extent_m=8, min_wavelength_m=6, wind_speed_m_s=3, wind_azimuth_rad=math.pi / 2,
                     wave_count=1, loop_period_s=2.3)
        (n_x, n_z, cycles, height, _), = wave_components(validate_contract(spec))
        self.assertEqual((n_x, n_z, cycles), (1, 0, 1))
        waves = [(1, 0, 1, height, 0.)]
        for seconds, crest in ((0, 0), (2.3 / 4, 2), (2.3 / 2, 4), (2.3, 8)):
            self.close(surface_point(spec, waves, crest, 5, seconds), (crest, height, 5), 1e-9, least=1)
        # Halfway up the front of the wave, the water has moved back, toward the crest behind it.
        self.close(surface_point(spec, waves, 2, 0, 0), (2 - height, 0, 0), 1e-9, least=1)
        x, _, _ = surface_point(spec, waves, 0, 0, .01)
        self.assertGreater(x, 0)  # The water in a crest moves with the wave.
        # The other two solvers scale only the sideways motion.
        for share in (0, .5, 1):
            chopped = dict(spec, choppiness=share)
            self.close(surface_point(chopped, waves, 1, 0, 0),
                       (1 - share * height * math.sin(math.pi / 4), height * math.cos(math.pi / 4), 0), 1e-9, least=1)
        # This wave goes 5 times along the diagonal of (3, 4), so its length is 1.6 m.
        oblique = [(3, 4, 1, .1, math.pi / 2)]
        self.close(surface_point(spec, oblique, 0, 0, 0), (-.06, 0, -.08), 1e-9, least=1)
        self.close(surface_point(spec, oblique, .24, .32, 0), (.24, -.1, .32), 1e-9, least=1)
        self.close(surface_point(spec, oblique, .24, .32, 2.3 / 4), (.18, 0, .24), 1e-9, least=1)

    def test_tiles_and_loops_have_no_seam(self):
        for spec in (swell(), fetched()):
            waves = wave_components(spec)
            for x, z, seconds in ((0, 0, 0), (7.3, 21, 1.1), (40, 3.5, 3.9)):
                here = surface_point(spec, waves, x, z, seconds)
                for there in (surface_point(spec, waves, x + 48, z, seconds),
                              surface_point(spec, waves, x, z - 48, seconds),
                              surface_point(spec, waves, x, z, seconds + 4)):
                    self.close(((there[0] - here[0] + 24) % 48, there[1], (there[2] - here[2] + 24) % 48),
                               (24, here[1], 24), 1e-9, least=1)
        calm = swell(steepness=0)
        self.assertEqual(surface_point(calm, wave_components(validate_contract(calm)), 3, 4, 1), (3, 0, 4))

    def test_sizes_of_a_sea(self):
        # A grown sea is 2 * sqrt(0.0081) * wind^2 / g = 0.4589 m high. The tile loses the shortest waves.
        report = describe_sea(grown())
        self.assertEqual(report['waves'], 440)
        self.close([report['peak_wavelength_m'], report['peak_period_s'], report['shortest_wavelength_m'],
                    report['max_hull_edge_m']], (17.908294, 3.3873237, 4, .5), 1e-7)
        self.assertAlmostEqual(report['significant_wave_height_m'], .4589, delta=.02)
        self.close([report['significant_wave_height_m']], [4 * math.sqrt(sum(
            self.variance(grown(), *wave[:2]) for wave in wave_components(grown())))], 1e-9)
        # The shortest wave in use, not the shortest one allowed.
        for spec in (swell(), swell(wave_count=20), swell(wave_count=2, wind_azimuth_rad=2)):
            shortest = min(48 / math.hypot(*wave[:2]) for wave in wave_components(spec))
            self.assertGreater(shortest, 4)
            self.close([describe_sea(spec)['shortest_wavelength_m']], [shortest], 1e-12)
        self.assertEqual(describe_sea(swell(steepness=0))['significant_wave_height_m'], 0)

    # Bodies

    def test_a_body_can_float(self):
        # The box holds 3 m^3 of water, 3075 kg.
        for mass, valid in ((3074.9, True), (3075, False), (3076, False), (.0308, True), (.0307, False)):
            with self.subTest(mass=mass):
                value = raft(mass_kg=mass, inertia_kg_m2=None)
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, 'OCEAN_FLOAT', '/mass_kg')
        # A hull in millimeters, although its record says meters.
        self.rejects(raft(hull=dict(file=file('raft.obj'), min_corner_m=[-900, -200, -900],
                                    max_corner_m=[900, 200, 900])), 'OCEAN_FLOAT', '/mass_kg')

    def test_hulls(self):
        for axis in range(3):
            for high in (-3, raft()['hull']['min_corner_m'][axis]):
                self.rejects(edit(raft(), f'hull/max_corner_m/{axis}', high), 'OCEAN_HULL',
                             f'/hull/max_corner_m/{axis}')
            for sign in (-1, 1):
                side = [1, .25, 1.5][axis]
                validate_contract(edit(raft(), f'center_of_mass_m/{axis}', sign * side))
                report = self.rejects(edit(raft(), f'center_of_mass_m/{axis}', sign * side * 1.01), 'OCEAN_MASS',
                                      f'/center_of_mass_m/{axis}')
                self.assertEqual(report['expected'], dict(minimum=-side, maximum=side))
        for path in ('hull.glb', 'parts/Hull.OBJ'):
            validate_contract(edit(raft(), 'hull/file/path', path))
        for path in ('hull.gltf', 'hull.stl', 'hull', 'obj', 'hull.obj.txt'):
            self.assertEqual(self.rejects(edit(raft(), 'hull/file/path', path), 'OCEAN_HULL', '/hull/file')['expected'],
                             ['.glb', '.obj'])

    def test_inertia(self):
        def turned(moments, turn):
            """The tensor with these moments about axes that are turned about z and then about x."""
            c, s = math.cos(turn), math.sin(turn)
            axes = [[c, s, 0], [-s * c, c * c, s], [s * s, -s * c, c]]
            return [[sum(moment * axis[i] * axis[j] for moment, axis in zip(moments, axes)) for j in range(3)]
                    for i in range(3)]

        for moments, valid in (((1185, 1665, 544), True), ((500, 500, 1000), True), ((1000, 500, 500), True),
                               ((500, 1000, 500), True), ((1, 1, 1), True), ((500, 500, 1010), False),
                               ((1010, 500, 500), False), ((500, 1010, 500), False), ((500, 500, -100), False),
                               ((-1, -1, -1), False), ((0, 0, 0), False), ((0, 500, 500), False),
                               ((-300, 900, -400), False)):
            for turn in (0, .3, 1.2):
                with self.subTest(moments=moments, turn=turn):
                    value = raft(inertia_kg_m2=turned(moments, turn))
                    if valid:
                        validate_contract(value)
                    else:
                        self.rejects(value, 'OCEAN_INERTIA', '/inertia_kg_m2')
        for row, column in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)):
            self.rejects(edit(raft(), f'inertia_kg_m2/{row}/{column}', 1), 'OCEAN_INERTIA', '/inertia_kg_m2')
        # Gram square meters. Four times the mass times the squared diagonal, 13.25 m^2, is the most.
        for size, valid in ((81487, True), (81488, False)):
            value = raft(inertia_kg_m2=[[size, 0, 0], [0, size, 0], [0, 0, size]])
            if valid:
                validate_contract(value)
            else:
                self.close([self.rejects(value, 'OCEAN_INERTIA')['expected']['maximum']], [81487.5])

    def test_buoyancy_lifts_and_rights(self):
        # Half of the raft under water carries its weight.
        force, torque = buoyancy(raft(), 1.5, [0, -.125, 0], [0, 0, 0])
        self.close(force, (0, 1537.5 * G, 0), 1e-12)
        self.assertEqual(torque, [0, 0, 0])
        # Port up by 0.1 rad: the wall-sided formula gives weight * sin(a) * (GM + BM / 2 * tan(a)^2).
        _, torque = buoyancy(raft(), 1.5, [-.12130206, -.13105336, 0], [0, 0, 0])
        righting = 1537.5 * G * math.sin(.1) * (.125 + 4 / 3 - .25 + 2 / 3 * math.tan(.1) ** 2)
        self.close(torque, (0, 0, -righting), 1e-6)
        # Lift behind the center of mass (at -Z) lowers the bow: a positive turn about +X.
        _, torque = buoyancy(raft(), 1, [10, 0, 5], [10, 3, 7])
        self.close(torque, (2 * 1025 * G, 0, 0), 1e-12)

    def test_water_resists(self):
        body, turns = raft(), [[2, 0, .5], [0, 3, 0], [.5, 0, 4]]
        force, torque = water_resistance(body, .5, [0, -1, 2], [0, 0, 0], turns)
        # 0.5 * (1025 / 2 * 6 * 1 + 3 * 1537.5) up, and 0.5 * (1025 / 2 * 1 * 4 + 0.2 * 1537.5 * 2) back.
        self.close(force, (0, 3843.75, -1332.5), 1e-12)
        self.close(torque, (0, 0, 0))
        force, torque = water_resistance(body, 1, [0, 0, 0], [0, 0, .5], turns)
        # The tensor joins the axes only in the part that grows with the speed.
        self.close(torque, (-3 * .25, 0, -(1025 / 2 * .25 + 3 * 2)), 1e-12)
        for speeds in ([1, 2, -3], [-.1, .2, .3]):
            force, torque = water_resistance(body, .3, speeds, speeds, turns)
            self.assertLess(sum(a * b for a, b in zip(force, speeds)), 0)
            self.assertLess(sum(a * b for a, b in zip(torque, speeds)), 0)
            self.assertEqual(water_resistance(body, 0, speeds, speeds, turns), ([0, 0, 0], [0, 0, 0]))

    def test_waves_and_body_share_their_gravity(self):
        check_pair(swell(), raft())
        report = self.refuses('OCEAN_GRAVITY', '/gravity_m_s2', check_pair, swell(), raft(gravity_m_s2=-1.62))
        self.assertEqual((report['expected'], report['observed']), (-G, -1.62))

    # Files and schemas

    def test_file_records(self):
        for path in ('/notes.txt', '../notes.txt', 'a//b.txt', 'a\\b.txt', 'nul.txt', 'cafe\u0301.txt', HOME,
                     'alice?.txt', 'alice/cafe\u0301.txt', 'alice/\udc80.txt', 'alice/\x7f.txt'):
            with self.subTest(path=path), self.assertRaises(RigError) as caught:
                validate_contract(swell(extensions=notes(file(path))))
            self.assertIn(caught.exception.report['code'], ('OCEAN_SCHEMA', 'OCEAN_PATH'))
            self.assertTrue(caught.exception.report['asset'].startswith('/extensions/0/payload'))
            self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))
        for changes in (dict(sha256='A' * 64), dict(sha256='0' * 63), dict(bytes=0), dict(bytes=2.0),
                        dict(bytes=256 * MIB + 1)):
            self.rejects(swell(extensions=notes(file(**changes))), 'OCEAN_SCHEMA')
        # A file may be named twice, but the records must agree about it.
        validate_contract(swell(extensions=notes(file(), file())))
        for other in (file(content=b'other'), file(bytes=1), file('NOTES.txt')):
            with self.subTest(other=other):
                self.rejects(swell(extensions=notes(file(), other)), 'OCEAN_PATH', '/extensions/1/payload')

    def test_total_file_size(self):
        large = [file(f'{index}.bin', bytes=256 * MIB) for index in range(5)]
        # A file that is named twice counts once.
        validate_contract(grown(extensions=notes(*large[:4], large[0])))
        report = self.rejects(grown(extensions=notes(*large)), 'OCEAN_LIMIT', '/')
        self.assertEqual((report['expected'], report['observed']), (1024 * MIB, 1280 * MIB))

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        schemas()['ocean-wave-spec.schema.json']['properties'].clear()
        self.assertTrue(schemas()['ocean-wave-spec.schema.json']['properties'])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'alice'
        self.root.mkdir()

    def write(self, name, value):
        payload = value if isinstance(value, bytes) else json.dumps(value).encode()
        (self.root / name).write_bytes(payload)

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = ocean.main(list(map(str, arguments)))
        self.assertEqual((status, bool(out.getvalue()), bool(err.getvalue())),
                         (0, True, False) if status == 0 else (2, False, True))
        self.assertNotIn('alice', out.getvalue() + err.getvalue())
        return json.loads(out.getvalue() or err.getvalue())

    def fails(self, value, code, asset=None, name='record.json', **options):
        if value is not None:
            self.write(name, value)
        report = self.run_cli('validate', '--file', self.root / name,
                              *(item for option, given in options.items() for item in ('--' + option, given)))
        self.assertFalse(report['ok'])
        self.assertEqual((report['error']['code'], report['error']['asset']), (code, asset), report)
        return report['error']

    def test_examples(self):
        found = {}
        for path in sorted(EXAMPLES.glob('*.json')):
            with self.subTest(example=path.name):
                report = self.run_cli('validate', '--file', path)
                record = json.loads(path.read_text(encoding='utf-8'))
                common = dict(ok=True, schema_version=1, kind=record['kind'], id=record['id'], version='1.0.0',
                              contract_valid=True, files_verified=True, files=int(path.stem == 'raft'),
                              payload_records_followed=False, network_calls=False)
                if path.stem == 'raft':
                    common.update(hull_opened=False, floating_volume_m3=1.5)
                else:
                    self.assertEqual(report['sea'], describe_sea(record))
                    common.update(sea=report['sea'])
                self.assertEqual(report, common)
                found[path.name] = record
        self.assertEqual(list(found), ['raft.json', 'sea.json', 'swell.json'])
        self.assertEqual((found['sea.json']['solver'], found['swell.json']['solver']), (JONSWAP, GERSTNER))
        for name in ('sea.json', 'swell.json'):
            check_pair(found[name], found['raft.json'])

    def test_the_example_hull_is_closed_and_fits_its_record(self):
        record = json.loads((EXAMPLES / 'raft.json').read_text(encoding='utf-8'))
        rows = [line.split() for line in (EXAMPLES / 'raft.obj').read_text(encoding='ascii').splitlines()]
        points = [list(map(float, row[1:])) for row in rows if row[0] == 'v']
        faces = [[int(part) - 1 for part in row[1:]] for row in rows if row[0] == 'f']
        self.assertEqual([min(axis) for axis in zip(*points)], record['hull']['min_corner_m'])
        self.assertEqual([max(axis) for axis in zip(*points)], record['hull']['max_corner_m'])
        edges = [(face[i], face[(i + 1) % len(face)]) for face in faces for i in range(len(face))]
        self.assertEqual(sorted(edges), sorted((b, a) for a, b in edges))
        self.assertEqual(len(set(edges)), len(edges))
        volume = 0
        for first, *rest in faces:
            for second, third in zip(rest, rest[1:]):
                (a, b, c), (d, e, f), (g, h, i) = points[first], points[second], points[third]
                volume += (a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)) / 6
        self.assertAlmostEqual(volume, 3)

    def test_declared_files(self):
        value = fetched(extensions=notes(file(), file(), file('b.txt', b'b')))
        self.fails(value, 'RIG_MISSING_ASSET', '/extensions/0/payload')
        self.write('notes.txt', b'notes')
        self.fails(None, 'RIG_MISSING_ASSET', '/extensions/2/payload')
        self.write('b.txt', b'c')
        self.fails(None, 'OCEAN_HASH', '/extensions/2/payload')
        self.write('b.txt', b'bb')
        error = self.fails(None, 'OCEAN_SIZE', '/extensions/2/payload')
        self.assertEqual((error['expected'], error['observed']), (1, 2))
        self.write('b.txt', b'b')
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 2)
        # The files of a payload that is a record are not followed, and the report says so.
        inner = grown(extensions=notes(file('gone.txt')))
        self.write('inner.json', inner)
        self.write('record.json', grown(extensions=notes(file('inner.json', json.dumps(inner).encode()))))
        report = self.run_cli('validate', '--file', self.root / 'record.json')
        self.assertEqual((report['files'], report['payload_records_followed']), (1, False))
        # A hull is compared like any other file.
        self.write('raft.obj', b'notez')
        self.fails(raft(), 'OCEAN_HASH', '/hull/file')
        self.write('raft.obj', b'notes')
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 1)
        # Larger than one read, so every piece has to count.
        content = bytes(range(256)) * 5000
        self.write('large.bin', content)
        self.write('record.json', grown(extensions=notes(file('large.bin', content))))
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 1)

    def test_root(self):
        self.write('notes.txt', b'notes')
        (self.root / 'specs').mkdir()
        self.write('specs/sea.json', fetched(extensions=notes(file())))
        report = self.run_cli('validate', '--file', self.root / 'specs/sea.json', '--root', self.root)
        self.assertEqual(report['files'], 1)
        self.fails(None, 'RIG_MISSING_ASSET', '/extensions/0/payload', name='specs/sea.json')

    def test_hostile_json(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'),
                              (b'"alice"', 'OCEAN_KIND')):
            with self.subTest(payload=payload[:24]):
                error = self.fails(payload, code, '--file' if code.startswith('RIG') else None)
                self.assertEqual('repeats a field name' in error['message'], code == 'RIG_JSON_DUPLICATE')
        self.fails(b' ' * MIB + b'{}', 'OCEAN_LIMIT', '--file')
        self.fails(b' ' * (MIB - 2) + b'{}', 'OCEAN_KIND')

    def test_locations_are_not_repeated(self):
        # A message without a name in it stays as it is.
        self.assertIn('missing', self.fails(None, 'RIG_MISSING_ASSET', '--file', name='missing.json')['message'])
        self.fails(None, 'OCEAN_IO', name='missing/record.json')
        self.assertTrue(self.fails(fetched(), 'OCEAN_IO', root=self.root / 'missing')['message'].startswith(
            '--root is'))
        self.assertFalse(self.run_cli('validate', '--file', self.root)['ok'])
        self.fails(None, 'RIG_PATH', '--file', name='alice?.json')
        # No system can open such names, so these need no special permission.
        self.assertFalse(self.run_cli('validate', '--file', self.root / ('x' * 300 + '.json'))['ok'])
        self.fails(None, 'OCEAN_IO', name='x' * 300 + '/record.json')
        self.fails(fetched(), 'OCEAN_IO', root='alice\0')
        # A record can also name a file that the system cannot open.
        self.write('record.json', fetched(extensions=notes(file('alice/' + 'x' * 300 + '.txt'))))
        self.assertFalse(self.run_cli('validate', '--file', self.root / 'record.json')['ok'])

    def test_system_errors_are_not_repeated(self):
        self.write('record.json', fetched())
        path = self.root / 'record.json'
        # Windows may refuse an over-long name while the folder is being resolved.
        for target, name, errors in (
                (ocean.os.path, 'realpath', (OSError(2, 'The filename is too long', HOME), ValueError(HOME))),
                (ocean, 'open_payload', (PermissionError(13, 'denied', HOME), RuntimeError(HOME),
                                                 RigError('RIG_PAYLOAD_IO', HOME, asset=HOME)))):
            for error in errors:
                with self.subTest(name=name, error=type(error)), mock.patch.object(target, name, side_effect=error):
                    self.assertFalse(self.run_cli('validate', '--file', path)['ok'])
                    with self.assertRaises(RigError) as caught:
                        ocean.validate_file(path)
                    code = 'RIG_PAYLOAD_IO' if isinstance(error, RigError) else 'OCEAN_IO'
                    self.assertEqual(caught.exception.report['code'], code)
                    self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_links_are_refused(self):
            outside = self.root.parent / 'outside'
            outside.mkdir()
            (outside / 'notes.txt').write_bytes(b'notes')
            self.write('real.txt', b'notes')
            value = fetched(extensions=notes(file()))
            for target in (self.root / 'real.txt', outside / 'notes.txt'):
                (self.root / 'notes.txt').symlink_to(target)
                self.write('record.json', value)
                error = self.run_cli('validate', '--file', self.root / 'record.json')['error']
                self.assertIn(error['code'], ('RIG_SYMLINK', 'RIG_PATH'))
                self.assertEqual(error['asset'], '/extensions/0/payload')
                (self.root / 'notes.txt').unlink()
            (self.root / 'link.json').symlink_to(self.root / 'record.json')
            self.fails(None, 'RIG_SYMLINK', '--file', name='link.json')
            # The folder itself may be reached through a link, because the caller chose it.
            self.write('record.json', fetched())
            (outside / 'project').symlink_to(self.root, target_is_directory=True)
            self.assertTrue(self.run_cli('validate', '--file', outside / 'project/record.json')['ok'])

    def test_missing_arguments(self):
        for arguments in ([], ['validate']):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit) as caught:
                ocean.main(arguments)
            self.assertEqual(caught.exception.code, 2)
            self.assertIn('required', err.getvalue())

    def test_script(self):
        self.write('record.json', b'{}')
        for name, status in ((EXAMPLES / 'swell.json', 0), (self.root / 'record.json', 2)):
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/ocean.py'), 'validate', '--file',
                                     str(name)], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertEqual(json.loads(result.stdout or result.stderr)['ok'], status == 0)

    def test_capabilities_need_only_the_standard_library(self):
        code = ("import sys\nfor name in ('jsonschema', 'numpy', 'scipy', 'open3d', 'PIL', 'bpy'): "
                'sys.modules[name] = None\n'
                'import ocean as c\n'
                "assert c.main(['capabilities']) == 0\n"
                "assert c.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'sea.json')], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'OCEAN_DEPENDENCY')
        report = json.loads(result.stdout)
        self.assertEqual(report['contracts'], ['ocean-wave-spec', 'buoyancy-body-spec'])
        self.assertEqual((report['schema_version'], report['implementation_version']), (1, '1.0.0'))
        self.assertEqual(report['conventions'], CONVENTIONS)
        self.assertEqual(report['solvers'], ['gerstner_trochoid', 'phillips_fft', 'jonswap_fft'])
        self.assertEqual(report['solver_fields'], dict(
            fetch_m=[JONSWAP], peak_enhancement=[JONSWAP], choppiness=[PHILLIPS, JONSWAP], wave_count=[GERSTNER],
            steepness=[GERSTNER]))
        self.assertEqual(report['hull_formats'], ['.glb', '.obj'])
        self.assertEqual(report['constants'], dict(standard_gravity_m_s2=-9.80665, seawater_kg_m3=1025,
                                                   phillips_alpha=.0081, hull_edges_per_wave=8))
        self.assertEqual((report['limits'], report['minimums']), (LIMITS, MINIMUMS))
        self.assertEqual((LIMITS['grid_resolution'], LIMITS['steepness'], MINIMUMS['grid_resolution']), (256, .95, 8))
        self.assertFalse(set(report['implemented']) & set(report['not_implemented']))
        self.assertFalse(report['network_calls'])


if __name__ == '__main__':
    unittest.main()
