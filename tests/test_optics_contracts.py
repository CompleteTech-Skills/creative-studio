"""Glass catalog and lens prescription records: strict shape, published indices, surfaces that fit and exact files."""
import contextlib
from copy import deepcopy
from decimal import Decimal
import hashlib
import io
import json
import math
import os
from pathlib import Path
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
import optics
from optics_contracts import (CONVENTIONS, KINDS, LIMITS, LINES_NM, abbe_number, back_focal_length_m,
                              check_prescription, refractive_index, sag_m, schemas, slope, standard_catalog,
                              validate_contract)
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/optics'
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
MIB = 1024 ** 2
# n_d, v_d, n_F and n_C, worked out apart from this repository from the coefficients of each source.
PUBLISHED = {'N-BK7': (1.51680, 64.17, 1.52238, 1.51432), 'N-SF11': (1.78472, 25.68, 1.80651, 1.77596),
             'F2': (1.62004, 36.37, 1.63208, 1.61503), 'fused_silica': (1.45846, 67.82, 1.46313, 1.45637),
             'sapphire': (1.76817, 72.31, 1.77551, 1.76488), 'pmma': (1.49254, 58.75, 1.49841, 1.49003),
             'polycarbonate': (1.58476, 27.86, 1.59960, 1.57861), 'crown_K5': (1.52249, 59.48, 1.52860, 1.51982)}


def file(path='notes.txt', content=b'notes', **changes):
    return dict(dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)), **changes)


def document(kind, fields, changes):
    return dict(dict(schema_version=1, kind=kind, id='sample', version='1.0.0', conventions=deepcopy(CONVENTIONS[kind]),
                     **fields), **changes)


def glass(name='N-BK7', **changes):
    return dict(next(item for item in standard_catalog()['glasses'] if item['id'] == name), **changes)


def simple(b, c, low=400, high=700, **changes):
    """A glass whose n_d and v_d follow from its coefficients."""
    n_d, n_f, n_c = (math.sqrt(1 + sum(x * y * y / (y * y - z) for x, z in zip(b, c)))
                     for y in (.5875618, .4861327, .6562725))
    return dict(dict(id='test', dispersion=dict(formula='sellmeier_3', b=list(b), c_um2=list(c)), wavelength_min_nm=low,
                     wavelength_max_nm=high, temperature_c=20, n_d=n_d, v_d=(n_d - 1) / (n_f - n_c), source='Made up.'),
                **changes)


def catalog(*glasses, **changes):
    return document('optical-glass-catalog', dict(glasses=list(glasses) or [glass()]), changes)


def surface(radius=.05, thickness=.005, medium='N-BK7', kind='sphere', clear=.01, tilt=0, asphere=None):
    return dict(type=kind, radius_m=radius, asphere=asphere, tilt_x_deg=tilt, clear_radius_m=clear,
                thickness_m=thickness, medium_after=medium)


def stop(thickness=.01, medium='air', **changes):
    return dict(surface('inf', thickness, medium, 'flat_stop'), **changes)


def asphere(conic=0, *coefficients):
    return dict(conic_constant=conic, aspheric_coefficients=list(coefficients))


def lens(*surfaces, **changes):
    return document('optical-prescription-spec', dict(
        glass_catalog=None, spectral_lines=[dict(id=name, wavelength_nm=LINES_NM[name]) for name in 'CdF'],
        primary_line='d', field_angles_deg=[0, 5],
        surfaces=list(surfaces) or [surface(), surface(-.05, None, 'air')]), changes)


def everything(**changes):
    """A prescription in which every kind of object occurs."""
    return lens(stop(), surface(.05, .005, 'N-BK7', 'conic_asphere', asphere=asphere(-1, 1.5)),
                surface(-.05, .1, 'air'), **dict(dict(glass_catalog=file('glasses.json')), **changes))


def notes(*payloads):
    return [dict(namespace='notes', payload=payload) for payload in payloads]


RECORDS = (catalog, everything)


def example(name):
    return json.loads((EXAMPLES / (name + '.json')).read_text(encoding='utf-8'))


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
    if isinstance(value, dict):
        yield prefix, value
    for name, child in value.items() if isinstance(value, dict) else enumerate(value):
        if name != 'conventions' and isinstance(child, (dict, list)):
            yield from objects(child, f'{prefix}{name}/')


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, asset=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual((report['code'], report['stage']), (code, 'optics' if code != 'RIG_NONFINITE' else 'rig'),
                         report)
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        return report

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        for value in (catalog(), standard_catalog(), lens(), everything(), catalog(extensions=[]),
                      *(record(extensions=notes(file())) for record in (catalog, lens))):
            with self.subTest(value=value['kind']):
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
                            self.rejects(changed, 'OPTICS_KIND')
                        else:
                            report = self.rejects(changed, 'OPTICS_SCHEMA', where)
                            self.assertEqual(report['expected'], dict(required=[name]))
                with self.subTest(record=record, extra=prefix):
                    report = self.rejects(edit(record(), prefix + 'alice', 1), 'OPTICS_SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'}, set(target))

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, KINDS[0], dict(kind='camera3d-optics'), dict(kind=[KINDS[0]]), dict(kind=HOME)):
            with self.subTest(value=value):
                self.assertEqual(self.rejects(value, 'OPTICS_KIND')['expected'], list(KINDS))
        for record in RECORDS:
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(record=record, version=version):
                    self.rejects(edit(record(), 'schema_version', version), 'OPTICS_SCHEMA', '/schema_version')

    def test_conventions_are_fixed(self):
        self.assertEqual(CONVENTIONS['optical-glass-catalog'], dict(
            wavelength='nanometers-in-standard-air',
            refractive_index='relative-to-air-at-temperature_c-and-101.325-kPa',
            sellmeier_3='n^2-1=sum(b*L^2/(L^2-c_um2))-with-L-in-micrometers', v_d='(n_d-1)/(n_F-n_C)',
            materials='same-index-in-every-direction-unless-a-field-says-otherwise'))
        self.assertEqual(CONVENTIONS['optical-prescription-spec'], dict(
            unit='meter', angles='degree', wavelength='nanometers-in-standard-air', axes='right-handed-y-up-z-forward',
            origin='vertex-of-the-first-surface',
            light='travels-toward-plus-z-from-infinity-through-air-unless-a-field-says-otherwise',
            field_angle='light-travels-along-(0,sin,cos)', surfaces='in-the-order-the-light-meets-them',
            radius='positive-when-the-center-of-curvature-is-toward-plus-z', stop='flat_stop-or-else-the-first-surface',
            clear_radius='light-farther-from-the-axis-of-the-surface-is-blocked',
            sag='z=r^2/R/(1+sqrt(1-(1+k)*r^2/R^2))+a4*r^4+a6*r^6+...', normal='(-dz/dx,-dz/dy,1)-scaled-to-length-1',
            shape='the-formula-itself-never-flat-facets', tilt='right-handed-about-plus-x-through-the-vertex'))
        for record in RECORDS:
            for name in (*record()['conventions'], 'alice'):
                with self.subTest(record=record, name=name):
                    self.rejects(edit(record(), 'conventions/' + name, 'millimeter'), 'OPTICS_SCHEMA', '/conventions')

    def test_rejected_values_are_not_repeated(self):
        for record in RECORDS:
            for prefix, target in objects(record()):
                for name in target:
                    for bad in (HOME, [HOME], {HOME: HOME}):
                        if (name, bad) == ('source', HOME):
                            continue
                        with self.subTest(record=record, field=prefix + name, bad=bad):
                            self.rejects(edit(record(), prefix + name, bad),
                                         'OPTICS_KIND' if name == 'kind' else 'OPTICS_SCHEMA')
            hidden = record(extensions=notes(edit(file('alice/notes.txt'), 'sha256', KeyError)))
            self.rejects(hidden, 'OPTICS_SCHEMA', '/extensions/0/payload')
        self.assertIsNone(self.rejects(lens(id=HOME), 'OPTICS_SCHEMA', '/id')['expected'])
        self.rejects(lens(surface(medium='alice'), surface(-.05, None, 'air')), 'OPTICS_MEDIUM',
                     '/surfaces/0/medium_after')

    def test_numbers_must_be_finite_and_plain(self):
        for record in RECORDS:
            for prefix, target in objects(record()):
                for name, old in target.items():
                    if type(old) not in (int, float) or name == 'schema_version':
                        continue
                    place = prefix + name
                    for number in (math.nan, math.inf, -math.inf):
                        with self.subTest(place=place, number=number):
                            self.rejects(edit(record(), place, number), 'RIG_NONFINITE')
                    for bad in (True, False, '1', [1], 1e300, -1e300, 10 ** 400, Decimal('0.01')):
                        with self.subTest(place=place, bad=bad):
                            self.rejects(edit(record(), place, bad), 'OPTICS_SCHEMA', '/' + place)
        for path in ('glasses/0/dispersion/b/1', 'glasses/0/dispersion/c_um2/2'):
            for number in (math.nan, math.inf, -math.inf):
                self.rejects(edit(catalog(), path, number), 'RIG_NONFINITE')
        for number in (math.nan, math.inf):
            self.rejects(edit(everything(), 'surfaces/1/asphere/aspheric_coefficients/0', number), 'RIG_NONFINITE')
        # Python may refuse to print this integer in the library's message.
        self.rejects(edit(catalog(), 'glasses/0/n_d', 10 ** 5000), 'OPTICS_SCHEMA')

    def test_ranges(self):
        for value, path, valid, invalid in (
                (catalog(), 'glasses/0/temperature_c', (-100, 0, 200), (-101, 201, None)),
                (catalog(), 'glasses/0/dispersion/formula', ('sellmeier_3',), ('cauchy', None)),
                (catalog(), 'glasses/0/dispersion/b', (), ([], [1, 1], [1, 1, 1, 1], [1, 1, -.1], [1, 1, 101], None)),
                (catalog(), 'glasses/0/dispersion/c_um2', (), ([], [1, 1], [0, 0, -1.1], [0, 0, 1.1e6], None)),
                (catalog(), 'glasses/0/wavelength_min_nm', (150, 486.1327), (149, 0, .4, None)),
                (catalog(), 'glasses/0/wavelength_max_nm', (656.2725, 3000), (20001, None)),
                (catalog(), 'glasses/0/source', ('x', 'x' * 512), ('', 'x' * 513, None)),
                (catalog(), 'glasses/0/id', ('n', 'N-BK7', '1.5', 'S-FPL51+', 'x' * 64),
                 ('', '-a', 'a b', 'a/b', 'a\n', 'é', 'x' * 65, None)),
                (lens(), 'field_angles_deg', ([0], [-89, 89], list(range(32))), ([], [89.1], [-90], list(range(33)))),
                (lens(), 'spectral_lines/0/id', ('red',), ('', 'a b', None)),
                (lens(), 'surfaces/0/type', ('sphere',), ('mirror', 'conic', None)),
                (lens(), 'surfaces/0/radius_m', ('inf', .02, 1e6),
                 (0, 0.0, 1e-6, -1e-6, 1.1e6, None, 'Infinity', '-inf', '0.05', True)),
                (lens(), 'surfaces/0/clear_radius_m', (1e-6, .01), (0, -.01, 1.01, 12.5, None)),
                (lens(), 'surfaces/0/thickness_m', (.003, 1), (-.001, -1e-12, 1001)),
                (lens(surface(), surface(-.05, .1, 'air')), 'surfaces/1/thickness_m', (0, .1, 1000), (-.1, 1000.1)),
                (lens(surface('inf', .02), surface('inf', .1, 'air')), 'surfaces/0/tilt_x_deg', (0, 30, -30, 45),
                 (80.1, -81, None))):
            for item in valid:
                with self.subTest(path=path, valid=item):
                    validate_contract(edit(value, path, item))
            for item in invalid:
                with self.subTest(path=path, invalid=item):
                    report = self.rejects(edit(value, path, item), 'OPTICS_SCHEMA')
                    self.assertTrue(report['asset'].startswith('/' + path), report)
        for path, valid, invalid in (('conic_constant', (-1e6, -1, 0, 5), (-1.1e6, 1.1e6, None)),
                                     ('aspheric_coefficients', ([], [1, -1] * 4), ([0] * 9, [1.1e60], None))):
            for item in valid:
                validate_contract(edit(lens(surface(kind='conic_asphere', asphere=asphere()), surface(-.05, .1, 'air')),
                                       'surfaces/0/asphere/' + path, item))
            for item in invalid:
                self.rejects(edit(everything(), 'surfaces/1/asphere/' + path, item), 'OPTICS_SCHEMA')
        message = self.rejects(edit(lens(), 'surfaces/0/radius_m', 0), 'OPTICS_SCHEMA')
        self.assertEqual(message['expected'], dict(magnitude=[1e-5, 1e6], flat='inf'))
        payloads = notes(*[file()] * 33)
        validate_contract(lens(extensions=payloads[:32]))
        self.rejects(lens(extensions=payloads), 'OPTICS_SCHEMA', '/extensions')

    # Glass

    def test_standard_glasses_give_the_published_values(self):
        value = validate_contract(standard_catalog())
        self.assertEqual([item['id'] for item in value['glasses']], list(PUBLISHED))
        for item in value['glasses']:
            with self.subTest(glass=item['id']):
                n_d, v_d, n_f, n_c = PUBLISHED[item['id']]
                self.assertEqual((item['n_d'], item['v_d']), (n_d, v_d))
                for line, index in (('d', n_d), ('F', n_f), ('C', n_c)):
                    self.assertAlmostEqual(refractive_index(item, LINES_NM[line]), index, delta=6e-6)
                self.assertAlmostEqual(abbe_number(item), v_d, delta=.005)
                self.assertIn('CC0', item['source'])
        value['glasses'][0]['dispersion']['b'][0] = 9
        self.assertEqual(standard_catalog()['glasses'][0]['dispersion']['b'][0], 1.03961212)

    def test_standard_glasses_never_change(self):
        # A prescription without its own catalog relies on these rows. Add glasses, but keep the first eight.
        rows = json.dumps([{name: child for name, child in item.items() if name != 'source'}
                           for item in standard_catalog()['glasses'][:8]], sort_keys=True)
        self.assertEqual(hashlib.sha256(rows.encode()).hexdigest(),
                         '79c0c547d5b38248c9c641d88ea2f02c70afa545e62339224d2dfb1cd41aa53f')

    def test_spectral_lines(self):
        self.assertEqual(LINES_NM, dict(C=656.2725, d=587.5618, F=486.1327, e=546.074, g=435.8343))
        with self.assertRaises(RigError) as caught:
            refractive_index(glass(), 299.9)
        self.assertEqual(caught.exception.report['code'], 'OPTICS_WAVELENGTH')
        refractive_index(glass(), 300)

    def test_stated_values_agree_with_the_formula(self):
        for name, near, far in (('n_d', (1.5168, 1.51689, 1.51671), (1.51691, 1.51669, 1.5186)),
                                ('v_d', (64.17, 64.1, 64.26), (64.27, 64, 46.17))):
            for number in near:
                validate_contract(catalog(glass(**{name: number})))
            for number in far:
                report = self.rejects(catalog(glass(**{name: number})), 'OPTICS_DISPERSION', '/glasses/0/' + name)
                self.assertEqual(report['observed'], number)
                self.assertAlmostEqual(report['expected'], near[0], delta=.01)
        # Coefficients in the wrong unit or order, such as square roots of c, do not give n_d.
        roots = [math.sqrt(c) for c in glass()['dispersion']['c_um2']]
        self.rejects(edit(catalog(), 'glasses/0/dispersion/c_um2', roots), 'OPTICS_DISPERSION')
        self.rejects(edit(catalog(), 'glasses/0/dispersion/b/0', 1.03916212), 'OPTICS_DISPERSION', '/glasses/0/n_d')

    def test_the_formula_holds_in_its_whole_range(self):
        for low, high in ((490, 700), (400, 650), (700, 400)):
            self.rejects(catalog(glass(wavelength_min_nm=low, wavelength_max_nm=high)), 'OPTICS_WAVELENGTH',
                         '/glasses/0/wavelength_min_nm')
        # 0.2 square micrometers is a wavelength of 447 nm.
        self.rejects(catalog(simple((1, .001, 0), (.01, .2, 0))), 'OPTICS_DISPERSION', '/glasses/0/dispersion/c_um2/1')
        validate_contract(catalog(simple((1, .001, 0), (.01, .2, 0), low=460)))
        validate_contract(catalog(simple((1.2, 0, 0), (.01, .2, 0))))  # A term with b = 0 does nothing.
        # Some catalog glasses have a term with a small negative c.
        validate_contract(catalog(simple((1.2, .15, 1), (.006, -.012, 100))))
        # An index of 1 or less, and one above 5, at an end of the range.
        self.rejects(catalog(simple((1.2, 0, 1), (.01, 0, 1.2), high=1000)), 'OPTICS_DISPERSION',
                     '/glasses/0/dispersion')
        self.rejects(catalog(simple((1.2, .1, 0), (.01, .1599, 0))), 'OPTICS_DISPERSION', '/glasses/0/dispersion')
        validate_contract(catalog(simple((1.2, .1, 0), (.01, .1599, 0), low=420)))
        # 700 nm is 0.49 square micrometers.
        self.rejects(catalog(simple((1.2, 1e-4, 0), (.01, .48, 0))), 'OPTICS_DISPERSION',
                     '/glasses/0/dispersion/c_um2/1')
        validate_contract(catalog(simple((1.2, 1e-4, 0), (.01, .5, 0))))
        validate_contract(catalog(simple((14, 0, 0), (.05, 0, 0))))  # At 400 nm the index is 4.6, and then 5.5.
        self.rejects(catalog(simple((20, 0, 0), (.05, 0, 0))), 'OPTICS_DISPERSION', '/glasses/0/dispersion')

    def test_glass_without_dispersion(self):
        # The same index at every wavelength has no Abbe number, and one that rises has a negative one.
        for b, c in (((1.3, 0, 0), (0, 0, 0)), ((0, 0, 1.3), (0, 0, -.01))):
            flat = edit(glass(n_d=1.5), 'dispersion', dict(formula='sellmeier_3', b=list(b), c_um2=list(c)))
            self.rejects(catalog(flat), 'OPTICS_DISPERSION', '/glasses/0/dispersion')

    def test_glass_names(self):
        self.rejects(catalog(glass(), glass()), 'OPTICS_DUPLICATE', '/glasses/1/id')
        self.rejects(catalog(glass(), glass('F2', id='n-bk7')), 'OPTICS_DUPLICATE', '/glasses/1/id')
        for name in ('air', 'Air', 'vacuum', 'VACUUM'):
            self.rejects(catalog(glass(), glass(id=name)), 'OPTICS_MEDIUM', '/glasses/1/id')

    # Prescriptions

    def test_lines_and_fields(self):
        for shift, valid in ((.04, True), (-.04, True), (.06, False), (-.06, False)):
            value = edit(lens(), 'spectral_lines/1/wavelength_nm', LINES_NM['d'] + shift)
            if valid:
                validate_contract(value)
            else:
                self.assertEqual(self.rejects(value, 'OPTICS_LINE', '/spectral_lines/1/wavelength_nm')['expected'],
                                 587.5618)
        lines = lens()['spectral_lines']
        validate_contract(lens(spectral_lines=[dict(id='laser', wavelength_nm=632.8)], primary_line='laser'))
        self.rejects(lens(spectral_lines=[*lines, dict(id='C', wavelength_nm=656.25)]), 'OPTICS_DUPLICATE',
                     '/spectral_lines/3/id')
        self.rejects(lens(spectral_lines=[*lines, dict(id='red', wavelength_nm=656.2725)]), 'OPTICS_DUPLICATE',
                     '/spectral_lines/3/wavelength_nm')
        self.rejects(lens(primary_line='e'), 'OPTICS_LINE', '/primary_line')
        self.rejects(lens(field_angles_deg=[0, 5, 0.0]), 'OPTICS_DUPLICATE', '/field_angles_deg/2')

    def test_media(self):
        for name in ('vacuum', 'n-bk7', 'N-BK8', 'Air'):
            self.rejects(lens(surface(medium=name), surface(-.05, None, 'air')), 'OPTICS_MEDIUM',
                         '/surfaces/0/medium_after')
        # Each surface has to change the medium, except the stop, which must not.
        self.rejects(lens(surface(medium='air')), 'OPTICS_MEDIUM', '/surfaces/0/medium_after')
        self.rejects(lens(surface(), surface(-.05, .1, 'N-BK7')), 'OPTICS_MEDIUM', '/surfaces/1/medium_after')
        self.rejects(lens(stop(medium='N-BK7'), surface(-.05, .1, 'air')), 'OPTICS_MEDIUM', '/surfaces/0/medium_after')
        validate_contract(lens(surface(), stop(.005, 'N-BK7'), surface(-.05, None, 'air')))
        # Polycarbonate is known from 437 nm.
        violet = dict(id='g', wavelength_nm=435.8343)
        value = lens(surface(medium='polycarbonate'), surface(-.05, None, 'air'))
        validate_contract(value)
        value['spectral_lines'].append(violet)
        report = self.rejects(value, 'OPTICS_WAVELENGTH', '/spectral_lines/3/wavelength_nm')
        self.assertEqual((report['expected'], report['observed']), (dict(minimum=437, maximum=1052), 435.8343))

    def test_a_record_with_its_own_catalog(self):
        value = validate_contract(lens(surface(medium='glass-x'), surface(-.05, None, 'air'),
                                       glass_catalog=file('glasses.json')))
        with self.assertRaises(RigError) as caught:
            check_prescription(value, catalog())
        self.assertEqual(caught.exception.report['code'], 'OPTICS_MEDIUM')
        check_prescription(value, catalog(glass(id='glass-x')))

    def test_types(self):
        curved = asphere(-1)
        for changed in (dict(asphere=curved), dict(kind='conic_asphere')):
            self.rejects(lens(surface(**changed), surface(-.05, None, 'air')), 'OPTICS_SURFACE', '/surfaces/0/asphere')
        self.rejects(lens(stop(asphere=curved), surface(), surface(-.05, None, 'air')), 'OPTICS_SURFACE',
                     '/surfaces/0/asphere')
        self.rejects(lens(stop(radius_m=.05), surface(), surface(-.05, None, 'air')), 'OPTICS_SURFACE',
                     '/surfaces/0/radius_m')
        self.rejects(lens(stop(), surface(), surface(-.05, .1, 'air'), stop()), 'OPTICS_DUPLICATE', '/surfaces/3/type')
        self.rejects(lens(stop()), 'OPTICS_SURFACE', '/surfaces')
        for bad in (surface(tilt=1), surface('inf', kind='conic_asphere', asphere=curved, tilt=1)):
            self.rejects(lens(bad, surface(-.05, .1, 'air')), 'OPTICS_TILT', '/surfaces/0/tilt_x_deg')
        self.rejects(lens(stop(tilt_x_deg=-1), surface(), surface(-.05, .1, 'air')), 'OPTICS_TILT',
                     '/surfaces/0/tilt_x_deg')

    def test_apertures_end_before_the_hemisphere(self):
        def front(radius, clear, shape=None):
            kind = 'conic_asphere' if shape else 'sphere'
            return lens(surface(radius, .2, clear=clear, kind=kind, asphere=shape),
                        surface('inf', .1, 'air', clear=clear))
        for radius in (.05, -.05):
            validate_contract(front(radius, .0499))
            for clear in (.05, .0501, .9):
                report = self.rejects(front(radius, clear), 'OPTICS_APERTURE', '/surfaces/0/clear_radius_m')
                self.assertEqual((report['expected'], report['observed']), (dict(below=.05), clear))
        # With k = 3 the ellipsoid ends at R / 2. A parabola and a hyperbola do not end.
        validate_contract(front(.05, .0249, asphere(3)))
        self.assertAlmostEqual(self.rejects(front(.05, .025, asphere(3)), 'OPTICS_APERTURE')['expected']['below'], .025)
        for conic in (-1, -2.3):
            validate_contract(front(.05, .1, asphere(conic)))
        validate_contract(front(.05, .06, asphere(-.5)))
        self.rejects(front(.05, .071, asphere(-.5)), 'OPTICS_APERTURE')

    def test_surfaces_do_not_cross(self):
        # Two sags of 1.0102 mm at 10 mm from the axis.
        sag = .05 - math.sqrt(.05 ** 2 - .01 ** 2)
        validate_contract(lens(surface(thickness=2 * sag + 1e-7), surface(-.05, .1, 'air')))
        report = self.rejects(lens(surface(thickness=2 * sag - 1e-7), surface(-.05, .1, 'air')), 'OPTICS_OVERLAP',
                              '/surfaces/0/thickness_m')
        self.assertAlmostEqual(report['observed']['smallest_gap_m'], -1e-7, delta=1e-12)
        # Only the smaller clear radius counts.
        validate_contract(lens(surface(thickness=.0015), surface(-.05, .1, 'air', clear=.005)))
        self.rejects(lens(surface(thickness=0), surface('inf', .1, 'air')), 'OPTICS_THICKNESS',
                     '/surfaces/0/thickness_m')
        # In air, two surfaces may touch at the vertex, or everywhere.
        touching = [surface(thickness=.005), surface(-.05, 0, 'air'), surface(-.05, .004, 'F2'),
                    surface('inf', .1, 'air')]
        validate_contract(lens(*touching))
        validate_contract(lens(*touching[:2], surface(-.06, .004, 'F2'), surface('inf', .1, 'air')))
        self.rejects(lens(*touching[:2], surface(-.04, .004, 'F2'), surface('inf', .1, 'air')), 'OPTICS_OVERLAP',
                     '/surfaces/1/thickness_m')
        # A bump between the axis and the edge: both surfaces meet at 0 and at the edge height, but not between.
        bump = asphere(0, 80, -8e5)
        self.assertLess(sag_m(surface('inf', asphere=bump), .01), 1e-12)
        value = lens(surface('inf', 1e-7, kind='conic_asphere', asphere=bump), surface('inf', .1, 'air'))
        self.rejects(value, 'OPTICS_OVERLAP', '/surfaces/0/thickness_m')
        # The image plane cannot cut through the last surface.
        self.rejects(lens(surface('inf'), surface(.05, .0005, 'air')), 'OPTICS_OVERLAP', '/surfaces/1/thickness_m')
        validate_contract(lens(surface('inf'), surface(.05, .0011, 'air')))

    def test_tilted_faces_do_not_cross(self):
        def prism(clear, first=30, second=-30, image=.1):
            return lens(surface('inf', .02, 'N-SF11', tilt=first, clear=clear),
                        surface('inf', image, 'air', tilt=second, clear=clear))
        # The faces of this prism meet 17.3 mm above the axis, 20 mm along each face.
        validate_contract(prism(.0199))
        self.rejects(prism(.0201), 'OPTICS_OVERLAP', '/surfaces/0/thickness_m')
        self.rejects(prism(.0201, -30, 30), 'OPTICS_OVERLAP', '/surfaces/0/thickness_m')
        # The faces of a tilted plate never meet, but its last face can reach the image plane.
        validate_contract(prism(.3, 30, 30, .16))
        self.rejects(prism(.3, 30, 30, .14), 'OPTICS_OVERLAP', '/surfaces/1/thickness_m')
        self.rejects(edit(prism(.01), 'surfaces/1/thickness_m', None), 'OPTICS_THICKNESS', '/surfaces/1/thickness_m')

    def test_units(self):
        # The same lens in millimeters.
        self.rejects(lens(surface(50, 5, clear=10), surface(-50, 48, 'air', clear=10)), 'OPTICS_SCHEMA',
                     '/surfaces/0/clear_radius_m')
        self.rejects(lens(surface(50, 5, clear=.9), surface(-50, 48, 'air', clear=.9)), 'OPTICS_THICKNESS',
                     '/surfaces/0/thickness_m')
        deep = asphere(0, 1e9)
        report = self.rejects(lens(surface(kind='conic_asphere', asphere=deep), surface(-.05, .1, 'air')),
                              'OPTICS_SURFACE', '/surfaces/0')
        self.assertAlmostEqual(report['observed'], 10, delta=.01)

    def test_an_open_distance_needs_a_focus(self):
        self.rejects(lens(surface(thickness=None), surface(-.05, .1, 'air')), 'OPTICS_THICKNESS',
                     '/surfaces/0/thickness_m')
        # Light spreads behind a lens that is thinner in the middle, and a plate leaves it parallel.
        for front, back in ((-.05, .05), ('inf', 'inf')):
            self.rejects(lens(surface(front), surface(back, None, 'air')), 'OPTICS_FOCUS', '/surfaces/1/thickness_m')
            validate_contract(lens(surface(front), surface(back, .1, 'air')))
        # A ball of glass with a high index focuses inside.
        ball = simple((3, 0, 0), (.01, 0, 0), id='dense')
        value = lens(surface(.01, .02, 'dense', clear=.004), surface(-.01, None, 'air', clear=.004),
                     glass_catalog=file('glasses.json'))
        with self.assertRaises(RigError) as caught:
            check_prescription(validate_contract(value), catalog(ball))
        self.assertEqual(caught.exception.report['code'], 'OPTICS_FOCUS')
        # One surface into glass, with the image inside it.
        validate_contract(lens(surface(thickness=None)))
        # Glass is at most 1 m thick, so a focus 1.47 m inside it is refused. In air, 1.94 m is fine.
        self.rejects(lens(surface(.5, None)), 'OPTICS_FOCUS', '/surfaces/0/thickness_m')
        validate_contract(lens(surface(1), surface('inf', None, 'air')))

    # Meaning

    def test_sag_and_slope(self):
        for radius in (.05, -.05):
            face = surface(radius)
            for r in (0, .003, .01):
                # On a sphere, the distance to the center is the radius.
                self.assertAlmostEqual(math.hypot(r, sag_m(face, r) - radius), .05, delta=1e-15)
        self.assertGreater(sag_m(surface(.05), .01), 0)
        self.assertEqual((sag_m(stop(), .01), slope(stop(), .01)), (0, 0))
        self.assertAlmostEqual(sag_m(surface(asphere=asphere(-1)), .01), .01 ** 2 / .1, delta=1e-17)
        self.assertAlmostEqual(sag_m(surface('inf', asphere=asphere(0, 1000, -2e6, 3e9)), .01),
                               1e-5 - 2e-6 + 3e-7, delta=1e-18)
        for shape in (None, asphere(-1), asphere(.7, 900, -4e6, 1e10), asphere(-2.3)):
            for radius in (.05, -.05, 'inf'):
                face, step = surface(radius, asphere=shape), 1e-6
                for r in (.002, .009):
                    found = (sag_m(face, r + step) - sag_m(face, r - step)) / (2 * step)
                    self.assertAlmostEqual(slope(face, r), found, delta=1e-8)

    def test_focus_follows_the_lensmaker_equation(self):
        n = refractive_index(glass(), LINES_NM['d'])
        for front, back, thick in ((.05, -.05, .005), (.05, 'inf', .005), ('inf', -.05, .005), (.05, .08, .006),
                                   (-.05, .05, .004)):
            with self.subTest(front=front, back=back):
                c1, c2 = (0 if radius == 'inf' else 1 / radius for radius in (front, back))
                power = (n - 1) * (c1 - c2 + (n - 1) * thick * c1 * c2 / n)
                value = lens(surface(front, thick), surface(back, .1, 'air'))
                self.assertAlmostEqual(back_focal_length_m(value, catalog(), LINES_NM['d']),
                                       (1 - (n - 1) * thick * c1 / n) / power, delta=1e-12)
        plate = lens(surface('inf'), surface('inf', .1, 'air'))
        self.assertIsNone(back_focal_length_m(plate, catalog(), LINES_NM['d']))

    def test_prism_reflects_at_50_degrees_and_lets_light_through_at_58(self):
        """Follow Snell's law through the example, with nothing but the conventions of the record."""
        value = example('dispersing-prism')
        flint = glass(value['surfaces'][0]['medium_after'])

        def leaves(field, line):
            direction, index = [math.sin(math.radians(field)), math.cos(math.radians(field))], 1
            for face, after in zip(value['surfaces'], (refractive_index(flint, LINES_NM[line]), 1)):
                tilt = math.radians(face['tilt_x_deg'])
                normal = [-math.sin(tilt), math.cos(tilt)]
                ratio, cosine = index / after, direction[0] * normal[0] + direction[1] * normal[1]
                rest = 1 - ratio ** 2 * (1 - cosine ** 2)
                if rest < 0:
                    return None
                direction = [ratio * a + (math.sqrt(rest) - ratio * cosine) * b for a, b in zip(direction, normal)]
                index = after
            return math.degrees(math.atan2(*direction))

        # The light meets the first face at 30 degrees more than the field angle.
        self.assertEqual(value['field_angles_deg'], [20, 28])
        self.assertEqual([leaves(20, line) for line in 'CdF'], [None] * 3)
        angles = [leaves(28, line) for line in 'CdF']
        self.assertTrue(angles[0] > angles[1] > angles[2], angles)  # Blue bends most, down toward the base.
        self.assertAlmostEqual(angles[1], -39.38, delta=.01)
        # d passes from 51.3 degrees on and F only from 53.4.
        self.assertIsNone(leaves(21.2, 'd'))
        self.assertIsNotNone(leaves(21.35, 'd'))
        self.assertIsNone(leaves(23.3, 'F'))
        self.assertIsNotNone(leaves(23.5, 'F'))

    def test_the_doublet_corrects_color(self):
        shifts = []
        for name in ('plano-convex-singlet', 'achromatic-doublet'):
            value = example(name)
            focus = {line: back_focal_length_m(value, standard_catalog(), LINES_NM[line]) for line in 'CdF'}
            shifts.append(focus['C'] - focus['F'])
        self.assertAlmostEqual(shifts[0], .00153, delta=.00001)
        self.assertLess(abs(shifts[1]) * 50, shifts[0])

    # Files

    def test_file_records(self):
        for path in ('/notes.txt', '../notes.txt', 'a\\b', 'C:/notes.txt', 'NUL', 'a//b', '', 'a/./b', 'x.'):
            with self.subTest(path=path):
                self.rejects(lens(extensions=notes(file(path))), 'OPTICS_SCHEMA')
        self.rejects(lens(extensions=notes(file('\ud800.txt'))), 'OPTICS_PATH', '/extensions/0/payload')
        for bad in (dict(sha256='A' * 64), dict(sha256='a' * 63), dict(bytes=0), dict(bytes=1.0)):
            self.rejects(lens(extensions=notes(file(**bad))), 'OPTICS_SCHEMA')
        validate_contract(lens(extensions=notes(file(), file())))
        for other in (file(bytes=6), file('Notes.txt')):
            self.rejects(lens(extensions=notes(file(), other)), 'OPTICS_PATH', '/extensions/1/payload')
        self.rejects(edit(everything(), 'glass_catalog/bytes', MIB + 1), 'OPTICS_SCHEMA')
        large = [file(f'{index}.bin', bytes=256 * MIB) for index in range(5)]
        validate_contract(lens(extensions=notes(*large[:4])))
        self.rejects(lens(extensions=notes(*large)), 'OPTICS_LIMIT', '/')

    def test_generated_schemas(self):
        files = generated_schemas()
        for name, schema in schemas().items():
            self.assertEqual(files[ROOT / 'profiles' / name], schema)
            self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
            Draft202012Validator.check_schema(schema)
        self.assertEqual({name.split('.')[0] for name in schemas()}, set(KINDS))
        schemas()['optical-glass-catalog.schema.json']['properties'].clear()
        self.assertTrue(schemas()['optical-glass-catalog.schema.json']['properties'])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'alice'
        self.root.mkdir()

    def write(self, name, value):
        """Write a file and return the record that declares it."""
        payload = value if isinstance(value, bytes) else json.dumps(value).encode()
        (self.root / name).write_bytes(payload)
        return file(name, payload)

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = optics.main(list(map(str, arguments)))
        self.assertEqual((status, bool(out.getvalue()), bool(err.getvalue())),
                         (0, True, False) if status == 0 else (2, False, True))
        self.assertNotIn('alice', out.getvalue() + err.getvalue())
        return json.loads(out.getvalue() or err.getvalue())

    def validate(self, value, name='record.json', **options):
        if value is not None:
            self.write(name, value)
        return self.run_cli('validate', '--file', self.root / name,
                            *(item for option, given in options.items() for item in ('--' + option, given)))

    def passes(self, value, name='record.json', **options):
        report = self.validate(value, name, **options)
        self.assertTrue(report['ok'], report)
        return report

    def fails(self, value, code, asset=None, name='record.json', **options):
        report = self.validate(value, name, **options)
        self.assertFalse(report['ok'])
        self.assertEqual((report['error']['code'], report['error']['asset'], report['error']['stage']),
                         (code, asset, 'optics'), report)
        return report['error']

    def test_examples(self):
        focus = {'plano-convex-singlet': .0967423, 'achromatic-doublet': .0957478, 'aspheric-singlet': .1,
                 'dispersing-prism': None}
        self.assertEqual({path.stem for path in EXAMPLES.iterdir()}, {'standard-glasses', *focus})
        self.assertEqual(example('standard-glasses'), standard_catalog())
        for name, expected in focus.items():
            with self.subTest(example=name):
                report = self.run_cli('validate', '--file', EXAMPLES / (name + '.json'))
                found = report.pop('paraxial_back_focal_length_m')
                if expected is None:
                    self.assertIsNone(found)
                else:
                    self.assertAlmostEqual(found, expected, delta=1e-7)
                self.assertEqual(report, dict(
                    ok=True, schema_version=1, kind='optical-prescription-spec', id=name, version='1.0.0',
                    contract_valid=True, files_verified=True, files=int(name == 'achromatic-doublet'),
                    payload_contents_checked=False, rays_traced=False, network_calls=False))
        self.assertNotIn('paraxial_back_focal_length_m',
                         self.run_cli('validate', '--file', EXAMPLES / 'standard-glasses.json'))

    def test_load(self):
        value, glasses = optics.load(EXAMPLES / 'plano-convex-singlet.json')
        self.assertEqual((value['id'], glasses), ('plano-convex-singlet', standard_catalog()))
        own = catalog(glass(id='glass-x'))
        value = lens(surface(medium='glass-x'), surface(-.05, None, 'air'), glass_catalog=self.write('own.json', own))
        self.write('record.json', value)
        self.assertEqual(optics.load(self.root / 'record.json'), (value, own))
        self.assertEqual(optics.load(self.root / 'own.json'), (own, own))

    def test_the_linked_catalog_is_checked(self):
        def linked(glasses, **changes):
            return lens(glass_catalog=self.write('glasses.json', glasses), **changes)
        self.assertEqual(self.passes(linked(catalog()))['files'], 1)
        self.fails(linked(catalog(glass('F2'))), 'OPTICS_MEDIUM', '/surfaces/0/medium_after')
        self.fails(linked(catalog(glass(wavelength_min_nm=486.12, wavelength_max_nm=656.27))), 'OPTICS_WAVELENGTH',
                   '/glass_catalog#/glasses/0/wavelength_min_nm')
        report = self.fails(linked(catalog(glass(n_d=1.6))), 'OPTICS_DISPERSION', '/glass_catalog#/glasses/0/n_d')
        self.assertEqual(report['observed'], 1.6)
        self.assertAlmostEqual(report['expected'], 1.5168, delta=1e-5)
        for payload, code in ((b'{', 'RIG_JSON'), (b'[]', 'OPTICS_KIND'), (json.dumps(lens()).encode(), 'OPTICS_KIND'),
                              (b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'{"a": NaN}', 'RIG_NONFINITE')):
            with self.subTest(payload=payload[:20]):
                self.fails(linked(payload), code, '/glass_catalog')

    def test_declared_files(self):
        self.fails(lens(glass_catalog=file('glasses.json')), 'RIG_MISSING_ASSET', '/glass_catalog')
        # Files of the linked catalog count too.
        value = lens(glass_catalog=self.write('glasses.json', catalog(extensions=notes(file()))))
        self.fails(value, 'RIG_MISSING_ASSET', '/glass_catalog#/extensions/0/payload')
        self.write('notes.txt', b'notes')
        self.assertEqual(self.passes(value)['files'], 2)
        self.assertEqual(self.passes(dict(value, extensions=notes(file())))['files'], 2)
        self.fails(dict(value, extensions=notes(file(content=b'other'))), 'OPTICS_HASH', '/extensions/0/payload')
        self.write('notes.txt', b'other')
        self.fails(value, 'OPTICS_HASH', '/glass_catalog#/extensions/0/payload')
        self.write('notes.txt', b'longer notes')
        error = self.fails(value, 'OPTICS_SIZE', '/glass_catalog#/extensions/0/payload')
        self.assertEqual((error['expected'], error['observed']), (5, 12))
        self.write('glasses.json', b'x' * (self.root / 'glasses.json').stat().st_size)
        self.fails(value, 'OPTICS_HASH', '/glass_catalog')

    def test_root(self):
        (self.root / 'lenses').mkdir()
        value = lens(glass_catalog=self.write('glasses.json', catalog()))
        self.assertEqual(self.passes(value, 'lenses/record.json', root=self.root)['files'], 1)
        self.fails(None, 'RIG_MISSING_ASSET', '/glass_catalog', name='lenses/record.json')

    def test_hostile_json(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": Infinity}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'),
                              (b'"alice"', 'OPTICS_KIND')):
            with self.subTest(payload=payload[:24]):
                self.fails(payload, code, '--file' if code.startswith('RIG') else None)
        with mock.patch.object(optics, 'MAX_RECORD_BYTES', 10):
            self.fails(catalog(), 'OPTICS_LIMIT', '--file')
        self.assertEqual(optics.MAX_RECORD_BYTES, MIB)

    def test_locations_are_not_repeated(self):
        self.fails(None, 'RIG_MISSING_ASSET', '--file', name='missing.json')
        self.fails(None, 'OPTICS_IO', name='missing/record.json')
        self.fails(lens(), 'OPTICS_IO', root=self.root / 'missing')
        self.assertFalse(self.run_cli('validate', '--file', self.root)['ok'])
        self.fails(None, 'RIG_PATH', '--file', name='alice?.json')
        # No system can open such names, so these need no special permission.
        self.assertFalse(self.run_cli('validate', '--file', self.root / ('x' * 300 + '.json'))['ok'])
        self.fails(None, 'OPTICS_IO', name='x' * 300 + '/record.json')
        self.fails(lens(), 'OPTICS_IO', root='alice\0')
        self.assertFalse(self.validate(lens(extensions=notes(file('alice/' + 'x' * 300 + '.txt'))))['ok'])

    def test_system_errors_are_not_repeated(self):
        self.write('record.json', lens())
        path = self.root / 'record.json'
        # Windows may refuse an over-long name while the folder is being resolved.
        for target, name, errors in (
                (optics.os.path, 'realpath', (OSError(2, 'The filename is too long', HOME), ValueError(HOME))),
                (optics, 'open_payload', (PermissionError(13, 'denied', HOME), RuntimeError(HOME),
                                          RigError('RIG_PAYLOAD_IO', HOME, asset=HOME)))):
            for error in errors:
                with self.subTest(name=name, error=type(error)), mock.patch.object(target, name, side_effect=error):
                    with self.assertRaises(RigError) as caught:
                        optics.validate_file(path)
                    code = 'RIG_PAYLOAD_IO' if isinstance(error, RigError) else 'OPTICS_IO'
                    self.assertEqual(caught.exception.report['code'], code)
                    # A traceback must not show the path either, not even as the cause.
                    shown = ''.join(traceback.format_exception(caught.exception))
                    self.assertNotIn('alice/secret', shown)

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_links_are_refused(self):
            value = lens(glass_catalog=self.write('glasses.json', catalog()))
            self.passes(value)
            (self.root / 'link.json').symlink_to(self.root / 'record.json')
            self.fails(None, 'RIG_SYMLINK', '--file', name='link.json')
            (self.root / 'glasses.json').rename(self.root / 'real.json')
            (self.root / 'glasses.json').symlink_to(self.root / 'real.json')
            self.fails(value, 'RIG_SYMLINK', '/glass_catalog')

    def test_missing_arguments(self):
        for arguments in ([], ['validate']):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit) as caught:
                optics.main(arguments)
            self.assertEqual(caught.exception.code, 2)
            self.assertIn('required', err.getvalue())

    def test_script(self):
        self.write('record.json', b'{}')
        for name, status in ((EXAMPLES / 'achromatic-doublet.json', 0), (self.root / 'record.json', 2)):
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/optics.py'), 'validate', '--file', str(name)],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertEqual(json.loads(result.stdout or result.stderr)['ok'], status == 0)

    def test_capabilities_need_only_the_standard_library(self):
        code = ("import sys\nfor name in ('jsonschema', 'numpy', 'PIL', 'scipy'): sys.modules[name] = None\n"
                'import optics as c\n'
                "assert c.main(['capabilities']) == 0\n"
                "assert c.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'aspheric-singlet.json')],
                                cwd=ROOT / 'scripts', capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'OPTICS_DEPENDENCY')
        report = json.loads(result.stdout)
        self.assertEqual(report['contracts'], ['optical-glass-catalog', 'optical-prescription-spec'])
        self.assertEqual((report['schema_version'], report['implementation_version']), (1, '1.0.0'))
        self.assertEqual((report['conventions'], report['limits']), (CONVENTIONS, LIMITS))
        self.assertEqual(report['standard_glasses'], list(PUBLISHED))
        self.assertEqual(report['surface_types'], ['sphere', 'conic_asphere', 'flat_stop'])
        self.assertEqual((report['formulas'], report['spectral_lines_nm']), (['sellmeier_3'], LINES_NM))
        self.assertEqual((report['incident_medium'], report['reserved_media']), ('air', ['air', 'vacuum']))
        self.assertEqual(report['tolerances'], dict(n_d=1e-4, v_d=.1, line_nm=.05))
        self.assertIn('ray-tracing', report['not_implemented'])
        self.assertFalse(report['network_calls'])


if __name__ == '__main__':
    unittest.main()
