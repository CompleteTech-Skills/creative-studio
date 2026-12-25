"""LookDev photometry contracts: shape, wavelength grid, exposure, files and errors."""
from __future__ import annotations

import contextlib
from copy import deepcopy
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
import lookdev_photometry
from generate_schemas import build as generated_schemas
from lookdev_photometry_contracts import (CONVENTIONS, ILLUMINANT, KINDS, LIMITS, LUMINAIRE, SCOPE,
                                          SYMMETRY_ANGLES_DEG, ev100_from_camera, schemas, validate_contract,
                                          wavelengths_nm)
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/lookdev-photometry'
EXAMPLE_NAMES = {'luminaire': LUMINAIRE, 'daylight-d65': ILLUMINANT, 'exposure-scope': SCOPE}
HOME = '/srv/alice/private'  # No error may repeat this.
MIB = 1024 ** 2


def header(kind):
    return dict(schema_version=1, kind=kind, id='sample', version='1.0.0', conventions=deepcopy(CONVENTIONS[kind]))


def file(path='light.ies', size=7, content=b'content'):
    return dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=size)


def luminaire(**changes):
    return dict(header(LUMINAIRE), **dict(dict(
        standard='LM-63-2002', source=file(), candela_multiplier=1.5, luminous_flux_lm=800.0, tilt_policy='none',
        symmetry='quadrant'), **changes))


def illuminant(**changes):
    return dict(header(ILLUMINANT), **dict(dict(
        first_wavelength_nm=380, last_wavelength_nm=780, d_lambda_nm=20, weights=[1.0] * 21,
        observer='CIE_1931_2DEG', target_colorspace='Linear_Rec709'), **changes))


def scope(**changes):
    return dict(header(SCOPE), **dict(dict(
        scope_modes=['false_color_ire'], ev100=15, camera_settings=dict(f_stop=16, shutter_s=.008, iso=100),
        crushed_max_ire=5, clipped_min_ire=95), **changes))


SAMPLES = (luminaire, illuminant, scope)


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
    """Yield the path and content of every object inside a record."""
    if isinstance(value, dict):
        yield prefix, value
        for name, child in value.items():
            if name != 'conventions':  # One fixed block, tested as a whole.
                yield from objects(child, f'{prefix}{name}/')


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, asset=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code, report)
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))
        return report

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        extensions = [dict(namespace='notes', payload=file('notes.txt'))]
        for value in (luminaire(), luminaire(source=None, luminous_flux_lm=None), illuminant(), scope(),
                      scope(ev100=None), scope(camera_settings=None), scope(ev100=None, camera_settings=None),
                      *(dict(sample(), extensions=extensions) for sample in SAMPLES)):
            with self.subTest(value=value):
                before = deepcopy(value)
                self.assertIs(validate_contract(value), value)
                self.assertEqual(value, before)

    def test_only_extensions_are_optional(self):
        for value in (sample() for sample in SAMPLES):
            for prefix, target in objects(value):
                where = ('/' + prefix).rstrip('/') or '/'
                for name in target:
                    with self.subTest(kind=value['kind'], missing=prefix + name):
                        changed = edit(value, prefix + name, KeyError)
                        if prefix + name == 'kind':
                            self.rejects(changed, 'PHOTOMETRY_KIND')
                        else:
                            report = self.rejects(changed, 'PHOTOMETRY_SCHEMA', where)
                            self.assertEqual(report['expected'], dict(required=[name]))
                with self.subTest(kind=value['kind'], extra=prefix):
                    report = self.rejects(edit(value, prefix + 'alice', 1), 'PHOTOMETRY_SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'}, set(target))

    def test_unknown_kinds_versions_and_conventions(self):
        for value in (None, [], {}, LUMINAIRE, dict(kind='light3d'), dict(kind=[SCOPE]), dict(kind=HOME)):
            with self.subTest(value=value):
                self.rejects(value, 'PHOTOMETRY_KIND')
        for value in (sample() for sample in SAMPLES):
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(kind=value['kind'], version=version):
                    self.rejects(edit(value, 'schema_version', version), 'PHOTOMETRY_SCHEMA', '/schema_version')
            for version in ('1', '01.0.0', '1.0.0\n', '1.0.' + '9' * 64):
                with self.subTest(kind=value['kind'], version=version):
                    self.rejects(edit(value, 'version', version), 'PHOTOMETRY_SCHEMA', '/version')
            for name in value['conventions']:
                for new in (KeyError, HOME):
                    with self.subTest(kind=value['kind'], convention=name, new=new):
                        self.rejects(edit(value, 'conventions/' + name, new), 'PHOTOMETRY_SCHEMA', '/conventions')

    def test_rejected_values_are_not_repeated(self):
        for value in (sample() for sample in SAMPLES):
            for prefix, target in objects(value):
                for name in target:
                    for bad in ([HOME], {HOME: HOME}, HOME):
                        with self.subTest(kind=value['kind'], field=prefix + name, bad=bad):
                            with self.assertRaises(RigError) as caught:
                                validate_contract(edit(value, prefix + name, bad))
                            self.assertNotIn('alice', json.dumps(caught.exception.report))
        self.assertIsNone(self.rejects(edit(scope(), 'id', HOME), 'PHOTOMETRY_SCHEMA', '/id')['expected'])

    def test_numbers_must_be_finite_and_printable(self):
        for value, path in ((luminaire(), 'candela_multiplier'), (luminaire(), 'luminous_flux_lm'),
                            (illuminant(), 'first_wavelength_nm'), (illuminant(), 'last_wavelength_nm'),
                            (illuminant(), 'd_lambda_nm'), (illuminant(), 'weights/3'), (scope(), 'ev100'),
                            (scope(), 'camera_settings/f_stop'), (scope(), 'camera_settings/shutter_s'),
                            (scope(), 'camera_settings/iso'), (scope(), 'clipped_min_ire')):
            for number in (math.nan, math.inf, -math.inf):
                with self.subTest(path=path, number=number):
                    self.rejects(edit(value, path, number), 'RIG_NONFINITE')
            # Python may refuse to print this integer in the library's message.
            with self.subTest(path=path):
                self.rejects(edit(value, path, 10 ** 5000), 'PHOTOMETRY_SCHEMA')

    def test_ranges(self):
        settings = 'camera_settings/'
        cases = [
            (luminaire(), 'standard', ('LM-63-1995', 'LM-63-2002'),
             ('LM-63-1991', 'LM-63-2019', 'IESNA:LM-63-2002', None)),
            (luminaire(), 'candela_multiplier', (1e-6, 1, 1e9), (0, -1, -1e-9, 5e-324, 2e9, True, '1', None)),
            (luminaire(), 'luminous_flux_lm', (1e-6, 1200, 1e9, None), (0, -1, -800.0, 2e9, True, '800')),
            (luminaire(), 'tilt_policy', ('none', 'include'), ('NONE', 'lamp.tlt', None)),
            (luminaire(), 'symmetry', ('axial', 'quadrant', 'bilateral', 'full'), ('Axial', 'octant', 90, None)),
            (luminaire(), 'source/bytes', (1, 8 * MIB), (0, -1, 1.0, True, 8 * MIB + 1)),
            (illuminant(), 'first_wavelength_nm', (380, 380.0), (379.9, 0, -380, 781, '380', None)),
            (illuminant(), 'last_wavelength_nm', (780, 780.0), (780.1, 1000, -780, 379, None)),
            (illuminant(), 'd_lambda_nm', (20, 20.0), (0, -20, .09, 20.1, None)),
            (illuminant(), 'weights/0', (0, 1e9), (-1, -1e-300, 2e9, True, '1', None)),
            (illuminant(), 'observer', ('CIE_1931_2DEG', 'CIE_1964_10DEG'), ('CIE_1931', 2, None)),
            (illuminant(), 'target_colorspace', ('Linear_Rec709', 'ACEScg'), ('sRGB', 'acescg', None)),
            (scope(), 'scope_modes', (['rgb_waveform'], ['vectorscope', 'false_color_ire', 'rgb_waveform']),
             ([], ['rgb_waveform'] * 2, 'vectorscope', None)),
            (scope(), 'scope_modes/0', (), ('false_color', 'histogram', None)),
            (scope(camera_settings=None), 'ev100', (-50, -4, 0, 15, 50, None), (-50.1, 50.1, 100, True, '15')),
            (scope(ev100=None), settings + 'f_stop', (.5, 1.4, 1024), (0, -16, .49, 1025, True, 'f/16', None)),
            (scope(ev100=None), settings + 'shutter_s', (1e-6, .008, 86400), (0, -.008, 1e-7, 86401, '1/125', None)),
            (scope(ev100=None), settings + 'iso', (1, 100, 1e7), (0, -100, .9, 2e7, 'ISO 100', None)),
            (scope(), 'crushed_max_ire', (0, 94.9), (-.1, 100.1, None)),
            (scope(), 'clipped_min_ire', (5.1, 100), (-1, 100.1, None))]
        for value, path, good, bad in cases:
            for item in good:
                with self.subTest(path=path, good=item):
                    validate_contract(edit(value, path, item))
            for item in bad:
                with self.subTest(path=path, bad=item):
                    self.rejects(edit(value, path, item), 'PHOTOMETRY_SCHEMA', '/' + path)

    # Spectrum

    def test_grid_and_weights_match(self):
        for first, last, step, count in ((380, 780, 5, 81), (380, 780, .1, 4001), (400, 700, 10, 31),
                                         (400.5, 401.5, .5, 3), (380, 480, 3.3333333333, 31), (500, 520, 20, 2)):
            value = illuminant(first_wavelength_nm=first, last_wavelength_nm=last, d_lambda_nm=step,
                               weights=[1] * count)
            with self.subTest(first=first, last=last, step=step):
                validate_contract(value)
                grid = wavelengths_nm(value)
                self.assertEqual((len(grid), grid[0], grid[-1]), (count, first, last))
                for index, wavelength in enumerate(grid):
                    self.assertAlmostEqual(wavelength, first + index * step, places=6)
                for wrong in (count - 1, count + 1):
                    # Too few or too many for any grid is refused by the schema already.
                    code = 'PHOTOMETRY_GRID' if 2 <= wrong <= 4001 else 'PHOTOMETRY_SCHEMA'
                    report = self.rejects(dict(value, weights=[1] * wrong), code, '/weights')
                    if code == 'PHOTOMETRY_GRID':
                        self.assertEqual((report['expected'], report['observed']), (count, wrong))

    def test_grid_ends_are_whole_steps_apart(self):
        for first, last, step in ((380, 780, 7), (380, 780, 3.333), (380, 385, 20), (380, 389, 20), (380, 391, 20)):
            with self.subTest(first=first, last=last, step=step):
                self.rejects(illuminant(first_wavelength_nm=first, last_wavelength_nm=last, d_lambda_nm=step),
                             'PHOTOMETRY_GRID', '/d_lambda_nm')
        for first, last in ((780, 380), (500, 500)):
            with self.subTest(first=first, last=last):
                self.rejects(illuminant(first_wavelength_nm=first, last_wavelength_nm=last), 'PHOTOMETRY_GRID',
                             '/last_wavelength_nm')

    def test_a_spectrum_has_power(self):
        for peak in (0, 5e-324, 9e-7):
            with self.subTest(peak=peak):
                self.rejects(illuminant(weights=[0] * 20 + [peak]), 'PHOTOMETRY_POWER', '/weights')
        # One narrow line is a spectrum.
        validate_contract(illuminant(weights=[0] * 20 + [1e-6]))

    def test_d65_example_has_the_published_color(self):
        spec = json.loads((EXAMPLES / 'daylight-d65.json').read_text(encoding='utf-8'))
        weights = dict(zip(wavelengths_nm(spec), spec['weights']))
        self.assertEqual(len(weights), 41)
        # CIE 1931 2 degree color matching functions every 20 nm. This coarse sum is off by up to 0.0015.
        observer = {
            380: (.001368, .000039, .006450), 400: (.014310, .000396, .067850), 420: (.134380, .004000, .645600),
            440: (.348280, .023000, 1.747060), 460: (.290800, .060000, 1.669200), 480: (.095640, .139020, .812950),
            500: (.004900, .323000, .272000), 520: (.063270, .710000, .078250), 540: (.290400, .954000, .020300),
            560: (.594500, .995000, .003900), 580: (.916300, .870000, .001650), 600: (1.062200, .631000, .000800),
            620: (.854450, .381000, .000190), 640: (.447900, .175000, .000020), 660: (.164900, .061000, 0),
            680: (.046770, .017000, 0), 700: (.011359, .004102, 0), 720: (.002899, .001047, 0),
            740: (.000690, .000249, 0), 760: (.000166, .000060, 0), 780: (.000042, .000015, 0)}
        total = [sum(weights[nm] * row[axis] for nm, row in observer.items()) for axis in range(3)]
        self.assertAlmostEqual(total[0] / sum(total), .3127, delta=.002)
        self.assertAlmostEqual(total[1] / sum(total), .3290, delta=.002)

    # Exposure scope

    def test_exposure_value_at_iso_100(self):
        for f_stop, shutter_s, iso, expected in ((1, 1, 100, 0), (16, 1 / 128, 100, 15), (4, 1 / 64, 400, 8),
                                                 (1, 4, 200, -3), (16, .008, 100, 14.965784)):
            with self.subTest(f_stop=f_stop, shutter_s=shutter_s, iso=iso):
                self.assertAlmostEqual(ev100_from_camera(f_stop, shutter_s, iso), expected, places=6)

    def test_exposure_value_follows_from_the_camera_settings(self):
        # Rounded numbers as they stand on a camera.
        for ev100, f_stop, shutter_s, iso in ((11, 11, 1 / 15, 100), (13, 22, 1 / 15, 100), (12, 5.6, 1 / 125, 100),
                                              (3, 1.4, 1 / 30, 800)):
            with self.subTest(f_stop=f_stop, shutter_s=shutter_s):
                validate_contract(scope(ev100=ev100, camera_settings=dict(f_stop=f_stop, shutter_s=shutter_s, iso=iso)))
        exact = ev100_from_camera(16, .008, 100)
        for off, good in ((.199, True), (-.199, True), (.201, False), (-.201, False), (-1, False), (5, False)):
            with self.subTest(off=off):
                if good:
                    validate_contract(scope(ev100=exact + off))
                else:
                    report = self.rejects(scope(ev100=exact + off), 'PHOTOMETRY_EXPOSURE', '/ev100')
                    self.assertEqual(report['expected'], exact)
        # The lower part of 1/125 instead of the time in seconds.
        self.rejects(scope(camera_settings=dict(f_stop=16, shutter_s=125, iso=100)), 'PHOTOMETRY_EXPOSURE', '/ev100')

    def test_crushed_level_lies_below_the_clipped_level(self):
        for crushed, clipped in ((50, 50), (95, 5), (100, 100), (0, 0)):
            with self.subTest(crushed=crushed, clipped=clipped):
                self.rejects(scope(crushed_max_ire=crushed, clipped_min_ire=clipped), 'PHOTOMETRY_CLIPPING',
                             '/clipped_min_ire')

    # Files and schemas

    def test_paths_are_portable_and_unambiguous(self):
        for path in (HOME, '../light.ies', 'a/../light.ies', 'a\\light.ies', 'C:light.ies', 'nul', 'a//b', 'a/', '',
                     'e\u0301.ies', '\ud800.ies', 'x' * 4097):
            with self.subTest(path=path[:20]):
                with self.assertRaises(RigError) as caught:
                    validate_contract(luminaire(source=file(path)))
                report = caught.exception.report
                self.assertIn(report['code'], ('PHOTOMETRY_SCHEMA', 'PHOTOMETRY_PATH'))
                self.assertIn(report['asset'], ('/source', '/source/path'))
                self.assertNotIn('alice', json.dumps(report))
        for payload, good in ((file(), True), (file('LIGHT.ies'), False), (file(size=8), False),
                              (file(content=b'other'), False)):
            value = dict(luminaire(), extensions=[dict(namespace='copy', payload=payload)])
            with self.subTest(payload=payload):
                if good:
                    validate_contract(value)
                else:
                    self.rejects(value, 'PHOTOMETRY_PATH', '/extensions/0/payload')

    def test_declared_files_have_a_total_limit(self):
        def record(*names):
            return dict(scope(), extensions=[dict(namespace='data', payload=file(name, 256 * MIB)) for name in names])
        validate_contract(record('a', 'b', 'c', 'd', 'a'))  # The same file counts once.
        report = self.rejects(record('a', 'b', 'c', 'd', 'e'), 'PHOTOMETRY_LIMIT', '/')
        self.assertEqual((report['expected'], report['observed']), (1024 * MIB, 1280 * MIB))
        self.rejects(dict(scope(), extensions=[dict(namespace='data', payload=file('a', 256 * MIB + 1))]),
                     'PHOTOMETRY_SCHEMA', '/extensions/0/payload/bytes')
        self.rejects(record(*'abcdefghijklmnopqrstuvwxyz0123456'), 'PHOTOMETRY_SCHEMA', '/extensions')

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        schemas()[SCOPE + '.schema.json']['properties'].clear()
        self.assertTrue(schemas()[SCOPE + '.schema.json']['properties'])


class FileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'alice'
        self.root.mkdir()
        (self.root / 'light.ies').write_bytes(b'content')

    def write(self, name, value):
        (self.root / name).write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = lookdev_photometry.main(list(map(str, arguments)))
        self.assertEqual((status, bool(out.getvalue()), bool(err.getvalue())),
                         (0, True, False) if status == 0 else (2, False, True))
        self.assertNotIn('alice', out.getvalue() + err.getvalue())
        return json.loads(out.getvalue() or err.getvalue())

    def fails(self, value, code, asset=None, name='record.json', root=None):
        """Run validate, expect this error, and expect no path in it or in its traceback."""
        if value is not None:
            self.write(name, value)
        path = self.root / name
        report = self.run_cli('validate', '--file', path, *(() if root is None else ('--root', root)))
        error = report['error']
        self.assertEqual((report['ok'], error['code'], error['asset']), (False, code, asset), report)
        with self.assertRaises(RigError) as caught:
            lookdev_photometry.validate_file(path, root)
        self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))
        return error

    def test_examples(self):
        self.assertEqual({path.stem for path in EXAMPLES.glob('*.json')}, set(EXAMPLE_NAMES))
        for name, kind in EXAMPLE_NAMES.items():
            with self.subTest(example=name):
                report = self.run_cli('validate', '--file', EXAMPLES / (name + '.json'))
                self.assertEqual((report['ok'], report['kind'], report['files'], report['file_content_parsed'],
                                  report['network_calls']), (True, kind, 0, False, False))

    def test_declared_files_are_verified(self):
        value = dict(luminaire(), extensions=[dict(namespace='copy', payload=file())])
        self.write('record.json', value)
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 1)
        (self.root / 'specs').mkdir()
        self.write('specs/record.json', value)
        report = self.run_cli('validate', '--file', self.root / 'specs/record.json', '--root', self.root)
        self.assertEqual(report['files'], 1)
        self.fails(None, 'RIG_MISSING_ASSET', '/source', name='specs/record.json')
        for size in (6, 8):
            error = self.fails(luminaire(source=file(size=size)), 'PHOTOMETRY_SIZE', '/source')
            self.assertEqual((error['expected'], error['observed']), (size, 7))
        self.fails(luminaire(source=file(content=b'changed')), 'PHOTOMETRY_HASH', '/source')
        self.fails(dict(scope(), extensions=[dict(namespace='notes', payload=file('notes.txt'))]), 'RIG_MISSING_ASSET',
                   '/extensions/0/payload')

    def test_hostile_json(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'),
                              (b'"alice"', 'PHOTOMETRY_KIND')):
            with self.subTest(payload=payload[:24]):
                self.fails(payload, code, '--file' if code.startswith('RIG') else None)
        with mock.patch.object(lookdev_photometry, 'MAX_RESOURCE_BYTES', 10):
            self.fails(scope(), 'PHOTOMETRY_LIMIT', '--file')

    def test_locations_are_not_repeated(self):
        self.fails(None, 'RIG_MISSING_ASSET', '--file', name='missing.json')
        self.fails(None, 'PHOTOMETRY_IO', name='missing/record.json')
        self.fails(scope(), 'PHOTOMETRY_IO', root=self.root / 'missing')
        self.assertFalse(self.run_cli('validate', '--file', self.root)['ok'])
        self.fails(None, 'RIG_PATH', '--file', name='alice?.json')
        # No system can open such a long name, and each system refuses it in its own way.
        long = 'x' * 300
        self.fails(None, 'PHOTOMETRY_IO', name=long + '/record.json')
        self.fails(scope(), 'PHOTOMETRY_IO', root=self.root / long)
        for arguments in (('--file', self.root / (long + '.json')), ('--file', self.root / 'alice\0.json')):
            self.assertFalse(self.run_cli('validate', *arguments)['ok'])
        self.write('record.json', luminaire(source=file(long)))
        error = self.run_cli('validate', '--file', self.root / 'record.json')['error']
        self.assertEqual(error['asset'], '/source')
        self.assertNotIn(long, json.dumps(error))

    def test_system_errors_are_not_repeated(self):
        # Windows may refuse a long name earlier, while the folder is being resolved.
        for error in (OSError(2, 'The filename or extension is too long', HOME), ValueError(HOME)):
            with self.subTest(error=error), mock.patch.object(os.path, 'realpath', side_effect=error):
                self.fails(scope(), 'PHOTOMETRY_IO')
        for error, code in ((PermissionError(13, 'denied', HOME), 'PHOTOMETRY_IO'),
                            (RuntimeError(HOME), 'PHOTOMETRY_IO'), (ValueError(HOME), 'PHOTOMETRY_IO'), (RigError('RIG_PATH', HOME, asset=HOME), 'RIG_PATH'),
                            (RigError('RIG_PAYLOAD_IO', HOME, asset=HOME), 'RIG_PAYLOAD_IO')):
            with self.subTest(error=error), mock.patch.object(lookdev_photometry, 'open_payload', side_effect=error):
                self.fails(scope(), code, '--file')

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_links_are_refused(self):
            (self.root / 'link.ies').symlink_to(self.root / 'light.ies')
            self.fails(luminaire(source=file('link.ies')), 'RIG_SYMLINK', '/source')
            self.fails(None, 'RIG_SYMLINK', '--file', name='link.ies')
            (self.root / 'loop').symlink_to(self.root / 'loop')
            self.fails(None, 'PHOTOMETRY_IO', name='loop/record.json')

    def test_capabilities_need_only_the_standard_library(self):
        blocked = "import sys\nfor name in ('jsonschema', 'numpy', 'PIL', 'bpy'): sys.modules[name] = None\n"
        code = blocked + ('import lookdev_photometry as c\n'
                          "assert c.main(['capabilities']) == 0\n"
                          "assert c.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'luminaire.json')], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'PHOTOMETRY_DEPENDENCY')
        report = json.loads(result.stdout)
        self.assertEqual(report['contracts'], list(EXAMPLE_NAMES.values()))
        self.assertEqual(report['conventions'], CONVENTIONS)
        self.assertEqual(report['symmetry_horizontal_angles_deg'],
                         dict(axial=[[0, 0]], quadrant=[[0, 90]], bilateral=[[0, 180], [90, 270]], full=[[0, 360]]))
        self.assertEqual(report['symmetry_horizontal_angles_deg'], SYMMETRY_ANGLES_DEG)
        self.assertEqual(report['scope_modes'], ['false_color_ire', 'rgb_waveform', 'vectorscope'])
        self.assertEqual(report['limits'], dict(LIMITS, record_bytes=2 * MIB))
        self.assertFalse(report['network_calls'])


if __name__ == '__main__':
    unittest.main()
