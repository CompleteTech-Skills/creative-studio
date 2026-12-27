"""Photometry request validation and read-only command boundary."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from lookdev_photometry_contracts import validate, schemas
from rig_errors import RigError

IES = dict(schema_version=1, kind='ies-luminaire-spec', standard='LM-63-2002',
           candela_multiplier=1, luminous_flux_lumens=0, tilt_policy='none', symmetry='full')
SPD = dict(schema_version=1, kind='spectral-illuminant-spec', wavelength_start_nm=380,
           wavelength_end_nm=780, d_lambda_nm=100, weights=[0, 1, 1, 1, 0],
           observer='CIE_1931_2DEG', color_space='ACEScg')
SCOPE = dict(schema_version=1, kind='exposure-scope-config', scope='rgb_waveform',
             ev100=0, iso=100, f_stop=2.8, shutter_seconds=0.01,
             clipping_min=0, clipping_max=1)

class PhotometryTests(unittest.TestCase):
    def test_valid_and_schema(self):
        from jsonschema import Draft202012Validator
        for value in (IES, SPD, SCOPE):
            schema = schemas()[value['kind']]
            Draft202012Validator.check_schema(schema)
            Draft202012Validator(schema).validate(value)
            validate(value)

    def test_invalid(self):
        cases = [(IES, 'standard', 'LM-63-1986'), (IES, 'symmetry', 'unknown'),
                 (IES, 'candela_multiplier', -1), (IES, 'luminous_flux_lumens', -1),
                 (SPD, 'wavelength_start_nm', 379), (SPD, 'wavelength_end_nm', 781),
                 (SPD, 'd_lambda_nm', 0), (SPD, 'd_lambda_nm', 30),
                 (SPD, 'weights', [1, 1, 1, 1]), (SPD, 'weights', [1, -1, 1, 1, 1]),
                 (SPD, 'observer', 'unknown'), (SPD, 'color_space', 'unknown'),
                 (SCOPE, 'scope', 'unknown'), (SCOPE, 'ev100', float('nan')),
                 (SCOPE, 'ev100', float('inf')), (SCOPE, 'iso', 0),
                 (SCOPE, 'f_stop', -1), (SCOPE, 'shutter_seconds', 0),
                 (SCOPE, 'clipping_min', 1), (IES, 'schema_version', True)]
        for original, key, val in cases:
            with self.subTest(key=key, val=val):
                value = copy.deepcopy(original); value[key] = val
                with self.assertRaises(RigError): validate(value)
        for original in (IES, SPD, SCOPE):
            for change in ('missing', 'extra'):
                value = copy.deepcopy(original)
                if change == 'missing': del value[next(k for k in value if k not in ('kind', 'schema_version'))]
                else: value['extra'] = 1
                with self.assertRaises(RigError): validate(value)

    def test_large_integer_step_reports_grid_error(self):
        with self.assertRaises(RigError) as error:
            validate(dict(SPD, d_lambda_nm=10**5000))
        self.assertEqual(error.exception.report['code'], 'PHOTOMETRY_GRID')

    def test_schema_version_agrees_with_cli(self):
        from jsonschema import Draft202012Validator
        script = str(ROOT / 'scripts' / 'lookdev_photometry.py')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'request.json'
            for original in (IES, SPD, SCOPE):
                for version, accepted in ((1, True), (1.0, True), (True, False), (1.1, False)):
                    with self.subTest(kind=original['kind'], version=version):
                        request = dict(original, schema_version=version)
                        self.assertEqual(Draft202012Validator(schemas()[original['kind']]).is_valid(request), accepted)
                        path.write_text(json.dumps(request), encoding='utf-8')
                        proc = subprocess.run([sys.executable, '-S', script, 'validate', '--file', str(path)],
                                              capture_output=True, text=True)
                        self.assertEqual(proc.returncode == 0, accepted, proc.stderr)

    def test_cli_preserves_decimal_boundaries(self):
        script = str(ROOT / 'scripts' / 'lookdev_photometry.py')
        cases = [
            (SPD, 'd_lambda_nm', '100.000000000000001', False),
            (SPD, 'd_lambda_nm', '100.000000000000000', True),
            (SPD, 'd_lambda_nm', '100.' + '0' * 700, True),
            (SPD, 'wavelength_start_nm', '379.999999999999999', False),
            (SPD, 'wavelength_end_nm', '780.000000000000001', False),
            (IES, 'candela_multiplier', '-1e-400', False),
            (SCOPE, 'clipping_min', '0.999999999999999999', True),
            (SPD, 'd_lambda_nm', '1e-999999999', False),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'request.json'
            for original, field, number, accepted in cases:
                with self.subTest(field=field, number=number):
                    request = dict(original, **{field: 'NUMBER'})
                    payload = json.dumps(request).replace('"NUMBER"', number)
                    path.write_text(payload, encoding='utf-8')
                    proc = subprocess.run([sys.executable, '-S', script, 'validate', '--file', str(path)],
                                          env=dict(os.environ, PYTHONINTMAXSTRDIGITS='640'),
                                          capture_output=True, text=True, timeout=10)
                    self.assertEqual(proc.returncode == 0, accepted, proc.stderr)

    def test_cli_without_site_packages(self):
        script = str(ROOT / 'scripts' / 'lookdev_photometry.py')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'request.json'
            path.write_text(json.dumps(SPD), encoding='utf-8')
            before = path.read_bytes()
            for args in (['capabilities'], ['validate', '--file', str(path)]):
                proc = subprocess.run([sys.executable, '-S', script, *args], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                json.loads(proc.stdout)
            self.assertEqual(before, path.read_bytes())
            path.write_text('{"bad": NaN}', encoding='utf-8')
            proc = subprocess.run([sys.executable, '-S', script, 'validate', '--file', str(path)], capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            path.write_bytes(b' ' * (1024 * 1024 + 1))
            proc = subprocess.run([sys.executable, '-S', script, 'validate', '--file', str(path)], capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)

    def test_cli_rejects_unrepresentable_decimal_exponents(self):
        from lookdev_photometry import parse_decimal
        script = str(ROOT / 'scripts' / 'lookdev_photometry.py')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'request.json'
            for number in ('1e99999999999999999999', '1e-99999999999999999999'):
                with self.subTest(number=number):
                    with self.assertRaises(RigError) as error:
                        parse_decimal(number)
                    self.assertEqual(error.exception.report['code'], 'PHOTOMETRY_LIMIT')
                    payload = json.dumps(dict(IES, candela_multiplier='NUMBER')).replace('"NUMBER"', number)
                    path.write_text(payload, encoding='utf-8')
                    proc = subprocess.run([sys.executable, '-S', script, 'validate', '--file', str(path)],
                                          capture_output=True, text=True, timeout=10)
                    self.assertNotEqual(proc.returncode, 0)
                    response = json.loads(proc.stderr)
                    self.assertIs(response['valid'], False)
                    self.assertIn('supported precision', response['error'])

if __name__ == '__main__': unittest.main()
