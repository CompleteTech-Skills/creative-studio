"""Photometry request validation and read-only command boundary."""
import copy
import json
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

if __name__ == '__main__': unittest.main()
