import copy
import json
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from vfx_volumetrics_contracts import DEFAULT_LIMITS, schemas, validate_contract

CLOUD = dict(schema_version=1, kind='volume-cloud-field', dimensions=[2, 2, 2], seed=4,
             density_scale=1.0, absorption=0.5, anisotropy=0.95, scattering_albedo=1.0,
             noise='worley')
SPLASH = dict(schema_version=1, kind='particle-splash-cache', iso_level=0.5,
              velocity_export='per-particle', frames=[dict(frame=1, points=[[0, 0, 0]],
              radii=[0.2], velocities=[[1, 0, 0]]), dict(frame=2, points=[], radii=[], velocities=[])])

class Contracts(unittest.TestCase):
    def test_valid_and_schema(self):
        from jsonschema import Draft202012Validator
        for value in (CLOUD, SPLASH):
            Draft202012Validator.check_schema(schemas()[value['kind'] + '.schema.json'])
            self.assertEqual(validate_contract(copy.deepcopy(value)), value)

    def test_cloud_bounds(self):
        for field, value in [('dimensions', [10**100, 10**100, 10**100]),
                             ('anisotropy', 0.951), ('anisotropy', -0.951),
                             ('scattering_albedo', -0.01), ('scattering_albedo', 1.01),
                             ('density_scale', float('nan')), ('absorption', float('inf'))]:
            invalid = dict(CLOUD, **{field: value})
            with self.subTest(field=field, value=value), self.assertRaises(RigError):
                validate_contract(invalid)
        for boundary in (-0.95, 0.95):
            validate_contract(dict(CLOUD, anisotropy=boundary))

    def test_particles(self):
        for field, value in [('radii', [0]), ('radii', [-1]), ('velocities', []), ('points', [])]:
            invalid = copy.deepcopy(SPLASH)
            invalid['frames'][0][field] = value
            with self.subTest(field=field), self.assertRaises(RigError):
                validate_contract(invalid)
        invalid = copy.deepcopy(SPLASH)
        invalid['frames'] = [dict(frame=i, points=[[0, 0, 0]] * 2, radii=[1, 1],
                                  velocities=[[0, 0, 0]] * 2) for i in range(3)]
        from unittest.mock import patch
        with patch.dict(DEFAULT_LIMITS, particles=5), self.assertRaises(RigError):
            validate_contract(invalid)

    def test_api_rejects_non_json_numbers(self):
        for number in (Decimal('Infinity'), Decimal('1.5'), Fraction(3, 2), True):
            cloud = dict(CLOUD, density_scale=number)
            splash = copy.deepcopy(SPLASH)
            splash['frames'][0]['points'][0][0] = number
            for record in (cloud, splash):
                with self.subTest(number=number, kind=record['kind']), self.assertRaises(RigError):
                    validate_contract(record)

    def test_cli(self):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'vfx_volumetrics.py'
        result = subprocess.run([sys.executable, str(script), 'capabilities'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(CLOUD['kind'], json.loads(result.stdout)['contracts'])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'spec.json'
            path.write_text(json.dumps(SPLASH), encoding='utf-8')
            result = subprocess.run([sys.executable, str(script), 'validate', '--file', str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)['ok'])
            path.write_bytes(b' ' * (DEFAULT_LIMITS['input_bytes'] + 1))
            result = subprocess.run([sys.executable, str(script), 'validate', '--file', str(path)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)

if __name__ == '__main__':
    unittest.main()
