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

    def test_integral_float_integers_and_voxel_preflight(self):
        from jsonschema import Draft202012Validator
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'vfx_volumetrics.py'
        splash = copy.deepcopy(SPLASH)
        splash['schema_version'] = 1.0
        splash['frames'][0]['frame'] = 1.0
        splash['frames'][1]['frame'] = 2.0
        records = [
            (dict(CLOUD, schema_version=1.0, seed=4.0, dimensions=[2.0, 2, 2]), True),
            (dict(CLOUD, dimensions=[256.0, 256, 256]), True),
            (dict(CLOUD, dimensions=[256.0, 256, 257]), False),
            (splash, True),
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'spec.json'
            for record, accepted in records:
                with self.subTest(record=record):
                    schema = schemas()[record['kind'] + '.schema.json']
                    self.assertTrue(Draft202012Validator(schema).is_valid(record))
                    if accepted:
                        validate_contract(record)
                    else:
                        with self.assertRaises(RigError):
                            validate_contract(record)
                    path.write_text(json.dumps(record), encoding='utf-8')
                    result = subprocess.run([sys.executable, str(script), 'validate', '--file', str(path)],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode == 0, accepted, result.stderr)

        for number in (True, Decimal('2'), Fraction(2, 1), 2.5, float('inf'), float('nan')):
            for field in ('dimensions', 'schema_version', 'seed', 'frame'):
                record = copy.deepcopy(SPLASH if field == 'frame' else CLOUD)
                if field == 'dimensions':
                    record[field] = [number, 2, 2]
                elif field == 'frame':
                    record['frames'][0][field] = number
                else:
                    record[field] = number
                with self.subTest(field=field, number=number), self.assertRaises(RigError):
                    validate_contract(record)

    def test_cli_physical_precision(self):
        cloud = json.dumps(CLOUD)
        splash = json.dumps(SPLASH)
        self.check_cli_cases([
            (cloud.replace('"scattering_albedo": 1.0', '"scattering_albedo": 0.99999999999999999'), None),
            (cloud.replace('"scattering_albedo": 1.0', '"scattering_albedo": 1.00000000000000001'),
             '/scattering_albedo'),
            (cloud.replace('0.95', '0.95000000000000001'), '/anisotropy'),
            (cloud.replace('0.95', '-0.95000000000000001'), '/anisotropy'),
            (cloud.replace('0.95', '-9.5e-1'), None),
            (cloud.replace('"density_scale": 1.0', '"density_scale": -1e-400'), '/density_scale'),
            (splash.replace('[0.2]', '[1e400]'), '/frames/0/radii/0'),
            (splash.replace('0.5', '1e-400'), None),
            (splash.replace('[0.2]', '[1e-400]'), None),
            (splash.replace('0.5', '1.00000000000000001'), None),
            (splash.replace('[0.2]', '[0.99999999999999999]'), None),
            (splash.replace('[[0, 0, 0]]', '[[0, -0.99999999999999999, 0]]'), None),
            (splash.replace('[[1, 0, 0]]', '[[9007199254740993.0, 0, 0]]'), None),
        ])

    def test_cli_integer_precision(self):
        cloud = json.dumps(CLOUD)
        splash = json.dumps(SPLASH)
        cases = [
            (cloud.replace('"schema_version": 1', '"schema_version": 1.0000000000000001'), '/schema_version'),
            (cloud.replace('[2, 2, 2]', '[0.99999999999999999, 2, 2]'), '/dimensions/0'),
            (cloud.replace('"seed": 4', '"seed": 9007199254740993.0'), '/seed'),
            (splash.replace('"frame": 1', '"frame": 1.0000000000000001'), '/frames/0/frame'),
            (splash.replace('"frame": 1', '"frame": 1e-400'), '/frames/0/frame'),
            (cloud.replace('"seed": 4', '"seed": 9007199254740992.0'), None),
            (cloud.replace('"seed": 4', '"seed": 9007199254740993'), None),
            (splash.replace('"frame": 1', '"frame": 10e-1'), None),
        ]
        self.check_cli_cases(cases)

    def check_cli_cases(self, cases):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'vfx_volumetrics.py'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'spec.json'
            for payload, asset in cases:
                with self.subTest(payload=payload):
                    path.write_text(payload, encoding='utf-8')
                    result = subprocess.run([sys.executable, str(script), 'validate', '--file', str(path)],
                                            capture_output=True, text=True)
                    if asset is None:
                        self.assertEqual(result.returncode, 0, result.stderr)
                    else:
                        self.assertEqual(result.returncode, 2, result.stdout)
                        self.assertEqual(json.loads(result.stderr)['error']['asset'], asset)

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
