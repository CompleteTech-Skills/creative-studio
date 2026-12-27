import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from terrain_hydrology_contracts import validate, schemas

EROSION = dict(schema_version=1, kind='terrain-erosion-spec', grid_width=2,
               grid_height=2048, droplet_count=100, inertia=.1,
               sediment_capacity=1, erode_speed=.2, deposit_speed=.3,
               evaporation=.1, talus_angle_deg=45, seed=0)
WATERSHED = dict(schema_version=1, kind='hydrology-watershed-spec', grid_width=2,
                 grid_height=2, pit_fill_tolerance=0, min_stream_accumulation=1,
                 export_strahler_order=True)
BIOME = dict(schema_version=1, kind='biome-splat-profile', rules=[dict(
    elevation=[0, 1], slope=[0, 90], aspect=[0, 360], moisture=[0, 1],
    weights={'rock': .25, 'forest': .75})])


class ContractsTest(unittest.TestCase):
    def invalid(self, value):
        with self.assertRaises(ValueError):
            validate(value)

    def test_valid_and_schemas(self):
        for request in (EROSION, WATERSHED, BIOME):
            validate(copy.deepcopy(request))
        self.assertEqual(len(schemas()), 3)
        validate(dict(EROSION, grid_width=2048, grid_height=2048, droplet_count=10000000))

    def test_integer_schema_and_runtime_agree(self):
        for fixture, fields in ((EROSION, ('schema_version', 'grid_width', 'grid_height',
                                          'droplet_count', 'seed')),
                                (WATERSHED, ('schema_version', 'grid_width', 'grid_height',
                                             'min_stream_accumulation')),
                                (BIOME, ('schema_version',))):
            schema = schemas()[fixture['kind']]
            for field in fields:
                for value in (float(fixture[field]), True, 1.5):
                    request = dict(fixture, **{field: value})
                    with self.subTest(kind=fixture['kind'], field=field, value=value):
                        valid = Draft202012Validator(schema).is_valid(request)
                        if valid:
                            self.assertIs(validate(request), request)
                        else:
                            self.invalid(request)
                for value in (float('inf'), float('-inf'), float('nan')):
                    with self.subTest(kind=fixture['kind'], field=field, value=value):
                        self.invalid(dict(fixture, **{field: value}))

    def test_cli_accepts_integral_json_numbers(self):
        cli = str(ROOT / 'scripts' / 'terrain_hydrology.py')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'request.json'
            for request in (dict(EROSION, grid_width=2.0),
                            dict(EROSION, schema_version=1.0)):
                path.write_text(json.dumps(request), encoding='utf-8')
                result = subprocess.run([sys.executable, '-S', cli, 'validate', '--file', str(path)],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_bounds(self):
        for field, value in [('grid_width', 1), ('grid_height', 2049),
                             ('droplet_count', -1), ('droplet_count', 10000001),
                             ('inertia', 1.01), ('evaporation', -0.1),
                             ('talus_angle_deg', 0), ('talus_angle_deg', 90),
                             ('seed', True), ('sediment_capacity', float('inf'))]:
            with self.subTest(field=field, value=value):
                self.invalid(dict(EROSION, **{field: value}))
        for field, value in [('pit_fill_tolerance', -1), ('min_stream_accumulation', 0)]:
            self.invalid(dict(WATERSHED, **{field: value}))

    def test_rules(self):
        for field, value in [('slope', [45, 20]), ('slope', [0, 91]),
                             ('aspect', [-1, 20]), ('moisture', [0, 2]),
                             ('elevation', [1, 0]), ('weights', {'rock': .5}),
                             ('weights', {'unknown': 1}), ('weights', {'rock': float('nan')}),
                             ('weights', {'rock': -1, 'forest': 2})]:
            request = copy.deepcopy(BIOME)
            request['rules'][0][field] = value
            with self.subTest(field=field, value=value):
                self.invalid(request)

    def test_cli_without_site_packages(self):
        cli = str(ROOT / 'scripts' / 'terrain_hydrology.py')
        result = subprocess.run([sys.executable, '-S', cli, 'capabilities'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(json.loads(result.stdout)['kinds']), 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'request.json'
            for request in (EROSION, WATERSHED, BIOME, dict(EROSION, talus_angle_deg=90)):
                path.write_text(json.dumps(request), encoding='utf-8')
                result = subprocess.run([sys.executable, '-S', cli, 'validate', '--file', str(path)], capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, request.get('talus_angle_deg') != 90, result.stderr)


if __name__ == '__main__':
    unittest.main()
