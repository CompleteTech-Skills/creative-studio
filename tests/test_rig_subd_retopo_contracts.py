import copy
from decimal import Decimal
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig_errors import RigError
import subd_retopo_contracts as contracts


def cage():
    return dict(schema_version=1, kind='subd-surface-spec', level=1,
                vertex_creases=[dict(vertex=0, weight=1.0)],
                edge_creases=[dict(vertices=[0, 1], weight=0.5)],
                uv_boundary='edge_and_corner', max_output_polygons=100000)


def displacement():
    return dict(schema_version=1, kind='multires-displacement-spec', base_cage_ref='meshes/base.obj',
                sculpt_ref='meshes/sculpt.obj', space='object', encoding='float32_exr', scale=0.2)


class ContractTests(unittest.TestCase):
    def test_number_fields_accept_only_json_numbers(self):
        class FloatSubclass(float):
            pass

        for value in (0, 0.5, FloatSubclass(0.5)):
            contracts.validate_contract(dict(displacement(), scale=value))
            for field in ('vertex_creases', 'edge_creases'):
                request = cage()
                request[field][0]['weight'] = value
                contracts.validate_contract(request)
        for value in (Decimal('Infinity'), Decimal('0.5'), True):
            with self.subTest(field='scale', value=value), self.assertRaises(RigError):
                contracts.validate_contract(dict(displacement(), scale=value))
            for field in ('vertex_creases', 'edge_creases'):
                request = cage()
                request[field][0]['weight'] = value
                with self.subTest(field=field, value=value), self.assertRaises(RigError):
                    contracts.validate_contract(request)

    def test_valid_endpoints_and_displacement(self):
        for level in (1, 5):
            contracts.validate_contract(dict(cage(), level=level))
        contracts.validate_contract(displacement())
        contracts.validate_contract(dict(displacement(), space='tangent', encoding='uint16_png', scale=-1))

    def test_invalid_surface(self):
        variants = [dict(cage(), level=x) for x in (0, 6, True, 1.0)]
        variants += [dict(cage(), max_output_polygons=x) for x in (-1, 0, 10000001, None, True)]
        variants += [dict(cage(), uv_boundary='smooth'), dict(cage(), vertex_creases=[dict(vertex=0, weight=1.1)]),
                     dict(cage(), edge_creases=[dict(vertices=[0, 1], weight=-.1)]),
                     dict(cage(), edge_creases=[dict(vertices=[0, 1], weight=1), dict(vertices=[1, 0], weight=0)]),
                     dict(cage(), edge_creases=[dict(vertices=[1, 1], weight=1)]),
                     dict(cage(), vertex_creases=[dict(vertex=0, weight=0), dict(vertex=0, weight=1)])]
        for value in variants:
            with self.subTest(value=value), self.assertRaises(RigError):
                contracts.validate_contract(value)

    def test_invalid_displacement(self):
        for field, values in {'base_cage_ref': ['', '../a', '/tmp/a', 'C:/a'], 'sculpt_ref': ['', 'a\\b'],
                              'space': ['world'], 'encoding': ['jpeg', 'float16_exr'],
                              'scale': [math.nan, math.inf, -math.inf, True]}.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(RigError):
                    contracts.validate_contract(dict(displacement(), **{field: value}))

    def test_reserved_windows_reference_components(self):
        for field in ('base_cage_ref', 'sculpt_ref'):
            for name in ('meshes/COM¹.obj', 'LPT²'):
                with self.subTest(field=field, name=name), self.assertRaises(RigError):
                    contracts.validate_contract(dict(displacement(), **{field: name}))

    def test_cli_exact_crease_weight_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spec.json'
            for field in ('vertex_creases', 'edge_creases'):
                for token, expected in (('1.00000000000000001', 2), ('-1e-400', 2),
                                        ('0.0', 0), ('1.0', 0)):
                    value = cage()
                    value[field][0]['weight'] = 'WEIGHT_TOKEN'
                    path.write_text(json.dumps(value).replace('"WEIGHT_TOKEN"', token), encoding='utf-8')
                    result = subprocess.run([sys.executable, str(ROOT / 'scripts/subd_retopo.py'),
                                             'validate', '--file', str(path)],
                                            capture_output=True, text=True, timeout=20)
                    with self.subTest(field=field, token=token):
                        self.assertEqual(result.returncode, expected, result.stderr)

    def test_schema_copy_and_lazy_import(self):
        from jsonschema import Draft202012Validator
        schemas = contracts.schemas()
        for schema in schemas.values():
            Draft202012Validator.check_schema(schema)
        for request in (cage(), displacement()):
            name = request['kind'] + '.schema.json'
            Draft202012Validator(schemas[name]).validate(request)
            schemas[name]['oneOf'].clear()
            Draft202012Validator(contracts.schemas()[name]).validate(request)
        proc = subprocess.run([sys.executable, '-c', "import sys; sys.path.insert(0, 'scripts'); import subd_retopo_contracts; print('jsonschema' in sys.modules)"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(proc.stdout.strip(), 'False')

    def test_cli(self):
        def run(*args):
            return subprocess.run([sys.executable, str(ROOT / 'scripts/subd_retopo.py'), *args], capture_output=True, text=True, timeout=20)
        result = run('capabilities')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('subd-surface-spec', json.loads(result.stdout)['contracts'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spec.json'
            for value, expected in ((cage(), 0), (displacement(), 0), (dict(cage(), level=6), 2)):
                path.write_text(json.dumps(value), encoding='utf-8')
                result = run('validate', '--file', str(path))
                self.assertEqual(result.returncode, expected, result.stderr)
            payload = json.dumps(cage()).encode('utf-8')
            limit = contracts.LEGACY_LIMITS['record_bytes']
            path.write_bytes(payload.ljust(limit))
            result = run('validate', '--file', str(path))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(json.loads(result.stdout)['references_verified'])
            path.write_bytes(payload.ljust(limit + 1))
            self.assertEqual(run('validate', '--file', str(path)).returncode, 2)
            path.write_text('{"kind": "x", "kind": "y"}', encoding='utf-8')
            self.assertEqual(run('validate', '--file', str(path)).returncode, 2)

    def test_legacy_requests_cannot_stand_in_for_file_bound_records(self):
        self.assertEqual(contracts.file_references(cage()), [])
        self.assertEqual(contracts.file_references(displacement()), [])
        for value in (dict(cage(), cage={}), dict(displacement(), base_cage={})):
            with self.assertRaises(RigError):
                contracts.validate_contract(value)


if __name__ == '__main__':
    unittest.main()
