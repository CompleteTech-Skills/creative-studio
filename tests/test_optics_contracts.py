import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from optics_contracts import schemas, validate, validate_glass_catalog, validate_prescription


CATALOG = {
    'schema_version': 1,
    'kind': 'optical-glass-catalog',
    'glasses': [{
        'name': 'Synthetic-Crown',
        'sellmeier': {'B1': 1.0, 'B2': 0.2, 'B3': 0.1,
                      'C1': 0.01, 'C2': 0.02, 'C3': 100.0},
        'n_d': 1.52,
        'V_d': 60.0,
    }],
}

PRESCRIPTION = {
    'schema_version': 1,
    'kind': 'optical-prescription-spec',
    'surfaces': [
        {'type': 'sphere', 'radius_of_curvature_m': 0.05,
         'thickness_m': 0.004, 'clear_aperture_radius_m': 0.025,
         'medium': 'Synthetic-Crown'},
        {'type': 'flat_stop', 'radius_of_curvature_m': 'inf',
         'thickness_m': 0.0, 'clear_aperture_radius_m': 0.01,
         'medium': 'air'},
    ],
    'field_angles_deg': [0.0, 5.0],
    'spectral_lines_nm': {'C': 656.3, 'd': 587.6, 'F': 486.1},
}


class OpticsContractsTest(unittest.TestCase):
    def invalid(self, operation, *args):
        with self.assertRaises(ValueError):
            operation(*args)

    def test_synthetic_records_and_schema_shape(self):
        validate_glass_catalog(copy.deepcopy(CATALOG))
        validate_prescription(copy.deepcopy(PRESCRIPTION), CATALOG)
        self.assertIsNotNone(validate(copy.deepcopy(CATALOG)))
        self.assertEqual(validate(copy.deepcopy(PRESCRIPTION), CATALOG)['kind'], 'optical-prescription-spec')
        declared = schemas()
        self.assertEqual(set(declared), {'optical-glass-catalog', 'optical-prescription-spec'})
        for kind, schema in declared.items():
            self.assertEqual(schema['$schema'], 'https://json-schema.org/draft/2020-12/schema')
            self.assertTrue(Draft202012Validator.check_schema(schema) is None)
            self.assertTrue(Draft202012Validator(schema).is_valid(CATALOG if kind.endswith('catalog') else PRESCRIPTION))
        prescription_schema = declared['optical-prescription-spec']
        surface = prescription_schema['properties']['surfaces']['items']['properties']
        for field in ('radius_of_curvature_m', 'thickness_m', 'clear_aperture_radius_m'):
            self.assertIn('_m', field)
            self.assertIn(field, surface)
        self.assertIn('field_angles_deg', prescription_schema['properties'])
        self.assertIn('spectral_lines_nm', prescription_schema['properties'])

    def test_catalog_rejects_duplicate_names_and_nonfinite_coefficients(self):
        duplicate = copy.deepcopy(CATALOG)
        duplicate['glasses'].append(copy.deepcopy(duplicate['glasses'][0]))
        self.invalid(validate_glass_catalog, duplicate)
        for value in (math.inf, -math.inf, math.nan):
            malformed = copy.deepcopy(CATALOG)
            malformed['glasses'][0]['sellmeier']['B2'] = value
            with self.subTest(value=value):
                self.invalid(validate_glass_catalog, malformed)

    def test_prescription_surface_contracts(self):
        validate_prescription(copy.deepcopy(PRESCRIPTION), CATALOG)
        for changes in (
            {'thickness_m': -0.001},
            {'medium': 'missing-glass'},
            {'radius_of_curvature_m': 0.0},
            {'clear_aperture_radius_m': 0.0500001},
            {'radius_of_curvature_m': math.inf},
            {'radius_of_curvature_m': 'infinity'},
        ):
            malformed = copy.deepcopy(PRESCRIPTION)
            malformed['surfaces'][0].update(changes)
            with self.subTest(changes=changes):
                self.invalid(validate_prescription, malformed, CATALOG)
        equal_aperture = copy.deepcopy(PRESCRIPTION)
        equal_aperture['surfaces'][0]['clear_aperture_radius_m'] = 0.05
        validate_prescription(equal_aperture, CATALOG)
        # The planar sentinel is a string token; JSON numeric non-finites are invalid.
        for bad_planar in (math.inf, -math.inf, math.nan, 'Infinity'):
            malformed = copy.deepcopy(PRESCRIPTION)
            malformed['surfaces'][1]['radius_of_curvature_m'] = bad_planar
            with self.subTest(bad_planar=bad_planar):
                self.invalid(validate_prescription, malformed, CATALOG)

    def test_cli_capabilities_and_validation_errors(self):
        cli = str(ROOT / 'scripts' / 'optics.py')
        capabilities = subprocess.run([sys.executable, '-S', cli, 'capabilities'],
                                      capture_output=True, text=True)
        self.assertEqual(capabilities.returncode, 0, capabilities.stderr)
        self.assertEqual(set(json.loads(capabilities.stdout)['kinds']), set(schemas()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spec.json'
            catalog_path = Path(directory) / 'catalog.json'
            catalog_path.write_text(json.dumps(CATALOG), encoding='utf-8')
            for request, expected in ((CATALOG, 0), (PRESCRIPTION, 0)):
                path.write_text(json.dumps(request), encoding='utf-8')
                args = [sys.executable, '-S', cli, 'validate', '--file', str(path)]
                if request is PRESCRIPTION:
                    args.extend(['--catalog', str(catalog_path)])
                result = subprocess.run(args, capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)
            for request in (
                dict(CATALOG, glasses=CATALOG['glasses'] * 2),
                dict(PRESCRIPTION, surfaces=[dict(PRESCRIPTION['surfaces'][0], medium='not-listed')]),
                dict(PRESCRIPTION, surfaces=[dict(PRESCRIPTION['surfaces'][0], thickness_m=-1)]),
                dict(PRESCRIPTION, surfaces=[dict(PRESCRIPTION['surfaces'][1], radius_of_curvature_m=math.inf)]),
            ):
                path.write_text(json.dumps(request), encoding='utf-8')
                args = [sys.executable, '-S', cli, 'validate', '--file', str(path)]
                if request is PRESCRIPTION:
                    args.extend(['--catalog', str(catalog_path)])
                result = subprocess.run(args, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0, request)


if __name__ == '__main__':
    unittest.main()
