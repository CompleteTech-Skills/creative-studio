import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import camera3d_stereo_contracts as contracts

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'scripts' / 'camera3d_stereo.py'


def rig(**changes):
    value = dict(schema_version=1, kind='stereo-camera-rig', ipd_m=0.063,
                 convergence_distance_m=2, projection_mode='off_axis',
                 comfort_max_disparity_deg=1, near_clip_m=0.1, far_clip_m=100)
    value.update(changes)
    return value


def pano(**changes):
    value = dict(schema_version=1, kind='pano360-spec', layout='equirectangular_2_1',
                 width=200, height=100, horizon_level_stabilization=True)
    value.update(changes)
    return value


class StereoContractsTests(unittest.TestCase):
    def test_load_requires_valid_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rig.json'
            for field in ('ipd_m', 'comfort_max_disparity_deg', 'near_clip_m',
                          'far_clip_m', 'convergence_distance_m'):
                ordered = field in ('far_clip_m', 'convergence_distance_m')
                invalid = '1.00000000000000001' if ordered else '1e-400'
                valid = '1.0000000000000002' if ordered else '5e-324'
                template = json.dumps(rig(near_clip_m=1) | {field: 'token'})
                with self.subTest(field=field):
                    path.write_text(template.replace('"token"', invalid), encoding='utf-8')
                    with self.assertRaises(ValueError):
                        contracts.load(path)

                    path.write_text(template.replace('"token"', valid), encoding='utf-8')
                    loaded = contracts.load(path)
                    self.assertIs(type(loaded[field]), float)
                    self.assertGreater(loaded[field], 1 if ordered else 0)
                    path.write_text(json.dumps(loaded), encoding='utf-8')
                    self.assertEqual(contracts.load(path), loaded)

    def test_unrepresentable_decimal_is_a_validation_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spec.json'
            for exponent in ('99999999999999999999', '-99999999999999999999'):
                with self.subTest(exponent=exponent):
                    payload = json.dumps(rig()).replace('0.063', '1e' + exponent)
                    path.write_text(payload, encoding='utf-8')
                    with self.assertRaises(ValueError):
                        contracts.load(path)
                    result = subprocess.run([sys.executable, '-S', str(CLI), 'validate',
                                             '--file', str(path)], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1)
                    self.assertIn('Validation failed:', result.stderr)
                    self.assertNotIn('Traceback', result.stderr)

    def test_valid_rigs_and_rejections(self):
        for mode in ('off_axis', 'parallel'):
            contracts.validate(rig(projection_mode=mode))
        for change in (dict(ipd_m=0), dict(ipd_m=-1), dict(near_clip_m=2),
                       dict(far_clip_m=0.1), dict(convergence_distance_m=0.1),
                       dict(comfort_max_disparity_deg=0), dict(comfort_max_disparity_deg=181),
                       dict(projection_mode='toe_in'), dict(ipd_m=True), dict(extra=1),
                       dict(schema_version=2)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                contracts.validate(rig(**change))

    def test_layouts_and_budgets(self):
        for layout, width, height in [('equirectangular_2_1', 200, 100), ('cubemap_6', 100, 100),
                                      ('vr180_sbs', 100, 100), ('stereo_sbs', 200, 100),
                                      ('stereo_tb', 200, 100), ('anaglyph', 200, 100)]:
            contracts.validate(pano(layout=layout, width=width, height=height))
        contracts.validate(pano(layout='stereo_sbs', width=16384, height=8192))
        for change in (dict(width=201), dict(layout='cubemap_6', width=100, height=99),
                       dict(layout='stereo_sbs', width=100, height=100),
                       dict(layout='vr180_sbs', width=200, height=100),
                       dict(layout='cubemap_6', width=8192, height=8192),
                       dict(layout='vr180_sbs', width=16384, height=16384),
                       dict(width=0), dict(height=True), dict(layout='unknown')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                contracts.validate(pano(**change))

    if os.name == 'posix':
        def test_cli_local_request_filename(self):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'shot:01.json'
                for request in (rig(), pano()):
                    with self.subTest(kind=request['kind']):
                        path.write_text(json.dumps(request), encoding='utf-8')
                        result = subprocess.run([sys.executable, '-S', str(CLI), 'validate', '--file', str(path)],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(json.loads(result.stdout),
                                         dict(valid=True, kind=request['kind'], schema_version=1))

    def test_cli_malformed_requests_keep_standalone_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spec.json'
            for request, field in ((pano(), 'width'), (rig(), 'ipd_m')):
                kind = request['kind']
                missing = request.copy()
                del missing[field]
                no_kind = request.copy()
                del no_kind['kind']
                cases = (
                    (missing, f'Stereo schema: {kind} lacks required field {field}'),
                    (dict(request, unexpected=0.5), f'Stereo schema: {kind} has an unsupported field'),
                    (no_kind, 'Unknown stereo contract kind'),
                )
                for value, message in cases:
                    path.write_text(json.dumps(value), encoding='utf-8')
                    for flags in ([], ['-S']):
                        with self.subTest(kind=kind, error=message, flags=flags):
                            result = subprocess.run([sys.executable, *flags, str(CLI), 'validate',
                                                     '--file', str(path)], capture_output=True, text=True)
                            self.assertEqual(result.returncode, 1, result.stderr)
                            self.assertEqual(result.stdout, '')
                            self.assertEqual(result.stderr.strip(), 'Validation failed: ' + message)

    def test_cli_exact_decimal_validation(self):
        cases = [
            (pano(), '"width": 200', '"width": 200.000000000000001', False),
            (pano(), '"height": 100', '"height": 99.999999999999999', False),
            (rig(), '"schema_version": 1', '"schema_version": 1.00000000000000001', False),
            (rig(), '"schema_version": 1', '"schema_version": 1.0', True),
            (rig(), '"ipd_m": 0.063', '"ipd_m": 1e-400', False),
            (rig(ipd_m=1000000000), '"ipd_m": 1000000000',
             '"ipd_m": 999999999.999999999', True),
            (rig(comfort_max_disparity_deg=180), '"comfort_max_disparity_deg": 180',
             '"comfort_max_disparity_deg": 180.000000000000001', False),
            (rig(ipd_m=1000000000), '"ipd_m": 1000000000',
             '"ipd_m": 1000000000.000000001', False),
            (rig(near_clip_m=1, far_clip_m=1), '"far_clip_m": 1',
             '"far_clip_m": 1.00000000000000001', False),
            (rig(near_clip_m=1, convergence_distance_m=1), '"convergence_distance_m": 1',
             '"convergence_distance_m": 0.99999999999999999', False),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spec.json'
            for value, old, new, valid in cases:
                with self.subTest(token=new):
                    payload = json.dumps(value)
                    self.assertIn(old, payload)
                    path.write_text(payload.replace(old, new), encoding='utf-8')
                    result = subprocess.run([sys.executable, '-S', str(CLI), 'validate',
                                             '--file', str(path)], capture_output=True, text=True)
                    self.assertEqual(result.returncode == 0, valid, result.stderr)

    def test_cli_decimal_errors_name_the_field(self):
        cases = ((pano(width=200.5), 'Stereo schema: width must be an integer'),
                 (rig(ipd_m=1000000000.5), 'Stereo schema: ipd_m violates maximum'),
                 (rig(ipd_m=-0.5), 'Stereo schema: ipd_m violates exclusiveMinimum'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spec.json'
            for value, message in cases:
                with self.subTest(message=message):
                    path.write_text(json.dumps(value), encoding='utf-8')
                    result = subprocess.run([sys.executable, '-S', str(CLI), 'validate',
                                             '--file', str(path)], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(result.stdout, '')
                    self.assertEqual(result.stderr.strip(), 'Validation failed: ' + message)

    def test_cli_overflow_keeps_standalone_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spec.json'
            cases = ((rig(ipd_m='token'), '1e309'), (pano(width='token'), '-1e309'),
                     (dict(rig(), unexpected=['token']), '1e309'))
            for request, token in cases:
                with self.subTest(kind=request['kind'], token=token):
                    path.write_text(json.dumps(request).replace('"token"', token), encoding='utf-8')
                    result = subprocess.run([sys.executable, '-S', str(CLI), 'validate',
                                             '--file', str(path)], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(result.stdout, '')
                    self.assertEqual(result.stderr.strip(), 'Validation failed: Numbers must be finite.')

    def test_schemas_and_cli_without_site_packages(self):
        schemas = contracts.schemas()
        self.assertEqual(set(schemas), {'stereo-camera-rig.schema.json', 'pano360-spec.schema.json'})
        self.assertEqual(set(schemas['stereo-camera-rig.schema.json']['required']), set(rig()))
        self.assertEqual(set(schemas['pano360-spec.schema.json']['required']), set(pano()))
        for schema in schemas.values():
            self.assertEqual(schema['$schema'], 'https://json-schema.org/draft/2020-12/schema')
            self.assertFalse(schema['additionalProperties'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spec.json'
            path.write_text(json.dumps(rig()), encoding='utf-8')
            def cli(*args):
                return subprocess.run([sys.executable, '-S', str(CLI), *args], capture_output=True, text=True)
            result = cli('capabilities')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('validation', result.stdout)
            self.assertEqual(cli('validate', '--file', str(path)).returncode, 0)
            path.write_text(json.dumps(rig(ipd_m=0)), encoding='utf-8')
            self.assertNotEqual(cli('validate', '--file', str(path)).returncode, 0)
            path.write_text('{"kind":"pano360-spec","kind":"pano360-spec"}', encoding='utf-8')
            self.assertNotEqual(cli('validate', '--file', str(path)).returncode, 0)
            path.write_bytes(b' ' * (contracts.MAX_BYTES + 1))
            self.assertNotEqual(cli('validate', '--file', str(path)).returncode, 0)


if __name__ == '__main__':
    unittest.main()
