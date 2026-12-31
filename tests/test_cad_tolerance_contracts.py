import json
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'scripts' / 'cad_tolerance.py'


def feature(**changes):
    value = {'schema_version': 1, 'kind': 'gdt-feature-spec', 'unit': 'meter', 'id': 'part',
        'feature_control_frame': {
        'characteristic': 'true_position', 'tolerance_zone': 'diametral',
        'tolerance_m': 0.0002, 'material_modifier': 'MMC',
        'datums': ['A', 'B', 'C']},
        'feature_size': {'min_m': 0.009, 'max_m': 0.011}}
    value.update(changes)
    return value


def stack(**changes):
    value = {'schema_version': 1, 'kind': 'tolerance-stackup-spec', 'unit': 'meter', 'id': 'assembly', 'contributors': [
        {'id': 'housing', 'nominal_m': 0.01, 'plus_tol_m': 0.0001,
         'minus_tol_m': 0.0001, 'sign': 1, 'distribution': 'normal'},
        {'id': 'cover', 'nominal_m': 0.004, 'plus_tol_m': 0.00005,
         'minus_tol_m': 0.00005, 'sign': -1, 'distribution': 'uniform'}],
        'target_gap': {'min_m': 0.005, 'max_m': 0.007},
        'cpk_target': 1.33, 'sample_count': 10000}
    value.update(changes)
    return value


class ContractTests(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run([sys.executable, str(CLI), *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True, timeout=20)

    def validate(self, record):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'spec.json'
            path.write_text(json.dumps(record), encoding='utf-8')
            return self.cli('validate', '--file', path)

    def test_cli_capabilities_and_valid_records(self):
        result = self.cli('capabilities')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('gdt-feature-spec', result.stdout)
        self.assertIn('tolerance-stackup-spec', result.stdout)
        for record in (feature(), stack()):
            with self.subTest(record=record):
                result = self.validate(record)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_all_distributions(self):
        for kind in ('normal', 'uniform', 'triangular'):
            record = stack()
            record['contributors'][0]['distribution'] = kind
            with self.subTest(kind=kind):
                self.assertEqual(self.validate(record).returncode, 0)

    def test_datums_and_flatness(self):
        record = feature()
        record['feature_control_frame']['datums'] = ['B', 'A', 'C']
        self.assertEqual(self.validate(record).returncode, 0)
        for datums in (['A', 'A'], ['A', 'B', 'A']):
            bad = feature()
            bad['feature_control_frame']['datums'] = datums
            self.assertNotEqual(self.validate(bad).returncode, 0)
        bad = feature()
        bad['feature_control_frame'].update(characteristic='flatness', datums=['A'])
        self.assertNotEqual(self.validate(bad).returncode, 0)
        cyclic = feature(datum_dependencies=[
            {'datum': 'A', 'references': ['B']}, {'datum': 'B', 'references': ['A']}])
        self.assertNotEqual(self.validate(cyclic).returncode, 0)

    def test_invalid_ranges_combinations_and_tolerances(self):
        bad = feature()
        bad['feature_control_frame']['tolerance_m'] = -0.1
        self.assertNotEqual(self.validate(bad).returncode, 0)
        bad = feature()
        bad['feature_size'] = {'min_m': 0.02, 'max_m': 0.01}
        self.assertNotEqual(self.validate(bad).returncode, 0)
        bad = feature()
        bad['feature_control_frame'].update(characteristic='flatness', material_modifier='MMC')
        self.assertNotEqual(self.validate(bad).returncode, 0)
        bad = stack()
        bad['target_gap'] = {'min_m': 0.02, 'max_m': 0.01}
        self.assertNotEqual(self.validate(bad).returncode, 0)
        bad = stack()
        bad['contributors'][0]['plus_tol_m'] = -0.001
        self.assertNotEqual(self.validate(bad).returncode, 0)
        bad = stack()
        bad['contributors'][0]['nominal_m'] = float('inf')
        self.assertNotEqual(self.validate(bad).returncode, 0)

    def test_sample_count_boundary_and_boolean_rejection(self):
        for count in (1, 100000):
            record = stack(sample_count=count)
            self.assertEqual(self.validate(record).returncode, 0)
        for count in (True, False, 0, -1, 100001):
            record = stack(sample_count=count)
            self.assertNotEqual(self.validate(record).returncode, 0)

    def test_validate_file_rejects_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'spec.json'
            path.write_text('{"schema_version":1,"kind":"tolerance-stackup-spec",'
                            '"unit":"meter","id":"assembly","contributors":[],"target_gap":'
                            '{"min_m":0.005,"max_m":0.007},"cpk_target":1.33,'
                            '"sample_count":100001,"sample_count":10}', encoding='utf-8')
            result = self.cli('validate', '--file', path)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Duplicate JSON key: sample_count', result.stderr)

    def test_validate_file_rejects_oversized_input(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'spec.json'
            path.write_bytes(b' ' * (32 * 1024 * 1024 + 1))
            result = self.cli('validate', '--file', path)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('bound', result.stderr)

    def test_lightweight_import(self):
        code = ("import sys; import cad_tolerance_contracts; import cad_tolerance; "
                "assert not any(n in sys.modules for n in "
                "('numpy','scipy','trimesh','cadquery','OCP'))")
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
