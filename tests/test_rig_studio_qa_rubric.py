import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


def rubric():
    return {'kind': 'studio-qa-rubric', 'schema_version': 1, 'evidence_scope': 'fixture_gate', 'rules': [
        {'id': 'alpha', 'rule': 'transparent_zero_rgb', 'threshold': {'max_pixels': 0}},
        {'id': 'margin', 'rule': 'cell_margin_bleed', 'threshold': {'min_margin_px': 2}},
        {'id': 'loop', 'rule': 'loop_diff_bounds', 'threshold': {'min': 0.01, 'max': 0.2, 'unit': 'ratio'}},
        {'id': 'cores', 'rule': 'core_component_count', 'threshold': {'min': 1, 'max': 1}},
        {'id': 'chroma', 'rule': 'chroma_key_residue', 'threshold': {'max_pixels': 0}},
        {'id': 'clipping', 'rule': 'max_clipped_pct', 'threshold': {'max_pct': 1}},
        {'id': 'mesh', 'rule': 'manifold_watertight', 'threshold': {'required': True}},
        {'id': 'texels', 'rule': 'texel_density', 'threshold': {'min': 128, 'max': 512, 'unit': 'pixels_per_meter'}},
        {'id': 'weights', 'rule': 'bone_weight_norm', 'threshold': {'max_error': 0.001}},
        {'id': 'scale', 'rule': 'aabb_scale_m', 'threshold': {'min': 0.1, 'max': 2, 'unit': 'meters'}},
    ]}


class RubricTests(unittest.TestCase):
    def setUp(self):
        import studio_qa_contracts as contracts
        self.contracts = contracts

    def test_mixed_rules_and_scopes(self):
        from jsonschema import Draft202012Validator
        Draft202012Validator.check_schema(self.contracts.RUBRIC_SCHEMA)
        for scope in ('fixture_gate', 'production_visual_review'):
            data = rubric(); data['evidence_scope'] = scope
            self.contracts.validate_rubric(data)
            self.assertFalse(list(Draft202012Validator(self.contracts.RUBRIC_SCHEMA).iter_errors(data)))

    def test_invalid_documents(self):
        cases = []
        data = rubric(); del data['evidence_scope']; cases.append(data)
        data = rubric(); data['evidence_scope'] = 'approved'; cases.append(data)
        data = rubric(); data['rules'][0]['rule'] = 'unknown'; cases.append(data)
        data = rubric(); data['rules'][1]['id'] = 'alpha'; cases.append(data)
        for index, threshold in [(0, {'max_pixels': -1}), (2, {'min': .8, 'max': .2, 'unit': 'ratio'}),
                                 (2, {'min': 0, 'max': 2, 'unit': 'ratio'}),
                                 (5, {'max_pct': 101}), (6, {'required': False}),
                                 (7, {'min': 0, 'max': 1, 'unit': 'meters'}),
                                 (8, {'max_error': float('nan')}), (9, {'min': 1, 'max': float('inf'), 'unit': 'meters'})]:
            data = rubric(); data['rules'][index]['threshold'] = threshold; cases.append(data)
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.contracts.validate_rubric(data)

    def test_cli_validation_and_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rubric.json'
            def run(content):
                path.write_bytes(content)
                return subprocess.run([sys.executable, str(ROOT / 'scripts/studio_qa.py'), 'validate', '--file', str(path)], capture_output=True, text=True)
            result = run(json.dumps(rubric()).encode())
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['status'], 'valid')
            data = rubric()
            data['rules'][1]['id'] = 'alpha\n'
            result = run(json.dumps(data).encode())
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(json.loads(result.stdout)['error']['code'], 'STUDIO_QA_SCHEMA')
            for content in (b'{"value": NaN}', b'{"x": 1, "x": 2}', b'1e999', b' ' * (self.contracts.MAX_BYTES + 1), b'{'):
                result = run(content)
                self.assertNotEqual(result.returncode, 0)
                report = json.loads(result.stdout)
                self.assertEqual(report['status'], 'invalid')
                self.assertTrue(report['error']['code'])
            missing = subprocess.run([sys.executable, str(ROOT / 'scripts/studio_qa.py'), 'validate', '--file', str(path / 'missing')], capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertEqual(json.loads(missing.stdout)['status'], 'invalid')

    def test_cli_preserves_decimal_values(self):
        prefix = b'{"kind":"studio-qa-rubric","schema_version":1,"evidence_scope":"fixture_gate","rules":[{"id":"x",'
        cases = [
            (b'"rule":"loop_diff_bounds","threshold":{"min":0.50000000000000001,"max":0.5,"unit":"ratio"}}]}', False),
            (b'"rule":"loop_diff_bounds","threshold":{"min":0,"max":1.0000000000000001,"unit":"ratio"}}]}', False),
            (b'"rule":"transparent_zero_rgb","threshold":{"max_pixels":1.0000000000000001}}]}', False),
            (b'"rule":"core_component_count","threshold":{"min":1.0000000000000001,"max":2}}]}', False),
            (b'"rule":"transparent_zero_rgb","threshold":{"max_pixels":1.0}}]}', True),
            (b'"rule":"loop_diff_bounds","threshold":{"min":0.50000000000000001,"max":0.50000000000000002,"unit":"ratio"}}]}', True),
            (b'"rule":"texel_density","threshold":{"min":1,"max":1e999,"unit":"pixels_per_meter"}}]}', False),
            (b'"rule":"texel_density","threshold":{"min":1,"max":1e9999999999999999999,"unit":"pixels_per_meter"}}]}', False),
            (b'"rule":"texel_density","threshold":{"min":1,"max":NaN,"unit":"pixels_per_meter"}}]}', False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rubric.json'
            for suffix, valid in cases:
                with self.subTest(suffix=suffix):
                    path.write_bytes(prefix + suffix)
                    result = subprocess.run([sys.executable, str(ROOT / 'scripts/studio_qa.py'), 'validate', '--file', str(path)], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0 if valid else 1, result.stderr)
                    self.assertEqual(json.loads(result.stdout)['status'], 'valid' if valid else 'invalid')

    def test_capabilities_is_validation_only(self):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/studio_qa.py'), 'capabilities'], capture_output=True, text=True, check=True)
        report = json.loads(result.stdout)
        self.assertIn('validate', report['commands'])
        self.assertEqual(set(report['rules']), {rule['rule'] for rule in rubric()['rules']})


if __name__ == '__main__':
    unittest.main()
