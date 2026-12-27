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
import botany_contracts as contracts


def tree():
    return dict(schema_version=1, kind='botany-tree-spec', seed=42, preset='bonsai', depth=12,
                max_segments=25000, stem_radius_m=0.2, radius_exponent=2.0, apical_dominance=0.5,
                gravitropism=0.0, phototropism=0.5, phyllotaxis='fibonacci', units='m')


def wind():
    return dict(schema_version=1, kind='botany-wind-spec', loop_period_s=2.0,
                direction=[0.6, 0.8], harmonics=[dict(multiplier=1, amplitude=0.5, phase=0.0)],
                phase_weights=dict(trunk=0.1, branch=0.5, leaf=1.0), units='s')


class ContractTests(unittest.TestCase):
    def test_cli_integer_number_tokens(self):
        from jsonschema import Draft202012Validator
        cases = [
            (tree(), '"depth": 12', '"depth": 12.0', True),
            (tree(), '"seed": 42', '"seed": 4.2e1', True),
            (tree(), '"schema_version": 1', '"schema_version": 1.0', True),
            (wind(), '"multiplier": 1', '"multiplier": 1.0', True),
            (tree(), '"depth": 12', '"depth": 12.0000000000000001', False),
            (wind(), '"multiplier": 1', '"multiplier": 1.0000000000000001', False),
            (tree(), '"seed": 42', '"seed": 1e-999999999999999999999', False),
            (tree(), '"depth": 12', '"depth": true', False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'spec.json'
            for value, old, new, valid in cases:
                with self.subTest(number=new):
                    source = json.dumps(value)
                    self.assertIn(old, source)
                    source = source.replace(old, new)
                    if valid or new.endswith('true'):
                        schema = contracts.schemas()[value['kind'] + '.schema.json']
                        self.assertEqual(Draft202012Validator(schema).is_valid(json.loads(source)), valid)
                    path.write_text(source, encoding='utf-8')
                    result = subprocess.run([sys.executable, str(ROOT / 'scripts/botany.py'),
                                             'validate', '--file', str(path)],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0 if valid else 2, result.stderr)
                    self.assertEqual(json.loads(result.stdout if valid else result.stderr)['ok'], valid)

    def test_schemas_and_boundaries(self):
        from jsonschema import Draft202012Validator
        for schema in contracts.schemas().values():
            Draft202012Validator.check_schema(schema)
        for value in (tree(), wind()):
            self.assertEqual(contracts.validate_contract(value), value)
        for field, values in {'depth': [0, 13, 1.5, True], 'max_segments': [0, 25001],
                              'stem_radius_m': [0, -1], 'radius_exponent': [1.49, 3.01],
                              'preset': ['unknown'], 'phyllotaxis': ['spiral'], 'units': ['cm']}.items():
            for invalid in values:
                item = tree(); item[field] = invalid
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                    contracts.validate_contract(item)
        for field, invalid in [('loop_period_s', 0), ('direction', [0, 0]), ('direction', [1, 1]),
                               ('direction', [1, 0, 0]), ('units', None), ('harmonics', []),
                               ('harmonics', [dict(multiplier=0, amplitude=1, phase=0)]),
                               ('harmonics', [dict(multiplier=1.5, amplitude=1, phase=0)]),
                               ('harmonics', [dict(multiplier=1, amplitude=-1, phase=0)])]:
            item = wind(); item[field] = invalid
            with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                contracts.validate_contract(item)
        for sample in (tree(), wind()):
            del sample['units']
            with self.assertRaises(ValueError): contracts.validate_contract(sample)
        contracts.validate_contract(dict(tree(), depth=1, max_segments=1, radius_exponent=1.5))
        contracts.validate_contract(dict(tree(), radius_exponent=3.0))

    def test_cli_exact_decimal_bounds(self):
        cases = [
            (tree(), '"radius_exponent": 2.0', '"radius_exponent": 3.0000000000000001', False),
            (tree(), '"radius_exponent": 2.0', '"radius_exponent": 1.4999999999999999', False),
            (tree(), '"radius_exponent": 2.0', '"radius_exponent": 1.5', True),
            (tree(), '"radius_exponent": 2.0', '"radius_exponent": 3.0', True),
            (tree(), '"stem_radius_m": 0.2', '"stem_radius_m": 1e-400', True),
            (wind(), '"amplitude": 0.5', '"amplitude": -1e-400', False),
            (wind(), '"amplitude": 0.5', '"amplitude": -1e-999999999999999999999', False),
            (wind(), '"amplitude": 0.5', '"amplitude": 0.0', True),
            (wind(), '"loop_period_s": 2.0', '"loop_period_s": 0.0', False),
            (wind(), '"loop_period_s": 2.0', '"loop_period_s": 1e-400', True),
            (wind(), '"trunk": 0.1', '"trunk": 1.0000000000000001', False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'spec.json'
            for value, old, new, valid in cases:
                with self.subTest(number=new):
                    source = json.dumps(value)
                    self.assertIn(old, source)
                    path.write_text(source.replace(old, new), encoding='utf-8')
                    result = subprocess.run([sys.executable, str(ROOT / 'scripts/botany.py'),
                                             'validate', '--file', str(path)],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0 if valid else 2, result.stderr)
                    self.assertEqual(json.loads(result.stdout if valid else result.stderr)['ok'], valid)

    def test_cli_and_no_optional_graphics_or_numerics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'spec.json'
            for name in ('numpy', 'scipy', 'PIL', 'bpy', 'trimesh'):
                (Path(tmp) / (name + '.py')).write_text('raise RuntimeError("unexpected import")')
            env = dict(os.environ, PYTHONPATH=tmp)
            def run(*args):
                return subprocess.run([sys.executable, str(ROOT / 'scripts/botany.py'), *args],
                                      capture_output=True, text=True, env=env)
            result = run('capabilities')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(set(json.loads(result.stdout)['contracts']), {'botany-tree-spec', 'botany-wind-spec'})
            for value in (tree(), wind()):
                path.write_text(json.dumps(value))
                result = run('validate', '--file', str(path))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(json.loads(result.stdout)['ok'])
            path.write_text('{')
            result = run('validate', '--file', str(path))
            self.assertEqual(result.returncode, 2)
            self.assertFalse(json.loads(result.stderr)['ok'])


if __name__ == '__main__': unittest.main()
