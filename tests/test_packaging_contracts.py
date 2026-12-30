"""Offline schema, semantic and CLI checks for carton packaging records."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from packaging_contracts import (DIELINE_SCHEMA, FOLD_PLAN_SCHEMA,
                                 validate_dieline, validate_document,
                                 validate_fold_plan)


def panel(identifier, vertices, edges):
    return {'id': identifier, 'vertices': vertices, 'grain': 'exterior', 'edges': edges}


def blank():
    return {
        'schema_version': 1,
        'kind': 'packaging-dieline-spec',
        'id': 'carton',
        'panels': [
            panel('base', [[0, 0], [0.1, 0], [0.1, 0.08], [0, 0.08]],
                  [{'id': 'base-edge', 'classification': 'cut'}]),
            panel('wall', [[0, 0], [0.1, 0], [0.1, 0.04], [0, 0.04]],
                  [{'id': 'wall-hinge', 'classification': 'crease'}]),
        ],
        'hinges': [{'id': 'h1', 'parent_panel': 'base', 'child_panel': 'wall',
                    'hinge_edge': 'wall-hinge', 'target_fold_rad': 1.5707963267948966}],
        'substrate': {'preset': 'sbs_350gsm', 'caliper_m': 0.00035,
                      'min_bend_radius_m': 0.001},
        'bleed_m': 0.002,
    }


def plan():
    return {'schema_version': 1, 'kind': 'packaging-fold-plan', 'id': 'fold',
            'dieline_id': 'carton',
            'steps': [{'step_name': 'close-wall', 'start_s': 0, 'duration_s': 1,
                       'hinges': [{'hinge_id': 'h1', 'angle_rad': 1.5707963267948966}]}]}


class PackagingContractTests(unittest.TestCase):
    def test_small_valid_blank_and_plan(self):
        dieline = blank()
        validate_dieline(dieline)
        validate_fold_plan(plan(), dieline)
        self.assertEqual(DIELINE_SCHEMA['$schema'], 'https://json-schema.org/draft/2020-12/schema')
        self.assertEqual(FOLD_PLAN_SCHEMA['$schema'], 'https://json-schema.org/draft/2020-12/schema')

    def test_reversed_panel_winding_is_rejected(self):
        value = blank()
        value['panels'][0]['vertices'].reverse()
        with self.assertRaises(ValueError):
            validate_dieline(value)

    def test_missing_panel_and_cycle_are_rejected(self):
        value = blank()
        value['hinges'][0]['child_panel'] = 'missing'
        with self.assertRaises(ValueError):
            validate_dieline(value)
        value = blank()
        value['panels'].append(panel('lid', [[0, 0], [0.1, 0], [0.1, 0.02]], []))
        value['hinges'].append({'id': 'h2', 'parent_panel': 'wall', 'child_panel': 'base',
                                'hinge_edge': 'wall-hinge', 'target_fold_rad': 0})
        with self.assertRaises(ValueError):
            validate_dieline(value)

    def test_duplicate_parent_and_dangling_document_references(self):
        value = blank()
        value['hinges'].append({'id': 'h2', 'parent_panel': 'base', 'child_panel': 'wall',
                                'hinge_edge': 'wall-hinge', 'target_fold_rad': 0})
        with self.assertRaises(ValueError):
            validate_dieline(value)
        broken = plan()
        broken['steps'][0]['hinges'][0]['hinge_id'] = 'nope'
        with self.assertRaises(ValueError):
            validate_fold_plan(broken, blank())
        broken = plan()
        broken['dieline_id'] = 'other'
        with self.assertRaises(ValueError):
            validate_document(broken, blank())

    def test_bleed_and_angle_boundaries(self):
        value = blank()
        value['bleed_m'] = 0.001999
        with self.assertRaises(ValueError):
            validate_dieline(value)
        for angle in (-3.141592653589793, 3.141592653589793):
            value = blank()
            value['hinges'][0]['target_fold_rad'] = angle
            validate_dieline(value)
        value = blank()
        value['hinges'][0]['target_fold_rad'] = 3.141592653589794
        with self.assertRaises(ValueError):
            validate_dieline(value)

    def test_invalid_caliper_and_step_duration(self):
        value = blank()
        value['substrate']['caliper_m'] = 0
        with self.assertRaises(ValueError):
            validate_dieline(value)
        value = plan()
        value['steps'][0]['duration_s'] = 0
        with self.assertRaises(ValueError):
            validate_fold_plan(value, blank())

    def test_required_record_fields_and_noncrease_hinge_edges(self):
        value = blank()
        del value['id']
        with self.assertRaises(ValueError):
            validate_dieline(value)
        value = blank()
        value['panels'][1]['edges'][0]['classification'] = 'cut'
        with self.assertRaises(ValueError):
            validate_dieline(value)

    def test_cli_capabilities_and_file_validation(self):
        capabilities = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'packaging.py'), 'capabilities'],
                                      cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(capabilities.returncode, 0, capabilities.stderr)
        self.assertIn('packaging-dieline-spec', capabilities.stdout)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'dieline.json'
            plan_path = Path(directory) / 'plan.json'
            path.write_text(json.dumps(blank()))
            plan_path.write_text(json.dumps(plan()))
            result = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'packaging.py'),
                                     'validate', '--file', str(path)], cwd=ROOT,
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            paired = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'packaging.py'),
                                     'validate', '--file', str(path), '--file', str(plan_path)],
                                    cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(paired.returncode, 0, paired.stderr)
            value = blank()
            value['substrate']['caliper_m'] = -1
            path.write_text(json.dumps(value))
            result = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'packaging.py'),
                                     'validate', '--file', str(path)], cwd=ROOT,
                                    text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(result.stderr.strip() or result.stdout.strip())


if __name__ == '__main__':
    unittest.main()
