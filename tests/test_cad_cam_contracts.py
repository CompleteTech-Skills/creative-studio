import copy
from decimal import MIN_EMIN
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'scripts' / 'cad_cam.py'
CNC = dict(schema_version=1, kind='cnc-toolpath-spec', stock_mm=[100, 80, 10],
           cutter_diameter_mm=3, step_over=0.9, step_down_mm=1,
           feed_mm_per_min=100, plunge_mm_per_min=50,
           tabs=dict(count=0, width_mm=0), dialect='grbl')
SHEET = dict(schema_version=1, kind='sheet-nest-spec', width_mm=100, height_mm=80,
             kerf_mm=0, edge_margin_mm=0, rotations_deg=[0, 90, 180, 270])
FFF = dict(schema_version=1, kind='fff-support-estimate', overhang_angle_deg=90,
           nozzle_diameter_mm=0.4, layer_height_mm=0.2, infill=1, support_style='tree')


class Contracts(unittest.TestCase):
    def run_spec(self, spec):
        return self.run_raw(json.dumps(spec))

    def run_raw(self, contents):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spec.json'
            path.write_text(contents)
            result = subprocess.run([sys.executable, str(CLI), 'validate', '--file', str(path)],
                                    capture_output=True, text=True)
        data = json.loads(result.stdout if result.returncode == 0 else result.stderr)
        return result.returncode, data

    def test_valid_boundaries(self):
        cases = [CNC, SHEET, FFF,
                 dict(CNC, tabs=dict(count=1, width_mm=1), dialect='linuxcnc'),
                 dict(SHEET, edge_margin_mm=39.9, rotation_step_deg=0.1),
                 dict(FFF, overhang_angle_deg=0, infill=0, support_style='pillar')]
        del cases[4]['rotations_deg']
        for spec in cases:
            with self.subTest(spec=spec):
                code, result = self.run_spec(spec)
                self.assertEqual(code, 0, result)
                self.assertTrue(result['ok'])

    def test_invalid_cases_are_structured(self):
        cases = [dict(CNC, cutter_diameter_mm=0), dict(CNC, step_over=0),
                 dict(CNC, step_over=0.90001), dict(CNC, step_down_mm=0),
                 dict(CNC, feed_mm_per_min=0), dict(CNC, plunge_mm_per_min=-1),
                 dict(CNC, tabs=dict(count=1, width_mm=0)),
                 dict(CNC, tabs=dict(count=0, width_mm=-1)), dict(CNC, dialect='other'),
                 dict(CNC, stock_mm=[1, 0, 1]), dict(SHEET, kerf_mm=-0.01),
                 dict(SHEET, edge_margin_mm=40), dict(SHEET, rotations_deg=[45]),
                 dict(SHEET, rotation_step_deg=0), dict(FFF, nozzle_diameter_mm=0),
                 dict(FFF, layer_height_mm=0), dict(FFF, infill=1.001),
                 dict(FFF, overhang_angle_deg=-0.01), dict(FFF, overhang_angle_deg=90.01),
                 dict(FFF, support_style='none')]
        for spec in cases:
            with self.subTest(spec=spec):
                code, result = self.run_spec(spec)
                self.assertEqual(code, 2, result)
                self.assertFalse(result['ok'])
                self.assertIn('code', result['error'])

    def test_discrete_numbers_do_not_round_into_valid_values(self):
        cnc = json.dumps(dict(CNC, tabs=dict(count=1, width_mm=1)))
        sheet = json.dumps(dict(SHEET, rotations_deg=[90]))
        cases = [
            (cnc.replace('"schema_version": 1', '"schema_version": 1.00000000000000001'), '/schema_version'),
            (cnc.replace('"count": 1', '"count": 1.00000000000000001'), '/tabs/count'),
            (sheet.replace('[90]', '[90.000000000000001]'), '/rotations_deg/0'),
            (sheet.replace('[90]', '[1e-999]'), '/rotations_deg/0'),
        ]
        for contents, path in cases:
            with self.subTest(contents=contents):
                code, result = self.run_raw(contents)
                self.assertEqual(code, 2, result)
                self.assertEqual(result['error']['code'], 'CAD_CAM_SCHEMA')
                self.assertEqual(result['error']['asset'], path)

        for contents in (cnc.replace('"count": 1', '"count": 1.0'),
                         sheet.replace('[90]', '[9e1]')):
            with self.subTest(contents=contents):
                code, result = self.run_raw(contents)
                self.assertEqual(code, 0, result)

    def test_decimal_boundaries_are_exact(self):
        cases = [
            (FFF, '"infill": 1', '"infill": 1.00000000000000001', False),
            (FFF, '"infill": 1', '"infill": 0.99999999999999999', True),
            (FFF, '"infill": 1', '"infill": -1e-999', False),
            (CNC, '"step_over": 0.9', '"step_over": 0.90000000000000001', False),
            (CNC, '"step_over": 0.9', '"step_over": 0.89999999999999999', True),
            (CNC, '"step_over": 0.9', '"step_over": 0.9', True),
            (CNC, '"cutter_diameter_mm": 3', '"cutter_diameter_mm": 1000000000.00000001', False),
            (SHEET, '"edge_margin_mm": 0', '"edge_margin_mm": 39.999999999999999', True),
            (SHEET, '"edge_margin_mm": 0', '"edge_margin_mm": 39.99999999999999999999999999999', True),
            (SHEET, '"edge_margin_mm": 0', '"edge_margin_mm": 40.000000000000001', False),
            (SHEET, '"edge_margin_mm": 0', '"edge_margin_mm": 40.00000000000000000000000000001', False),
        ]
        for spec, old, new, valid in cases:
            with self.subTest(value=new):
                code, result = self.run_raw(json.dumps(spec).replace(old, new))
                self.assertEqual(code, 0 if valid else 2, result)
                self.assertEqual(result['ok'], valid)

    def test_sheet_margin_below_arithmetic_range(self):
        # Decimal accepts exponents below the arithmetic range at precision 28.
        exponent = MIN_EMIN - 101
        sheet = json.dumps(SHEET).replace('"edge_margin_mm": 0', f'"edge_margin_mm": 1e{exponent}')
        for dimension, original in [('width_mm', 100), ('height_mm', 80)]:
            for multiple in (1, 2, 3):
                with self.subTest(dimension=dimension, multiple=multiple):
                    contents = sheet.replace(f'"{dimension}": {original}',
                                             f'"{dimension}": {multiple}e{exponent}')
                    code, result = self.run_raw(contents)
                    if multiple == 3:
                        self.assertEqual(code, 0, result)
                    else:
                        self.assertEqual(code, 2, result)
                        self.assertEqual(result['error']['code'], 'CAD_CAM_SHEET_AREA')

    def test_capabilities(self):
        result = subprocess.run([sys.executable, str(CLI), 'capabilities'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(len(json.loads(result.stdout)['kinds']), 3)

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.json'
            for contents in ('{', '{"kind": "x", "kind": "y"}', 'NaN', '[' * 200):
                path.write_text(contents)
                result = subprocess.run([sys.executable, str(CLI), 'validate', '--file', str(path)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(json.loads(result.stderr)['ok'])
