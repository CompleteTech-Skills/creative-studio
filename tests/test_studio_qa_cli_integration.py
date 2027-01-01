"""End-to-end checks for rubric evaluation of finished sprite sheets."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'scripts' / 'studio_qa.py'


def profile(cell_width=8, cell_height=8, columns=2, frames=1):
    return {'schema_version': 1, 'id': 'qa-fixture',
            'layout': {'columns': columns, 'cell_width': cell_width, 'cell_height': cell_height},
            'states': [{'id': 'idle', 'frames': frames, 'durations': [100] * frames,
                        'purpose': 'loop'}]}


def rubric(rules, scope='fixture_gate'):
    return {'kind': 'studio-qa-rubric', 'schema_version': 1,
            'evidence_scope': scope, 'rules': rules}


def rule(identifier, name, threshold):
    return {'id': identifier, 'rule': name, 'threshold': threshold}


class AtlasCliIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_json(self, name, document):
        path = self.directory / name
        path.write_text(json.dumps(document), encoding='utf-8')
        return path

    def run_atlas(self, image, rubric_doc, profile_doc=None):
        atlas_path = self.directory / 'sheet.png'
        image.save(atlas_path)
        rubric_path = self.write_json('rubric.json', rubric_doc)
        command = [sys.executable, str(CLI), 'atlas', '--atlas', str(atlas_path),
                   '--rubric', str(rubric_path)]
        if profile_doc is not None:
            profile_path = self.write_json('profile.json', profile_doc)
            command += ['--profile', str(profile_path)]
        result = subprocess.run(command, capture_output=True, text=True)
        try:
            report = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            self.fail(f'CLI did not emit JSON: {exc}; stderr={result.stderr!r}; stdout={result.stdout!r}')
        return result, report

    def run_atlas_bytes(self, image, rubric_bytes, profile_doc=None):
        atlas_path = self.directory / 'sheet.png'
        image.save(atlas_path)
        rubric_path = self.directory / 'rubric.json'
        rubric_path.write_bytes(rubric_bytes)
        command = [sys.executable, str(CLI), 'atlas', '--atlas', str(atlas_path),
                   '--rubric', str(rubric_path)]
        if profile_doc is not None:
            profile_path = self.write_json('profile.json', profile_doc)
            command += ['--profile', str(profile_path)]
        result = subprocess.run(command, capture_output=True, text=True)
        return result, json.loads(result.stdout)

    def test_end_vision_index_describes_both_evidence_scopes(self):
        index = (ROOT / 'references' / 'end-vision-index.md').read_text(encoding='utf-8')
        self.assertIn("the rubric's `evidence_scope` (`fixture_gate` or `production_visual_review`)", index)
        self.assertIn('never grants visual approval', index)

    def test_end_vision_index_lists_dispatcher_and_atlas_commands(self):
        index = (ROOT / 'references' / 'end-vision-index.md').read_text(encoding='utf-8')
        section = index.split('## Studio and review', 1)[1].split('\n## ', 1)[0]
        for command in ('studio.py capabilities', 'studio.py doctor --json',
                        'studio_qa.py capabilities', 'studio_qa.py atlas --atlas sheet.png --rubric rubric.json'):
            self.assertIn(f'python scripts/{command}', section.splitlines())
        self.assertIn('--profile profile.json', section)

    def test_exact_thresholds_pass_and_keep_evidence_scope(self):
        image = Image.new('RGBA', (16, 8))
        ImageDraw.Draw(image).rectangle((2, 2, 5, 5), fill=(255, 0, 0, 255))
        document = rubric([
            rule('alpha-zero', 'transparent_zero_rgb', {'max_pixels': 0}),
            rule('margin-two', 'cell_margin_bleed', {'min_margin_px': 2}),
            rule('one-core', 'core_component_count', {'min': 1, 'max': 1}),
        ])
        result, report = self.run_atlas(image, document, profile())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['evidence_scope'], 'fixture_gate')
        self.assertIn('visual', report.get('meaning', report.get('evidence_note', '')).lower())

    def test_non_integral_thresholds_are_rejected_without_float_rounding(self):
        image = Image.new('RGBA', (16, 8))
        ImageDraw.Draw(image).rectangle((2, 2, 5, 5), fill=(255, 0, 0, 255))
        cases = (
            b'{"id":"x","rule":"transparent_zero_rgb","threshold":{"max_pixels":1.0000000000000001}}',
            b'{"id":"x","rule":"core_component_count","threshold":{"min":1.0000000000000001,"max":2}}',
            b'{"id":"x","rule":"core_component_count","threshold":{"min":1,"max":1.0000000000000001}}',
            b'{"id":"x","rule":"cell_margin_bleed","threshold":{"min_margin_px":1.0000000000000001}}',
        )
        for rule_json in cases:
            with self.subTest(rule=rule_json):
                raw = (b'{"kind":"studio-qa-rubric","schema_version":1,"evidence_scope":"fixture_gate",'
                       b'"rules":[' + rule_json + b']}')
                result, report = self.run_atlas_bytes(image, raw, profile())
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(report['status'], 'invalid')
                self.assertEqual(report['error']['code'], 'STUDIO_QA_SCHEMA')

    def test_transparent_colored_pixel_in_unused_cell_fails_alpha_rule(self):
        image = Image.new('RGBA', (16, 8))
        ImageDraw.Draw(image).rectangle((2, 2, 5, 5), fill=(255, 0, 0, 255))
        image.putpixel((10, 3), (0, 90, 240, 0))
        result, report = self.run_atlas(
            image, rubric([rule('alpha-zero', 'transparent_zero_rgb', {'max_pixels': 0})]), profile())
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(report['status'], 'failed')
        finding = next(item for item in report['findings'] if item['rule_id'] == 'alpha-zero')
        self.assertEqual(finding['measurement'], 1)
        self.assertEqual(finding['limit'], 0)
        self.assertTrue(finding['offending_cells'])
        self.assertEqual(finding['offending_cells'][0]['column'], 1)

    def test_short_alpha_margin_fails_with_actual_bounds_measurement(self):
        image = Image.new('RGBA', (16, 8))
        ImageDraw.Draw(image).rectangle((0, 2, 3, 5), fill=(255, 0, 0, 255))
        result, report = self.run_atlas(
            image, rubric([rule('margin-two', 'cell_margin_bleed', {'min_margin_px': 2})]), profile())
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(report['status'], 'failed')
        finding = next(item for item in report['findings'] if item['rule_id'] == 'margin-two')
        self.assertLess(finding['measurement'], finding['limit'])
        self.assertTrue(finding['offending_cells'])

    def test_custom_profile_controls_dimensions_and_cell_iteration(self):
        custom = profile(cell_width=10, cell_height=6, columns=3, frames=2)
        image = Image.new('RGBA', (30, 6))
        ImageDraw.Draw(image).rectangle((2, 1, 4, 3), fill=(20, 30, 40, 255))
        ImageDraw.Draw(image).rectangle((12, 1, 14, 3), fill=(20, 30, 40, 255))
        document = rubric([rule('one-core', 'core_component_count', {'min': 1, 'max': 1})],
                          scope='production_visual_review')
        result, report = self.run_atlas(image, document, custom)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['evidence_scope'], 'production_visual_review')
        self.assertEqual(report['profile_id'], 'qa-fixture')

    def test_incompatible_dimensions_fail_as_input_error(self):
        image = Image.new('RGBA', (15, 8))
        result, report = self.run_atlas(
            image, rubric([rule('alpha-zero', 'transparent_zero_rgb', {'max_pixels': 0})]))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(report['status'], {'invalid', 'error'})
        self.assertTrue(report.get('error') or report.get('message'))

    def test_unsupported_rule_has_distinct_failure_status(self):
        image = Image.new('RGBA', (16, 8))
        result, report = self.run_atlas(
            image, rubric([rule('motion-range', 'loop_diff_bounds',
                                {'min': 0, 'max': 1, 'unit': 'ratio'})]), profile())
        self.assertEqual(result.returncode, 2)
        self.assertEqual(report['status'], 'unsupported')
        finding = next(item for item in report['findings'] if item['rule_id'] == 'motion-range')
        self.assertEqual(finding['status'], 'unsupported')


if __name__ == '__main__':
    unittest.main()
