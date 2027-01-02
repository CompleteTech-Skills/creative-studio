"""End-to-end checks for rubric evaluation of finished sprite sheets."""
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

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

    def test_atlas_descriptor_uses_binary_mode(self):
        with mock.patch.object(sys, 'path', [str(CLI.parent), *sys.path]):
            from studio_qa_atlas import evaluate_atlas

        atlas_path = self.directory / 'sheet.png'
        Image.new('RGBA', (16, 8)).save(atlas_path)
        rubric_path = self.write_json('rubric.json', rubric([
            rule('alpha-zero', 'transparent_zero_rgb', {'max_pixels': 0})]))
        real_open = os.open
        native_binary = getattr(os, 'O_BINARY', 0)
        # Stand in for the Windows flag on hosts where it is absent.
        binary = native_binary or (1 << 30)

        def checked_open(path, flags):
            self.assertTrue(flags & binary, 'PNG input requires O_BINARY')
            return real_open(path, (flags & ~binary) | native_binary)

        with mock.patch.object(os, 'O_BINARY', binary, create=True), \
                mock.patch.object(os, 'open', checked_open):
            report = evaluate_atlas(atlas_path, rubric_path, profile())
        self.assertEqual(report['status'], 'passed')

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

    def test_apng_with_separate_cover_is_invalid(self):
        cover = Image.new('RGBA', (16, 8))
        ImageDraw.Draw(cover).rectangle((2, 2, 5, 5), fill=(255, 0, 0, 255))
        frame = Image.new('RGBA', (16, 8))
        ImageDraw.Draw(frame).rectangle((0, 2, 5, 5), fill=(255, 0, 0, 255))
        atlas_path = self.directory / 'animated.png'
        cover.save(atlas_path, save_all=True, append_images=[frame], default_image=True)
        rubric_path = self.write_json('rubric.json', rubric([
            rule('margin-two', 'cell_margin_bleed', {'min_margin_px': 2})]))
        result = subprocess.run([sys.executable, str(CLI), 'atlas', '--atlas', str(atlas_path),
                                 '--rubric', str(rubric_path), '--profile',
                                 str(self.write_json('profile.json', profile()))],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)['status'], 'invalid')

    @staticmethod
    def png_header(width, height):
        def chunk(kind, data):
            body = kind + data
            return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body))
        header = struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0)
        return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', b'') + chunk(b'IEND', b'')

    def test_oversized_headers_return_json_before_raster_decode(self):
        rubric_path = self.write_json('rubric.json', rubric([
            rule('margin-two', 'cell_margin_bleed', {'min_margin_px': 2})]))
        profile_path = self.write_json('profile.json', profile())
        for size, expected in (((9000, 9000), 'dimensions'), ((16384, 16384), 'Image size')):
            with self.subTest(size=size):
                atlas_path = self.directory / 'oversized.png'
                atlas_path.write_bytes(self.png_header(*size))
                result = subprocess.run([sys.executable, str(CLI), 'atlas', '--atlas', str(atlas_path),
                                         '--rubric', str(rubric_path), '--profile', str(profile_path)],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 1)
                report = json.loads(result.stdout)
                self.assertEqual(report['status'], 'invalid')
                self.assertIn(expected, report['error']['message'])

    def test_nonregular_atlas_descriptor_is_rejected_and_closed(self):
        with mock.patch.object(sys, 'path', [str(CLI.parent), *sys.path]):
            from rig_errors import RigError
            from studio_qa_atlas import evaluate_atlas

        atlas_path = self.directory / 'sheet.png'
        Image.new('RGBA', (16, 8)).save(atlas_path)
        rubric_path = self.write_json('rubric.json', rubric([
            rule('margin-two', 'cell_margin_bleed', {'min_margin_px': 2})]))
        closed = []
        real_close = os.close

        def tracking_close(fd):
            closed.append(fd)
            return real_close(fd)

        fifo_stat = mock.Mock(st_mode=stat.S_IFIFO | 0o600)
        with mock.patch.object(os, 'fstat', return_value=fifo_stat), \
                mock.patch.object(os, 'close', tracking_close):
            with self.assertRaises(RigError) as ctx:
                evaluate_atlas(atlas_path, rubric_path, profile())
        self.assertEqual(ctx.exception.report['code'], 'STUDIO_QA_FILE')
        self.assertEqual(len(closed), 1)

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'named pipes require POSIX')
    def test_idle_fifo_returns_invalid_without_blocking(self):
        rubric_path = self.write_json('rubric.json', rubric([
            rule('margin-two', 'cell_margin_bleed', {'min_margin_px': 2})]))
        atlas_path = self.directory / 'idle-atlas'
        os.mkfifo(atlas_path)
        result = subprocess.run([sys.executable, str(CLI), 'atlas', '--atlas', str(atlas_path),
                                 '--rubric', str(rubric_path)], capture_output=True, text=True,
                                timeout=3)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)['status'], 'invalid')

    def test_unsupported_decimal_limits_keep_exact_endpoints(self):
        image = Image.new('RGBA', (16, 8))
        raw = (b'{"kind":"studio-qa-rubric","schema_version":1,"evidence_scope":"fixture_gate",'
               b'"rules":[{"id":"motion","rule":"loop_diff_bounds","threshold":'
               b'{"min":0.50000000000000001,"max":0.50000000000000002,"unit":"ratio"}}]}')
        result, report = self.run_atlas_bytes(image, raw, profile())
        finding = report['findings'][0]
        self.assertEqual(result.returncode, 2)
        self.assertEqual(finding['limit'], {'min': '0.50000000000000001',
                                             'max': '0.50000000000000002', 'unit': 'ratio'})


if __name__ == '__main__':
    unittest.main()
