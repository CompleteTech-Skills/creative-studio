import copy
import importlib.util
import json
import os
import shlex
import tempfile
import unittest
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('skillevaluator_ci', ROOT / 'scripts/skillevaluator_ci.py')
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


def report(scan='security'):
    names = sorted(ci.FULL if scan == 'full' else {ci.SECURITY})
    results = []
    for name in names:
        skipped = scan == 'full' and name in {ci.SECURITY, ci.DEPENDENCY}
        results.append(dict(validator=name, passed=True, status='skipped' if skipped else 'passed',
                            skip_reason='skipped with --skip' if skipped else None, incomplete_scans=[],
                            findings=[], summary=dict(errors=0, warnings=0, critical_count=0,
                                                       high_count=0, medium_count=0, low_count=0)))
    return dict(version='1.5.0', overall_passed=True, overall_status='passed', incomplete_scans=[],
                total_validators=len(results), total_errors=0, total_warnings=0,
                severity_counts={k: 0 for k in ('critical', 'high', 'medium', 'low')}, results=results)


def formats(data):
    md = '# SkillEvaluator Validation Report\n**Status:** ✅ PASSED\n'
    md += f"| Validator Results | {len(data['results'])} |\n"
    for result in data['results']:
        mark = '⏭️ SKIPPED' if result['status'] == 'skipped' else '✅'
        md += f"### {mark} {result['validator']}\n"
    sarif = {'version': '2.1.0', 'runs': [{'tool': {'driver': {'name': 'SkillEvaluator', 'version': '1.5.0'}},
              'properties': {'status': 'passed'}, 'results': []}]}
    return md, sarif


def write_reports(directory, data, md, sarif):
    (directory / 'scan.json').write_text(json.dumps(data), encoding='utf-8')
    (directory / 'scan.md').write_text(md, encoding='utf-8')
    (directory / 'scan.sarif.json').write_text(json.dumps(sarif), encoding='utf-8')


class SkillEvaluatorCI(unittest.TestCase):
    def test_workflow_uses_hosted_runner_and_all_pull_requests(self):
        workflow = (ROOT / '.github/workflows/skillevaluator.yml').read_text(encoding='utf-8')
        self.assertIn('runs-on: ubuntu-latest', workflow)
        self.assertIn('  pull_request:\npermissions:', workflow)
        install = next(line.strip().removeprefix('run: ') for line in workflow.splitlines()
                       if line.strip().startswith('run: python -m pip install '))
        self.assertIn('skillevaluator[security]==1.5.0', shlex.split(install))

    def test_expected_validators_and_execution(self):
        full = report('full')
        self.assertIn('QUALITY', ci.FULL)
        self.assertIn('SCRIPT_LINT', ci.FULL)
        ci.validate_report(full, 0, 'full')
        ci.validate_report(report(), 0, 'security')
        for kind in ('missing', 'duplicate', 'wrong_skip', 'exit'):
            broken = copy.deepcopy(full)
            if kind == 'missing':
                broken['results'].pop()
                broken['total_validators'] -= 1
            elif kind == 'duplicate':
                broken['results'][-1] = copy.deepcopy(broken['results'][0])
            elif kind == 'wrong_skip':
                broken['results'][0]['status'] = 'skipped'
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                ci.validate_report(broken, 1 if kind == 'exit' else 0, 'full')
        with self.assertRaises(ValueError):
            ci.validate_report(report(), 0, 'full')

    def test_formats_agree_on_pass_and_findings(self):
        data = report()
        finding = dict(check_name='danger', severity='high', category='security', message='example')
        data['results'][0]['findings'].append(finding)
        md, sarif = formats(data)
        sarif['runs'][0]['results'].append({'properties': {'validator': ci.SECURITY, 'checkName': 'danger',
                                             'severity': 'high', 'category': 'security'}, 'message': {'text': 'example'},
                                             'ruleId': 'Security-Scan/danger', 'level': 'error'})
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_reports(directory, data, md, sarif)
            ci.read_reports(directory, 'scan', 0, 'security')
            for wrong_md, wrong_sarif in [(md, {'version': '2.1.0', 'runs': []}),
                                          (md.replace('PASSED', 'FAILED'), sarif),
                                          (md.replace(ci.SECURITY, 'other'), sarif),
                                          (md, formats(data)[1])]:
                write_reports(directory, data, wrong_md, wrong_sarif)
                with self.assertRaises(ValueError):
                    ci.read_reports(directory, 'scan', 0, 'security')

    def test_both_passes_run_after_unreliable_full_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            summary = temp / 'summary'
            calls = []
            def run(cmd, **kwargs):
                calls.append(cmd)
                return SimpleNamespace(returncode=0)
            def read(out, basename, code, scan):
                if scan == 'full':
                    raise ValueError('missing evidence')
                return report()
            with patch.dict(os.environ, {'RUNNER_TEMP': str(temp), 'GITHUB_STEP_SUMMARY': str(summary)}), \
                 patch.object(ci, 'copy_security_tree'), patch.object(ci.subprocess, 'run', side_effect=run), \
                 patch.object(ci, 'read_reports', side_effect=read):
                self.assertEqual(ci.main(), 1)
            self.assertEqual(len(calls), 2)
            self.assertIn('security,dependency', calls[0])
            self.assertIn('security verdict: passed', summary.read_text())
            self.assertIn('root requirements*.txt', summary.read_text())

    def test_summary_discloses_skipped_semgrep(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            summary = temp / 'summary'
            with patch.dict(os.environ, {'RUNNER_TEMP': str(temp), 'GITHUB_STEP_SUMMARY': str(summary)}), \
                 patch.object(ci, 'copy_security_tree'), patch.object(ci.subprocess, 'run', return_value=SimpleNamespace(returncode=0)), \
                 patch.object(ci, 'read_reports', side_effect=lambda out, base, code, scan: report(scan)):
                self.assertEqual(ci.main(), 0)
            content = summary.read_text()
            self.assertIn('semgrep: not reported running', content)
            self.assertIn('JavaScript', content)
            self.assertIn('bandit: not reported running', content)

    def test_copy_excludes_only_requested_directories(self):
        root = PureWindowsPath('C:/checkout')
        self.assertEqual((root / 'examples/keep/c').relative_to(root).as_posix(), 'examples/keep/c')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'source'
            for path in ('SKILL.md', 'examples/rig-3d/a', 'examples/production-pilot/b', 'examples/keep/c'):
                p = root / path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(path)
            target = Path(tmp) / 'hatch-pet'
            ci.copy_security_tree(root, target)
            self.assertEqual(sorted(p.relative_to(target).as_posix() for p in target.rglob('*') if p.is_file()), ['SKILL.md', 'examples/keep/c'])


if __name__ == '__main__':
    unittest.main()
