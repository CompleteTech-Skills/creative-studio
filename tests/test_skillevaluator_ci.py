import copy
import importlib.util
import io
import json
import os
import shlex
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('skillevaluator_ci', ROOT / 'scripts/skillevaluator_ci.py')
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)
BASENAME = 'skillevaluator-tier1'
DEPENDENCY_WARNING = (
    'requirements-test.txt: line 1 requires an exact package version; '
    'URLs, local paths, includes and pip options are not audited'
)


def result_for(data, name):
    return next(row for row in data['results'] if row['validator'] == name)


def report(scan='security'):
    names = sorted(ci.FULL if scan == 'full' else {ci.SECURITY})
    tools = {ci.SECURITY: 'skillspector', ci.DEPENDENCY: 'pip-audit',
             'Code Risk Analysis': 'bandit', 'Secrets Detection': 'gitleaks'}
    results = []
    for name in names:
        skipped = scan == 'full' and name == ci.SECURITY
        tool = tools.get(name)
        check = 'pip_audit' if name == ci.DEPENDENCY else tool or 'completed'
        results.append(dict(
            validator=name, passed=True, status='skipped' if skipped else 'passed',
            skip_reason='skipped with --skip' if skipped else None, incomplete_scans=[],
            scanners={tool: '2.0'} if tool and not skipped else {},
            findings=[], success_details=[] if skipped else [
                dict(check=check, message='requirements-delivery.txt: No vulnerabilities found (pip-audit)'
                     if name == ci.DEPENDENCY else 'Check completed')],
            legacy=dict(errors=[], warnings=[], messages=[]),
            summary=dict(errors=0, warnings=0, checks_performed=int(not skipped), files_scanned=0,
                         critical_count=0, high_count=0, medium_count=0, low_count=0),
        ))
    return dict(version='1.5.0', target_path='.', overall_passed=True, overall_status='passed', incomplete_scans=[],
                total_validators=len(results), total_errors=0, total_warnings=0, results=results,
                severity_counts={k: 0 for k in ('critical', 'high', 'medium', 'low')})


def add_finding(data, validator, finding, *, count=True):
    result = result_for(data, validator)
    result['findings'].append(finding)
    if count:
        severity = finding['severity']
        result['summary'][severity + '_count'] += 1
        data['severity_counts'][severity] += 1


def formats(data, target=None):
    # Simplified Tier 1 fixture with a unique finding count and per-occurrence locations.
    statuses = {'passed': '✅ PASSED', 'incomplete': '⚠️ INCOMPLETE', 'failed': '❌ FAILED'}
    markers = {'passed': '✅', 'incomplete': '⚠️ INCOMPLETE', 'failed': '❌', 'skipped': '⏭️ SKIPPED'}
    md = f"# SkillEvaluator Validation Report\n\n**Status:** {statuses[data['overall_status']]}\n\n"
    md += '## Summary\n\n| Metric | Value |\n|--------|-------|\n'
    md += f"| Validator Results | {len(data['results'])} |\n"
    findings = [(row, finding) for row in data['results'] for finding in row['findings']]
    unique = {finding['message'] for _, finding in findings}
    breakdown = ' (1 high)' if any(finding['severity'] == 'high' for _, finding in findings) else ''
    finding_label = 'unique finding' if len(unique) == 1 else 'unique findings'
    md += f'| Total Issues | {len(unique)} {finding_label}{breakdown} / {len(findings)} occurrences / {len(findings)} raw records |\n\n'
    md += '## Results\n\n'
    sarif = {'version': '2.1.0', 'runs': [
        {'tool': {'driver': {'name': 'SkillEvaluator', 'version': '1.5.0'}},
         'properties': {'status': data['overall_status']}, 'results': []}]}
    for result in data['results']:
        md += f"### {markers[result['status']]} {result['validator']}\n"
    for row, finding in findings:
        name, severity = row['validator'], finding['severity']
        path = finding['file_path']
        line = finding['line_number']
        message = finding['message']
        md += f'- {message} at `{path}:{line}`\n'
        sarif['runs'][0]['results'].append({
            'properties': {'validator': name, 'checkName': finding['check_name'],
                           'severity': severity, 'category': finding['category']},
            'message': {'text': message}, 'ruleId': name.replace(' ', '-') + '/' + finding['check_name'],
            'level': 'error' if severity == 'high' else 'note',
            'locations': [{'physicalLocation': {
                'artifactLocation': {'uri': path.replace(' ', '%20')}, 'region': {'startLine': line}}}],
        })
    return md, sarif


def write_reports(directory, data, md=None, sarif=None):
    good_md, good_sarif = formats(data)
    (directory / (BASENAME + '.json')).write_text(json.dumps(data), encoding='utf-8')
    (directory / (BASENAME + '.md')).write_text(good_md if md is None else md, encoding='utf-8')
    (directory / (BASENAME + '.sarif.json')).write_text(
        json.dumps(good_sarif if sarif is None else sarif), encoding='utf-8')


class TestRedactor:
    """Stand-in for the pinned Redactor at the publication boundary."""

    def __init__(self, values):
        self.values = values

    def object(self, data):
        encoded = json.dumps(data)
        for value in self.values:
            encoded = encoded.replace(value, '[REDACTED]')
        return json.loads(encoded)


def redaction_module():
    return SimpleNamespace(MAX_TOKENS=4096, MAX_TOKEN_BYTES=1024 * 1024, Redactor=TestRedactor,
                           refresh_finding_identities=lambda report: None)


class SkillEvaluatorCI(unittest.TestCase):
    def test_workflow_uses_hosted_runner_and_all_pull_requests(self):
        workflow = (ROOT / '.github/workflows/skillevaluator.yml').read_text(encoding='utf-8')
        self.assertIn('runs-on: ubuntu-latest', workflow)
        self.assertIn('  pull_request:\npermissions:', workflow)
        install = next(line.strip().removeprefix('run: ') for line in workflow.splitlines()
                       if line.strip().startswith('run: python -m pip install '))
        self.assertIn('skillevaluator[security]==1.5.0', shlex.split(install))
        self.assertIn('ref: 29deb79c358789b415f474922db81139fb5b1f3e', workflow)
        self.assertIn('SKILLEVALUATOR_CI_REDACTION:', workflow)
        self.assertIn('path: ${{ runner.temp }}/skillevaluator-reports/', workflow)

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
                result_for(broken, ci.DEPENDENCY)['status'] = 'skipped'
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                ci.validate_report(broken, 1 if kind == 'exit' else 0, 'full')
        with self.assertRaises(ValueError):
            ci.validate_report(report(), 0, 'full')

    def test_required_scanner_records_and_work(self):
        for scan, validator in [('security', ci.SECURITY), ('full', 'Code Risk Analysis'),
                                ('full', 'Secrets Detection'), ('full', ci.DEPENDENCY)]:
            data = report(scan)
            result_for(data, validator).pop('scanners')
            with self.subTest(validator=validator), self.assertRaisesRegex(ValueError, 'scanner provenance'):
                ci.validate_report(data, 0, scan)
        data = report()
        with tempfile.TemporaryDirectory() as tmp, patch.object(ci, 'render_formats', side_effect=formats):
            directory = Path(tmp)
            result_for(data, ci.SECURITY).pop('scanners')
            write_reports(directory, data)
            with self.assertRaisesRegex(ValueError, 'scanner provenance'):
                ci.read_reports(directory, BASENAME, 0, 'security')
        data = report()
        security = result_for(data, ci.SECURITY)
        security['summary']['checks_performed'] = 0
        security['success_details'].clear()
        with self.assertRaisesRegex(ValueError, 'no execution evidence'):
            ci.validate_report(data, 0, 'security')

    def test_optional_semgrep_and_explicit_inapplicability(self):
        data = report('full')
        risk = result_for(data, 'Code Risk Analysis')
        risk['scanners'].clear()
        risk['summary']['checks_performed'] = 0
        risk['success_details'].clear()
        risk['legacy']['messages'] = ['Found 0 Python, 0 Shell, 12 JavaScript/TypeScript files']
        dependency = result_for(data, ci.DEPENDENCY)
        dependency['scanners'].clear()
        dependency['success_details'] = [
            {'check': 'dependency_file_discovery', 'message': 'No dependency files found - vulnerability audit is not applicable'}]
        ci.validate_report(data, 0, 'full')

    def test_formats_agree_on_pass_and_findings(self):
        data = report()
        for line in (7, 12):
            add_finding(data, ci.SECURITY, dict(check_name='danger', severity='high', category='security',
                        message='example', file_path='tools/tool with spaces.py', line_number=line))
        md, sarif = formats(data)
        with tempfile.TemporaryDirectory() as tmp, patch.object(ci, 'render_formats', side_effect=formats):
            directory = Path(tmp)
            timestamped = md.replace('\n\n## Summary', '\n**Generated:** January 01, 2026 at 01:00 PM UTC\n\n## Summary')
            write_reports(directory, data, timestamped, sarif)
            ci.read_reports(directory, BASENAME, 0, 'security')
            wrong_line = copy.deepcopy(sarif)
            wrong_line['runs'][0]['results'][1]['locations'][0]['physicalLocation']['region']['startLine'] = 7
            wrong_path = copy.deepcopy(sarif)
            wrong_path['runs'][0]['results'][0]['locations'][0]['physicalLocation']['artifactLocation']['uri'] = 'other.py'
            contradictions = [
                (md, {'version': '2.1.0', 'runs': []}),
                (md.replace('PASSED', 'FAILED'), sarif),
                (md.replace(ci.SECURITY, 'other'), sarif),
                (md.replace('1 high', '0 high'), sarif),
                (md.replace('1 unique finding', '2 unique findings'), sarif),
                (md.replace('- example at `tools/tool with spaces.py:12`\n', ''), sarif),
                (md.replace('- example', '- changed', 1), sarif),
                (md.replace('spaces.py:12', 'spaces.py:7'), sarif),
                (md.replace('tools/tool', 'other/tool', 1), sarif),
                (md, wrong_line),
                (md, wrong_path),
                (md, formats(report())[1]),
            ]
            for index, (wrong_md, wrong_sarif) in enumerate(contradictions):
                with self.subTest(case=index), self.assertRaises(ValueError):
                    write_reports(directory, data, wrong_md, wrong_sarif)
                    ci.read_reports(directory, BASENAME, 0, 'security')

    def run_workflow(self, temp, full, *, full_code=0, full_md=None, source_tokens=()):
        summary = temp / 'summary'
        calls = []
        stdout, stderr = io.StringIO(), io.StringIO()

        def run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            is_full = '--skip' in cmd
            write_reports(Path(cmd[-1]), full if is_full else report(), full_md if is_full else None)
            return SimpleNamespace(returncode=full_code if is_full else 0)

        with patch.dict(os.environ, {'RUNNER_TEMP': str(temp), 'GITHUB_STEP_SUMMARY': str(summary)}), \
             patch.object(ci, 'copy_security_tree'), patch.object(ci.subprocess, 'run', side_effect=run), \
             patch.object(ci, 'render_formats', side_effect=formats), \
             patch.object(ci, 'load_redactor', side_effect=redaction_module), \
             patch.object(ci, 'source_values', return_value=set(source_tokens)), \
             redirect_stdout(stdout), redirect_stderr(stderr):
            status = ci.main()
        return status, calls, summary.read_text(encoding='utf-8'), stdout.getvalue() + stderr.getvalue()

    def test_both_passes_run_after_truncated_markdown_status(self):
        truncated = '# SkillEvaluator Validation Report\n**Status:** '
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            with self.assertRaises(ValueError):
                ci.markdown_evidence(truncated)
            status, calls, summary, _ = self.run_workflow(temp, report('full'), full_md=truncated)
            self.assertEqual(status, 1)
            self.assertEqual(len(calls), 2)
            self.assertIn('security verdict: passed', summary)
            self.assertIn('full: scan evidence could not be verified', summary)
            self.assertEqual([path.name for path in (temp / 'skillevaluator-reports').iterdir()], ['security'])

    def test_exact_pin_audit_with_unsupported_declarations_is_advisory(self):
        data = report('full')
        dependency = result_for(data, ci.DEPENDENCY)
        dependency.update(status='incomplete', passed=False, incomplete_scans=['pip-audit'])
        dependency['legacy']['warnings'] = [DEPENDENCY_WARNING, DEPENDENCY_WARNING.replace('test.txt', 'rig-test.txt')]
        dependency['summary']['warnings'] = data['total_warnings'] = 2
        data.update(overall_status='incomplete', overall_passed=False, incomplete_scans=['pip-audit'])
        add_finding(data, ci.DEPENDENCY, dict(check_name='pip-audit', severity='low', category='DEPENDENCY',
                    message='Synthetic advisory for an exact Pillow pin', file_path='requirements-delivery.txt',
                    line_number=2))
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            status, calls, summary, _ = self.run_workflow(temp, data, full_code=1)
            self.assertEqual(len(calls), 2)
            full_command, _ = calls[0]
            self.assertEqual(full_command[full_command.index('--skip') + 1], 'security')
            self.assertEqual(status, 0)
            self.assertIn('Unsupported declarations or metadata reported: 2', summary)
            self.assertIn('full verdict: incomplete', summary)
            self.assertIn('security verdict: passed', summary)
            artifact = temp / 'skillevaluator-reports' / 'full' / (BASENAME + '.json')
            self.assertIn('Synthetic advisory', artifact.read_text(encoding='utf-8'))
        dependency['legacy']['warnings'].append('requirements-delivery.txt: pip-audit returned a malformed JSON report; scan did not complete')
        with self.assertRaisesRegex(ValueError, 'unexplained coverage failure'):
            ci.validate_report(data, 1, 'full')

    def test_summary_discloses_skipped_semgrep(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, _, summary, _ = self.run_workflow(Path(tmp), report('full'))
            self.assertEqual(status, 0)
            self.assertIn('semgrep: not reported running', summary)
            self.assertIn('JavaScript', summary)
            self.assertIn('bandit: reported running', summary)

    def test_only_redacted_reports_are_published(self):
        data = report('full')
        # These values are invented for the fixture and never used as credentials.
        bandit_value = 'sample' + 'Only'
        source_value = 'fixture' + 'Only123456'
        for index, code in enumerate(('B105', 'B106', 'B107'), start=1):
            add_finding(data, 'Code Risk Analysis', dict(
                category='BANDIT', check_name=code + ':hardcoded_password', severity='low',
                message=f"Possible hardcoded password: '{bandit_value}' (CWE-259)",
                file_path='scripts/tool.py', line_number=index,
            ))
        result_for(data, 'Code Risk Analysis')['legacy']['messages'] = [source_value, bandit_value]
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            status, calls, summary, log = self.run_workflow(temp, data, source_tokens=[source_value])
            self.assertEqual(status, 0)
            self.assertEqual(len(calls), 2)
            public = temp / 'skillevaluator-reports'
            for cmd, kwargs in calls:
                self.assertFalse(Path(cmd[-1]).is_relative_to(public))
                self.assertFalse(Path(cmd[-1]).exists())
                self.assertEqual(kwargs['stdout'], ci.subprocess.DEVNULL)
                self.assertEqual(kwargs['stderr'], ci.subprocess.DEVNULL)
            files = sorted((public / 'full').iterdir())
            self.assertEqual([file.name for file in files], [BASENAME + ext for ext in ('.json', '.md', '.sarif.json')])
            for file in files:
                content = file.read_text(encoding='utf-8')
                self.assertNotIn(bandit_value, content)
                self.assertNotIn(source_value, content)
                self.assertIn('[REDACTED]', content)
            self.assertNotIn(bandit_value, summary + log)
            self.assertNotIn(source_value, summary + log)

    def test_unsafe_redaction_withholds_the_pass(self):
        data = report('full')
        add_finding(data, 'Code Risk Analysis', dict(
            category='BANDIT', check_name='B105:hardcoded_password_string', severity='low',
            message="Possible hardcoded password: 'ab' (CWE-259)", file_path='scripts/tool.py', line_number=3,
        ))
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            status, calls, summary, log = self.run_workflow(temp, data)
            self.assertEqual(status, 1)
            self.assertEqual(len(calls), 2)
            self.assertIn('redaction or publication failed', summary)
            self.assertNotIn('hardcoded password', summary + log)
            self.assertEqual([path.name for path in (temp / 'skillevaluator-reports').iterdir()], ['security'])

    def test_copy_excludes_only_requested_directories(self):
        root = PureWindowsPath('C:/checkout')
        self.assertEqual((root / 'examples/keep/c').relative_to(root).as_posix(), 'examples/keep/c')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'source'
            for path in ('SKILL.md', 'examples/rig-3d/a', 'examples/production-pilot/b', 'examples/keep/c'):
                p = root / path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(path, encoding='utf-8')
            target = Path(tmp) / 'hatch-pet'
            ci.copy_security_tree(root, target)
            self.assertEqual(sorted(p.relative_to(target).as_posix() for p in target.rglob('*') if p.is_file()),
                             ['SKILL.md', 'examples/keep/c'])


if __name__ == '__main__':
    unittest.main()
