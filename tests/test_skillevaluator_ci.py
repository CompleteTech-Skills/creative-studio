"""SkillEvaluator CI scans and Tier 1 gate checks fail on missing evidence and stay advisory only on real verdicts."""
from contextlib import redirect_stderr, redirect_stdout
import copy
import html
import importlib.util
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
ADVISORY_WORKFLOW = ROOT / '.github/workflows/skillevaluator.yml'
spec = importlib.util.spec_from_file_location('skillevaluator_ci', ROOT / 'scripts/skillevaluator_ci.py')
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)
BASENAME = 'skillevaluator-tier1'
DEPENDENCY_WARNING = (
    'requirements-test.txt: line 1 requires an exact package version; '
    'URLs, local paths, includes and pip options are not audited'
)

GATE = ROOT / '.github/scripts/skillevaluator_gate.py'
WORKFLOW = ROOT / '.github/workflows/skillevaluator-gate.yml'
BASE = 'skillevaluator-output-20261224-fixture'
SCHEMA = 'https://docs.oasis-open.org/sarif/sarif/v2.1.0/errata01/os/schemas/sarif-schema-2.1.0.json'
SKILL_WIDE_NOTE = 'This finding applies to the whole skill and is reported at its manifest.'

SECURITY = 'Security Scan'
QUALITY = 'QUALITY'
HARNESS = 'Harness Compatibility'
CODE_RISK = 'Code Risk Analysis'
VALIDATORS = (
    ('Schema & Repository Governance', 'schema'),
    ('Semantic Version Validation', 'version'),
    (SECURITY, 'security'),
    ('PII Scan', 'pii'),
    ('License Compliance', 'license'),
    (CODE_RISK, 'code-integrity'),
    ('Secrets Detection', 'code-integrity'),
    ('Code Integrity & Hygiene', 'code-integrity'),
    ('Unicode Smuggling Detection', 'unicode'),
    (QUALITY, 'quality'),
    ('SCRIPT_LINT', 'lint'),
    (HARNESS, 'harness'),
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
    if data['incomplete_scans']:
        sarif['runs'][0]['invocations'] = [{
            'executionSuccessful': False,
            'toolExecutionNotifications': [{'descriptor': {'id': 'incomplete/' + tool}, 'level': 'error'}
                                           for tool in data['incomplete_scans']],
        }]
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
    def test_workflow_uses_own_runner_and_scans_only_changes_to_itself(self):
        workflow = ADVISORY_WORKFLOW.read_text(encoding='utf-8')
        self.assertIn('runs-on: [self-hosted, linux, x64, cs-linux]', workflow)
        triggers = re.search(r'(?ms)^on:\n(.*?)^permissions:', workflow).group(1)
        self.assertEqual(triggers.splitlines(), [
            '  pull_request:', '    paths:', '      - .github/workflows/skillevaluator.yml',
            '      - scripts/skillevaluator_ci.py', '  schedule:', "    - cron: '17 6 * * 1,4'",
            '  workflow_dispatch:',
        ])
        install = next(line.strip().removeprefix('run: ') for line in workflow.splitlines()
                       if line.strip().startswith('run: python -m pip install '))
        self.assertIn('skillevaluator[security]==1.5.0', shlex.split(install))
        self.assertIn('ref: 29deb79c358789b415f474922db81139fb5b1f3e', workflow)
        self.assertIn('SKILLEVALUATOR_CI_REDACTION:', workflow)
        self.assertIn('path: ${{ runner.temp }}/skillevaluator-reports/', workflow)
        self.assertIn('permissions:\n  contents: read\n', workflow)
        self.assertNotIn(': write', workflow)
        self.assertNotIn('secrets.', workflow)
        self.assertIn('if-no-files-found: error', workflow)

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
            timestamped_sarif = copy.deepcopy(sarif)
            timestamped_sarif['runs'][0]['invocations'] = [
                {'executionSuccessful': True, 'endTimeUtc': '2026-01-01T13:00:00Z'}]
            write_reports(directory, data, timestamped, timestamped_sarif)
            ci.read_reports(directory, BASENAME, 0, 'security')
            failed_invocation = copy.deepcopy(sarif)
            failed_invocation['runs'][0]['invocations'] = [{'executionSuccessful': False}]
            notification = copy.deepcopy(sarif)
            notification['runs'][0]['invocations'] = [{
                'executionSuccessful': True,
                'toolExecutionNotifications': [{'level': 'error', 'message': {'text': 'scan failed'}}],
            }]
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
                (timestamped, failed_invocation),
                (timestamped, notification),
                (md, formats(report())[1]),
            ]
            for index, (wrong_md, wrong_sarif) in enumerate(contradictions):
                with self.subTest(case=index), self.assertRaises(ValueError):
                    write_reports(directory, data, wrong_md, wrong_sarif)
                    ci.read_reports(directory, BASENAME, 0, 'security')

    def run_workflow(self, temp, full, *, full_code=0, security_code=0, full_md=None,
                     security_data=None, source_tokens=(), missing_suffix=None):
        summary = temp / 'summary'
        calls = []
        stdout, stderr = io.StringIO(), io.StringIO()

        def run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            is_full = '--skip' in cmd
            output = Path(cmd[-1])
            write_reports(output, full if is_full else (security_data or report()),
                          full_md if is_full else None)
            if missing_suffix:
                (output / (BASENAME + missing_suffix)).unlink()
            return SimpleNamespace(returncode=(full_code if is_full else security_code))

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
            self.assertIn('security verdict: completed', summary)
            self.assertIn('full: scan evidence could not be verified', summary)
            self.assertEqual([path.name for path in (temp / 'skillevaluator-reports').iterdir()], ['security'])

    def test_completed_verdicts_commands_and_coverage_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, calls, summary, _ = self.run_workflow(Path(tmp), report('full'))
            self.assertEqual(status, 0)
            self.assertEqual(len(calls), 2)
            full_command, security_command = [cmd for cmd, _ in calls]
            self.assertEqual(Path(full_command[2]), Path.cwd().resolve())
            self.assertEqual(Path(security_command[2]).name, 'hatch-pet')
            self.assertTrue(Path(security_command[2]).is_relative_to(Path(tmp)))
            for command in (full_command, security_command):
                self.assertIn('--no-llm', command)
                self.assertEqual(command[command.index('--profile') + 1], 'default')
                self.assertEqual(command[command.index('-r') + 1], 'json,markdown,sarif')
            self.assertEqual(full_command[full_command.index('--skip') + 1], 'security')
            self.assertEqual(security_command[security_command.index('--checks') + 1], 'security')
            self.assertIn('full verdict: completed', summary)
            self.assertIn('security verdict: completed', summary)
            self.assertIn('Scan coverage: complete for the stated scope', summary)
            self.assertIn('examples/rig-3d', summary)
            self.assertIn('examples/production-pilot', summary)
            self.assertNotIn('passed', summary.lower())

    def test_incomplete_security_coverage_is_reported_even_with_failed_verdict(self):
        security = report()
        row = result_for(security, ci.SECURITY)
        row.update(status='failed', passed=False, incomplete_scans=['skillspector'],
                   reported_incomplete_scans=['skillspector'])
        security.update(overall_status='failed', overall_passed=False, incomplete_scans=['skillspector'])
        with tempfile.TemporaryDirectory() as tmp:
            status, _, summary, _ = self.run_workflow(
                Path(tmp), report('full'), security_code=1, security_data=security)
            self.assertEqual(status, 0)
            self.assertIn('security verdict: failed; incomplete scanners: skillspector', summary)
            self.assertIn('Scan coverage: incomplete', summary)
            self.assertNotIn('passed', summary.lower())

    def test_each_missing_report_format_fails_the_advisory_job(self):
        for suffix in ('.json', '.md', '.sarif.json'):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                status, _, summary, _ = self.run_workflow(
                    Path(tmp), report('full'), missing_suffix=suffix)
                self.assertEqual(status, 1)
                self.assertIn('security: scan evidence could not be verified', summary)
                self.assertIn('full: scan evidence could not be verified', summary)
                self.assertIn('Scan coverage: unverified', summary)

    def test_security_copy_limit_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'source'
            root.mkdir()
            (root / 'payload').write_bytes(b'12345')
            with patch.object(ci, 'LIMIT', 5), self.assertRaisesRegex(ValueError, '64 MiB limit'):
                ci.copy_security_tree(root, Path(tmp) / 'target')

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
            self.assertIn('security verdict: completed', summary)
            self.assertIn('Scan coverage: incomplete', summary)
            self.assertNotIn('Scan coverage: complete', summary)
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


def markdown_text(value, *, table=True):
    escaped = html.escape(' '.join(value.split()), quote=False)
    for char in '#\\`*_[]@':
        escaped = escaped.replace(char, f'&#{ord(char)};')
    return escaped.replace('|', '&#124;') if table else escaped


class GateTests(unittest.TestCase):
    def temporary_root(self, parent=None):
        temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(temporary.cleanup)
        return Path(temporary.name).resolve()

    def setUp(self):
        self.root = self.temporary_root()
        self.reports = self.root / 'reports'
        self.reports.mkdir()
        self.skill = self.root / 'skill'
        self.skill.mkdir()
        (self.skill / 'SKILL.md').touch()
        (self.skill / 'sample file.txt').touch()
        (self.skill / 'other.txt').touch()
        for args in (('init', '--quiet'), ('add', '.'),
                     ('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                      '-c', 'commit.gpgsign=false',
                      'commit', '--quiet', '-m', 'Fixture')):
            subprocess.run(['git', *args], cwd=self.skill, capture_output=True, check=True)

    def write(self, *, status='passed', incomplete=(), successful=None, base=BASE,
              finding_message='Check this line', score=None, finding_path='sample file.txt',
              finding_uri='sample%20file.txt', finding_line=3, category='SECURITY', check='check: example',
              independent_errors=0, independent_warnings=0, harness_skip=True,
              finding_content=None, finding_count=2, bandit_applicable=True, suggestion=None):
        passed = status == 'passed'
        quality_passed = status != 'failed'
        if score is None:
            score = 80 if quality_passed else 77.5
        quality = dict(overall_score=score, grade='B' if quality_passed else 'C', skill_name='hatch-pet',
                       dimensions={'correctness': dict(score=80, weight=0.25)})
        findings, sarif_results, rules, groups = [], [], [], []
        finding_validator = CODE_RISK if category == 'BANDIT' else SECURITY
        validator_id = finding_validator.replace(' ', '-')
        if status == 'failed':
            rule_id = validator_id + '/' + re.sub(r'[^A-Za-z0-9._/-]+', '-', check).strip('-')
            # The first high and INFO records share a finding ID but have
            # distinct locations. Further records exercise the display limit.
            for index in range(finding_count):
                located = index != 1
                severity, level = ('high', 'error') if located else ('info', 'note')
                metadata = {'detail': finding_message} if located else None
                message = finding_message if index < 2 else f'{finding_message} {index}'
                path, line = (finding_path, finding_line) if located else ('', None)
                content = finding_content if located else None
                finding_id, occurrence_id = f'F{max(1, index)}', f'O{index}'
                findings.append(dict(category=category, check_name=check, severity=severity, message=message,
                                     file_path=path, line_number=line, line_content=content, suggestion=suggestion,
                                     finding_id=finding_id, occurrence_id=occurrence_id, metadata=metadata))
                if located:
                    groups.append(dict(finding_id=finding_id, severity=severity, message=message, metadata=metadata,
                                       category=category, check_name=check, suggestion=suggestion,
                                       validators=[finding_validator], occurrences=[], occurrence_count=0))
                groups[-1]['occurrences'].append(dict(file_path=path, line_number=line,
                                                       occurrence_id=occurrence_id, validator=finding_validator))
                groups[-1]['occurrence_count'] += 1
                properties = dict(category=category, validator=finding_validator, checkName=check, severity=severity)
                if metadata:
                    properties['metadata'] = metadata
                sarif_message = message if located else f'{message} {SKILL_WIDE_NOTE}'
                location = dict(artifactLocation=dict(uri=finding_uri if located else 'SKILL.md'))
                if not located or finding_line is not None:
                    location['region'] = dict(startLine=int(finding_line) if located else 1)
                    if content:
                        location['region']['snippet'] = {'text': content}
                sarif_results.append(dict(ruleId=rule_id, level=level, message=dict(text=sarif_message),
                                          properties=properties, locations=[dict(physicalLocation=location)]))
                if suggestion:
                    sarif_results[-1]['message']['markdown'] = f'{sarif_message}\n\n**Suggestion:** {suggestion}'
            rules.append(dict(id=rule_id, name=check, shortDescription=dict(text=check),
                              defaultConfiguration=dict(level=sarif_results[-1]['level'])))
        for group in groups:
            group['occurrences'].sort(key=lambda occurrence: occurrence['file_path'])
        results = []
        for name, check_id in VALIDATORS:
            skipped = name == HARNESS and harness_skip
            scans = [tool for tool in incomplete if name == (CODE_RISK if tool in ('semgrep', 'bandit') else SECURITY)]
            records = findings if name == finding_validator else []
            outcome = ('failed' if records or (name == QUALITY and not quality_passed)
                       else 'incomplete' if scans else 'skipped' if skipped else 'passed')
            result = dict(validator=name, status=outcome, passed=outcome in ('passed', 'skipped'), skipped=skipped,
                          skip_reason='No supported skills or plugins found' if skipped else None,
                          incomplete_scans=scans, findings=records, legacy=dict(messages=[], errors=[], warnings=[]),
                          description='', success_details=[],
                          publication_evidence=dict(schema_version=1, producer='skillevaluator.tier1',
                                                    tier=1, check_id=check_id))
            scanner = {SECURITY: 'skillspector', CODE_RISK: 'bandit', 'Secrets Detection': 'gitleaks'}.get(name)
            if scanner and scanner not in scans and (name != CODE_RISK or bandit_applicable):
                result['scanners'] = {scanner: 'fixture-version'}
            if name == CODE_RISK and not bandit_applicable:
                result['legacy']['messages'] = ['Found 0 Python, 1 Shell, 0 JavaScript/TypeScript files']
            elif outcome == 'passed':
                result['success_details'] = [dict(check=scanner or check_id, message='Completed')]
            if name == SECURITY:
                result['legacy']['errors'] = ['Diagnostic'] * independent_errors
                result['legacy']['warnings'] = ['Coverage warning'] * independent_warnings
            result['summary'] = dict(checks_performed=len(result['success_details']), files_scanned=0,
                                     errors=len(result['legacy']['errors']), warnings=len(result['legacy']['warnings']),
                                     critical_count=0, high_count=len(groups) if records else 0, medium_count=0, low_count=0)
            if name == QUALITY:
                result['quality'] = quality
            results.append(result)
        unfinished = sum(bool(row['incomplete_scans']) for row in results)
        failures = sum(row['status'] == 'failed' for row in results)
        passes = sum(row['status'] == 'passed' for row in results)
        report_data = dict(version='1.5.0', overall_passed=passed, overall_status=status, incomplete_scans=list(incomplete),
                           total_skipped=int(harness_skip), total_advisory_skipped=0, total_errors=independent_errors,
                           total_warnings=independent_warnings,
                           severity_counts=dict(critical=0, high=len(groups), medium=0, low=0),
                           finding_counts=dict(unique_findings=len(groups), distinct_occurrences=len(findings),
                                               raw_occurrences=len(findings), duplicates_removed=0,
                                               occurrences_grouped=len(findings) - len(groups),
                                               raw_by_severity=dict(critical=0, high=len(groups), medium=0, low=0,
                                                                    info=int(bool(findings))),
                                               unique_by_severity=dict(critical=0, high=len(groups), medium=0, low=0, info=0)),
                           finding_groups=groups, message_counts=dict(independent_errors=independent_errors,
                                                                      independent_warnings=independent_warnings),
                           quality_summary=[quality], total_validators=len(results), results=results)
        for row in results:
            empty = dict(critical=0, high=0, medium=0, low=0, info=0)
            row['finding_counts'] = report_data['finding_counts'] if row['findings'] else dict(
                unique_findings=0, distinct_occurrences=0, raw_occurrences=0, duplicates_removed=0,
                occurrences_grouped=0, raw_by_severity=empty, unique_by_severity=empty)
        successful = not incomplete if successful is None else successful
        invocation = dict(executionSuccessful=successful)
        if incomplete:
            invocation['toolExecutionNotifications'] = [
                dict(descriptor=dict(id='incomplete/' + tool), level='error',
                     message=dict(text=tool + ' scan did not complete')) for tool in incomplete]
        sarif = {'version': '2.1.0', '$schema': SCHEMA, 'runs': [
            dict(tool=dict(driver=dict(name='SkillEvaluator', version='1.5.0', rules=rules)), properties=dict(status=status),
                 invocations=[invocation], results=sarif_results),
        ]}
        (self.reports / (base + '.json')).write_text(json.dumps(report_data), encoding='utf-8')
        (self.reports / (base + '.sarif.json')).write_text(json.dumps(sarif), encoding='utf-8')
        label = {'passed': '✅ PASSED', 'failed': '❌ FAILED', 'incomplete': '⚠️ INCOMPLETE'}.get(status, '❌ FAILED')
        issues = (f'{len(groups)} unique finding{"s" if len(groups) != 1 else ""} ({len(groups)} high) / '
                  f'{len(findings)} occurrences / {len(findings)} raw records' if findings else
                  '0 unique findings / 0 occurrences / 0 raw records')
        if independent_errors or independent_warnings:
            independent = ' and '.join(f'{count} {noun}' + ('s' if count != 1 else '')
                                       for count, noun in ((independent_errors, 'error'),
                                                           (independent_warnings, 'warning')) if count)
            issues = (f'{issues}; ' if findings else '') + independent + ' without a finding'
        reconciliation = []
        if groups:
            reconciliation = ['## Finding Reconciliation', '',
                              '| Finding ID | Severity | Finding | Occurrences | Validators |',
                              '|------------|----------|---------|-------------|------------|']
            for group in sorted(groups, key=lambda group: (-group['occurrence_count'], group['finding_id']))[:10]:
                message = markdown_text(group['message'])
                if int(group['finding_id'][1:]) >= 10 and finding_path and finding_line:
                    message += f'<br><code>{markdown_text(f"{finding_path}:{finding_line}")}</code>'
                reconciliation.append(f"| `{group['finding_id']}` | HIGH | {message} "
                                      f"| {group['occurrence_count']} | {finding_validator} |")
            if len(groups) > 10:
                reconciliation.append(f'| ... | | *{len(groups) - 10} more unique findings* | | |')
            reconciliation.append('')
        markdown = ['# SkillEvaluator Validation Report', '', f'**Status:** {label}', '', '## Summary', '',
                    '| Metric | Value |', '|--------|-------|', f'| Validator Results | {len(results)} |',
                    f'| Validators Run | {len(results) - int(harness_skip)} |', f'| ✅ Passed | {passes} |',
                    f'| ❌ Failed | {failures} |', f'| ⚠️ Incomplete | {unfinished} |',
                    *(['| ⏭️ Skipped | 1 |'] if harness_skip else []),
                    f'| Total Issues | {issues} |', '| Duplicate Occurrences Reconciled | 0 |', '',
                    *reconciliation, '## Quality Score', '',
                    '| Skill | Score | Grade | Type | Correctness | Discoverability | Reliability | Efficiency |',
                    '|-------|-------|-------|------|-------------|-----------------|-------------|------------|',
                    f'| hatch-pet | {score:.1f} | {quality["grade"]} | — | 80.0 | 0.0 | 0.0 | 0.0 |', '', '## Results', '']
        labels = {'failed': '❌', 'incomplete': '⚠️ INCOMPLETE', 'passed': '✅', 'skipped': '⏭️ SKIPPED'}
        for result in results:
            name = result['validator']
            grade = f' {quality["grade"]}' if name == QUALITY else ''
            markdown.extend([f"### {labels[result['status']]}{grade} {name}", ''])
            if name == QUALITY:
                markdown.extend([f'**Overall: {score:.1f}/100 (Grade:{grade})** | Skill Type: unknown', '',
                                 '| Dimension | Score | Weight |', '|-----------|-------|--------|',
                                 '| Correctness | 80.0 | 25% |', ''])
            if result['incomplete_scans']:
                markdown.extend(['**Incomplete scanners:** ' + ', '.join(result['incomplete_scans']), ''])
            if result['skipped']:
                markdown.append('- Skip reason: ' + result['skip_reason'])
            elif result['passed']:
                for detail in result['success_details']:
                    markdown.append(f"- [OK] **{detail['check']}**: Completed")
                markdown.extend('- ' + message for message in result['legacy']['messages'])
            else:
                counts = result['summary']
                markdown.extend([f"**{counts['errors']} errors, {counts['warnings']} warnings**", ''])
                if counts['errors']:
                    markdown.extend(['**Execution errors:**' if result['incomplete_scans'] else '**Errors:**', ''])
                    markdown.extend(['- ❌ Diagnostic'] * counts['errors'] + [''])
            if result['findings']:
                markdown.extend(self.markdown_findings(findings))
            if result['incomplete_scans'] and not result['legacy']['errors']:
                markdown.extend(['- ⚠️ Coverage warning'] * result['summary']['warnings'])
            markdown.append('')
        markdown.extend(['---', '*Generated by SkillEvaluator*'])
        markdown = '\n'.join(markdown)
        (self.reports / (base + '.md')).write_text(markdown, encoding='utf-8', errors='backslashreplace')

    @staticmethod
    def markdown_findings(findings):
        table = ['| Severity | Issue | Location |', '|----------|-------|----------|']
        details = ['<details>', '<summary>View Details</summary>', '']
        for number, finding in enumerate(findings[:10], 1):
            location = finding['file_path']
            if finding['line_number']:
                location += f":{finding['line_number']}"
            severity = '[HIGH] HIGH' if finding['severity'] == 'high' else '[INFO] INFO'
            message = '<br>'.join(markdown_text(line) for line in finding['message'].splitlines())
            cell = re.sub(r'[\ud800-\udfff]', ' ', location)
            table.append(f'| {severity} | {message} | <code>{html.escape(cell, quote=False)}</code> |')
            details.extend([f"**{number}. {markdown_text(finding['message'], table=False)}**", f"- File: `{location}`",
                            f"- Check: `{finding['check_name']}`", f"- Finding ID: `{finding['finding_id']}`",
                            f"- Occurrence ID: `{finding['occurrence_id']}`"])
            if content := finding['line_content']:
                details.append(f"- Content: `{content}`")
            if suggestion := finding['suggestion']:
                details.append(f'- Fix: {suggestion}')
            details.append('')
        if len(findings) > 10:
            table.append(f'| ... | *{len(findings) - 10} more issues* | |')
            details.extend([f'*... and {len(findings) - 10} more issues*', ''])
        return [*table, '', *details, '</details>', '']

    def edit_markdown(self, change):
        path = self.reports / (BASE + '.md')
        path.write_text(change(path.read_text(encoding='utf-8')), encoding='utf-8')

    def result(self, report_data, name=SECURITY):
        return next(result for result in report_data['results'] if result['validator'] == name)

    def edit_json(self, suffix, change):
        path = self.reports / (BASE + suffix)
        data = json.loads(path.read_text(encoding='utf-8'))
        change(data)
        path.write_text(json.dumps(data), encoding='utf-8')

    def gate(self, status, mode='advisory', *, minimum='80'):
        summary = self.root / 'summary'
        summary.write_text('', encoding='utf-8')
        output = self.root / 'output'
        output.write_text('', encoding='utf-8')
        result = subprocess.run([sys.executable, '-I', str(GATE), str(self.reports), status, mode, str(self.root / 'public')],
                                env={**os.environ, 'GITHUB_STEP_SUMMARY': str(summary),
                                     'GITHUB_OUTPUT': str(output), 'TIER1_MIN_SCORE': minimum},
                                cwd=self.skill, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.stderr, '')
        return result.returncode, summary.read_text(encoding='utf-8')

    def test_pass_is_green_in_both_modes(self):
        self.write()
        for mode in ('advisory', 'enforce'):
            with self.subTest(mode=mode):
                code, summary = self.gate('0', mode)
                self.assertEqual(code, 0)
                self.assertIn(f'passed ({mode})', summary)

    def test_tier1_lineup_and_required_outcomes_agree_with_the_verdict(self):
        for case in ('missing', 'duplicate', 'failed', 'skipped', 'incomplete', 'contradictory flag', 'wrong producer'):
            with self.subTest(case=case):
                self.write()
                heading = f'### ✅ {SECURITY}\n'
                passed_body = heading + '\n- [OK] **skillspector**: Completed\n\n'
                if case == 'missing':
                    def omit(report_data):
                        report_data['results'].remove(self.result(report_data))
                        report_data['total_validators'] -= 1

                    self.edit_json('.json', omit)
                    self.edit_markdown(lambda text: text.replace(passed_body, '')
                                       .replace('Validator Results | 12', 'Validator Results | 11')
                                       .replace('Validators Run | 11', 'Validators Run | 10')
                                       .replace('✅ Passed | 11', '✅ Passed | 10'))
                elif case == 'duplicate':
                    self.edit_json('.json', lambda report_data: self.result(report_data).update(validator=CODE_RISK))
                    self.edit_markdown(lambda text: text.replace(heading, f'### ✅ {CODE_RISK}\n'))
                else:
                    fields, replacement = {
                        'failed': (dict(status='failed', passed=False), f'### ❌ {SECURITY}\n'),
                        'skipped': (dict(status='skipped', skipped=True, skip_reason='skipped with --skip'),
                                    f'### ⏭️ SKIPPED {SECURITY}\n\n- Skip reason: skipped with --skip\n'),
                        'incomplete': (dict(status='incomplete', passed=False), f'### ⚠️ INCOMPLETE {SECURITY}\n'),
                        'contradictory flag': (dict(passed=False), heading),
                        'wrong producer': (dict(publication_evidence=None), heading),
                    }[case]
                    self.edit_json('.json', lambda report_data: self.result(report_data).update(fields))
                    if case in ('failed', 'incomplete'):
                        label = '❌ Failed' if case == 'failed' else '⚠️ Incomplete'
                        self.edit_markdown(lambda text: text.replace(passed_body, replacement + '\n**0 errors, 0 warnings**\n\n\n')
                                           .replace('✅ Passed | 11', '✅ Passed | 10')
                                           .replace(f'{label} | 0', f'{label} | 1'))
                    elif case == 'skipped':
                        self.edit_markdown(lambda text: text.replace(passed_body, replacement + '\n')
                                           .replace('✅ Passed | 11', '✅ Passed | 10')
                                           .replace('Validators Run | 11', 'Validators Run | 10')
                                           .replace('⏭️ Skipped | 1', '⏭️ Skipped | 2'))
                for mode in ('advisory', 'enforce'):
                    self.assertEqual(self.gate('0', mode), (2, ''))
                    self.assertEqual((self.root / 'output').read_text(encoding='utf-8'), '')

    def test_passing_external_checks_require_completion_receipts(self):
        for name in (SECURITY, CODE_RISK, 'Secrets Detection'):
            with self.subTest(validator=name):
                self.write()
                self.edit_json('.json', lambda report_data: self.result(report_data, name).pop('scanners'))
                self.assertEqual(self.gate('0', 'enforce'), (2, ''))

        self.write(harness_skip=False, bandit_applicable=False)
        self.assertEqual(self.gate('0', 'enforce')[0], 0)

    def test_failed_verdict_blocks_only_when_enforced(self):
        self.write(status='failed')
        code, summary = self.gate('1')
        self.assertEqual(code, 0)
        self.assertIn('| 77.5 | 0 | 1 | 0 | 0 |', summary)
        self.assertEqual(self.gate('1', 'enforce')[0], 1)

    def assert_withheld(self, status):
        for mode in ('advisory', 'enforce'):
            with self.subTest(mode=mode):
                self.assertEqual(self.gate(status, mode), (2, ''))
                self.assertEqual((self.root / 'output').read_text(encoding='utf-8'), '')

    def test_validator_work_and_status_must_agree(self):
        def no_work(data):
            row = self.result(data)
            row['summary']['checks_performed'] = 0
            row['success_details'].clear()

        cases = {
            'empty work': no_work,
            'unreported gap': lambda data: self.result(data).update(reported_incomplete_scans=['skillspector']),
            'skipped with gate failure': lambda data: self.result(data, HARNESS).update(gate_failures=['failed']),
            'skipped with work': lambda data: self.result(data, HARNESS)['summary'].update(checks_performed=1),
            'missing summary': lambda data: self.result(data).pop('summary'),
            'nonempty errors': lambda data: self.result(data)['legacy'].update(errors=['failed']),
            'wrong severity': lambda data: self.result(data)['summary'].update(high_count=1),
            'wrong raw count': lambda data: self.result(data)['finding_counts'].update(raw_occurrences=1),
            'wrong raw severity': lambda data: data['finding_counts']['raw_by_severity'].update(info=1),
            'boolean tier': lambda data: self.result(data)['publication_evidence'].update(tier=True),
            'wrong skip count': lambda data: data.update(total_skipped=0),
        }
        for case, change in cases.items():
            with self.subTest(case=case):
                self.write()
                self.edit_json('.json', change)
                if case == 'empty work':
                    self.edit_markdown(lambda md: md.replace('- [OK] **skillspector**: Completed', '- All checks passed'))
                self.assert_withheld('0')
        for status in ('failed', 'incomplete'):
            with self.subTest(status=status):
                self.write(status=status, incomplete=['skillspector'])
                self.edit_json('.json', lambda data: self.result(data).update(passed=True))
                self.assert_withheld('1')

    def test_complete_markdown_requires_summary_and_each_validator_body(self):
        for status, before, after in (
            ('passed', '| Validators Run | 11 |', '| Validators Run | 12 |'),
            ('passed', '| ✅ Passed | 11 |', '| ✅ Passed | 1 |'),
            ('passed', '| ❌ Failed | 0 |', '| ❌ Failed | 1 |'),
            ('passed', '| ⏭️ Skipped | 1 |', ''),
            ('passed', '- [OK] **skillspector**: Completed', ''),
            ('passed', '**Overall: 80.0/100', '**Overall: 89.0/100'),
            ('passed', '| Correctness | 80.0 |', '| Correctness | 79.0 |'),
            ('failed', '**1 errors, 0 warnings**', '**0 errors, 0 warnings**'),
            ('failed', '- ❌ Diagnostic', ''),
            ('incomplete', '- ⚠️ Coverage warning', ''),
        ):
            with self.subTest(before=before):
                self.write(status=status, independent_errors=int(status == 'failed'),
                           independent_warnings=int(status == 'incomplete'),
                           incomplete=['skillspector'] if status == 'incomplete' else [])
                original = (self.reports / (BASE + '.md')).read_text(encoding='utf-8')
                self.assertIn(before, original)
                self.edit_markdown(lambda md: md.replace(before, after))
                self.assert_withheld('0' if status == 'passed' else '1')
        self.write(status='incomplete', incomplete=['skillspector'])
        self.edit_markdown(lambda md: md.replace('**Incomplete scanners:** skillspector\n\n', '')
                           .replace('### ✅ PII Scan\n\n', '### ✅ PII Scan\n\n**Incomplete scanners:** skillspector\n\n'))
        self.assert_withheld('1')

    def test_sarif_version_scanner_notifications_and_suggestions(self):
        for change in (
            lambda run: run['tool']['driver'].update(version='1.4.0'),
            lambda run: run['invocations'][0].pop('toolExecutionNotifications'),
            lambda run: run['invocations'][0]['toolExecutionNotifications'][0]['descriptor'].update(id='incomplete/other'),
            lambda run: run['results'][0]['message'].update(markdown='Different advice'),
            lambda run: run['results'][0]['message'].pop('markdown'),
        ):
            with self.subTest(change=change):
                self.write(status='failed', incomplete=['skillspector'], suggestion='Check this file')
                self.assertEqual(self.gate('1')[0], 0)
                self.edit_json('.sarif.json', lambda data: change(data['runs'][0]))
                self.assert_withheld('1')

    def test_reconciliation_is_derived_from_reported_locations(self):
        for change in (
            lambda group: group['occurrences'][1].update(line_number=99),
            lambda group: group['occurrences'][1].update(file_path='other.txt'),
            lambda group: group['occurrences'][0].update(validator=QUALITY),
            lambda group: group.update(check_name='other'),
        ):
            with self.subTest(change=change):
                self.write(status='failed')
                self.edit_json('.json', lambda data: change(data['finding_groups'][0]))
                self.assert_withheld('1')
        self.write(status='failed')
        self.edit_json('.json', lambda data: data['finding_counts'].update(duplicates_removed=1))
        self.edit_markdown(lambda md: md.replace('Reconciled | 0', 'Reconciled | 1'))
        self.assert_withheld('1')

    def test_folded_locations_count_once_and_stay_private(self):
        self.write(status='failed', category='PII', check='emails')
        locations = [dict(file='sample file.txt', line=3), dict(file='other.txt', line=8),
                     dict(file='other.txt', line=8)]

        def fold(data):
            row = self.result(data)
            row['findings'][0]['metadata']['occurrences'] = locations
            for record in (data, row):
                record['finding_counts'].update(distinct_occurrences=3, occurrences_grouped=2, duplicates_removed=1)
            group = data['finding_groups'][0]
            group['metadata']['occurrences'] = locations
            group['occurrence_count'] = 3
            group['occurrences'].insert(1, dict(occurrence_id='SEO-77b209e491a28adac5e0', validator=SECURITY,
                                                file_path='other.txt', line_number=8))

        self.edit_json('.json', fold)
        self.edit_json('.sarif.json', lambda doc: doc['runs'][0]['results'][0]['properties']['metadata'].update(
            occurrences=locations))
        self.edit_markdown(lambda md: md.replace('Reconciled | 0', 'Reconciled | 1').replace(
            '2 occurrences', '3 occurrences').replace(' | 2 | Security Scan |', ' | 3 | Security Scan |'))
        self.assertEqual(self.gate('1')[0], 0)
        public = (self.root / 'public' / 'findings.json').read_text(encoding='utf-8')
        for key in ('other.txt', 'file_index', 'line', 'occurrences'):
            self.assertNotIn(key, public)
        self.edit_json('.json', lambda data: data['finding_groups'][0]['occurrences'][1].update(line_number=9))
        self.assert_withheld('1')

    def test_passing_quality_still_needs_minimum_when_another_check_is_incomplete(self):
        self.write(status='incomplete', incomplete=['skillspector'], score=79)
        self.assert_withheld('1')

    def test_report_with_a_heading_in_a_source_snippet(self):
        self.write(status='failed', finding_content='source\n### ✅ another\n## Results\nexample')
        self.assertEqual(self.gate('1')[0], 0)

    def test_ambiguous_output_sets_and_duplicate_fields_are_rejected(self):
        self.write()
        for suffix in ('.json', '.md'):
            extra = self.reports / (BASE + '-orphan' + suffix)
            extra.touch()
            with self.subTest(orphan=suffix):
                self.assert_withheld('0')
            extra.unlink()
        for suffix in ('.json', '.sarif.json'):
            self.write()
            path = self.reports / (BASE + suffix)
            path.write_text('{"version":"wrong",' + path.read_text(encoding='utf-8')[1:], encoding='utf-8')
            with self.subTest(duplicate=suffix):
                self.assert_withheld('0')

    def test_incomplete_scan_is_named_and_blocks_only_when_enforced(self):
        self.write(status='failed', incomplete=['skillspector'])
        for mode, expected in (('advisory', 0), ('enforce', 1)):
            with self.subTest(mode=mode):
                code, summary = self.gate('1', mode)
                self.assertEqual(code, expected)
                self.assertIn('Incomplete scanners: 1', summary)

    def test_missing_scanner_is_reported_as_not_scanned(self):
        # Even leftover passing reports must not turn a skipped scan into a pass.
        self.write()
        for mode, expected in (('advisory', 0), ('enforce', 1)):
            with self.subTest(mode=mode):
                code, summary = self.gate('unavailable', mode)
                self.assertEqual(code, expected)
                self.assertIn(f'NOT SCANNED ({mode})', summary)
                self.assertIn('not a pass', summary)
                self.assertNotIn('passed', summary)

    def test_missing_or_contradictory_evidence_fails_even_when_advisory(self):
        def without(suffix):
            self.write(status='failed')
            (self.reports / (BASE + suffix)).unlink()

        def broken_json():
            self.write(status='failed')
            (self.reports / (BASE + '.json')).write_text('{', encoding='utf-8')

        def second_report():
            self.write(status='failed')
            self.write(status='failed', base=BASE + '-2')

        cases = {
            'crash without reports': (lambda: None, '1'),
            'scanner killed': (lambda: self.write(status='failed'), '137'),
            'no exit status': (lambda: self.write(), ''),
            'no JSON': (lambda: without('.json'), '1'),
            'no Markdown': (lambda: without('.md'), '1'),
            'no SARIF': (lambda: without('.sarif.json'), '1'),
            'broken JSON': (broken_json, '1'),
            'two reports': (second_report, '1'),
            'pass with exit 1': (lambda: self.write(), '1'),
            'failure with exit 0': (lambda: self.write(status='failed'), '0'),
            'pass with an incomplete scan': (lambda: self.write(incomplete=['bandit']), '0'),
            'SARIF disagrees': (lambda: self.write(status='failed', successful=False), '1'),
        }
        for name, (prepare, status) in cases.items():
            with self.subTest(name):
                for path in self.reports.iterdir():
                    path.unlink()
                prepare()
                self.assertEqual(self.gate(status), (2, ''))

    def test_malformed_reports_are_rejected(self):
        cases = [
            lambda: (self.reports / (BASE + '.md')).write_text('# SkillEvaluator Validation Report\n', encoding='utf-8'),
            lambda: (self.reports / (BASE + '.md')).write_text('# SkillEvaluator Validation Report\n\n**Status:** ❌ FAILED\n\n## Summary\n\n## Results\n', encoding='utf-8'),
            lambda: self.edit_json('.sarif.json', lambda x: x['runs'][0].pop('tool')),
            lambda: self.edit_json('.sarif.json', lambda x: x['runs'][0].update(results=[{}])),
            lambda: self.edit_json('.json', lambda x: x.update(overall_status='unexpected')),
            lambda: (self.reports / (BASE + '.md')).write_text('# SkillEvaluator Validation Report\n\n**Status:** ✅ PASSED\n\n## Summary\n\n## Results\n', encoding='utf-8'),
        ]
        for change in cases:
            with self.subTest(change=change):
                self.write(status='failed', incomplete=['skillspector'])
                change()
                self.assertEqual(self.gate('1')[0], 2)

    def test_incomplete_verdict_is_accepted(self):
        # One incomplete validator can represent more than one unfinished scanner.
        self.write(status='incomplete', incomplete=['bandit', 'semgrep'])
        code, summary = self.gate('1')
        self.assertEqual(code, 0)
        self.assertIn('Incomplete scanners: 2', summary)

    def test_markdown_requires_all_results_and_footer(self):
        self.write()
        path = self.reports / (BASE + '.md')
        original = path.read_text(encoding='utf-8')
        self.assertEqual(self.gate('0', 'enforce')[0], 0)
        partial = original.split(f'### ✅ B {QUALITY}')[0]
        cases = [
            partial,
            partial + '\n---\n*Generated by SkillEvaluator*',
            original.rsplit('\n---\n', 1)[0],
            original.replace('| Validator Results | 12 |', '| Validator Results | 11 |'),
            original.replace('| Validator Results | 12 |', '| Validator Results | 12 |\n| Validator Results | 12 |'),
        ]
        for text in cases:
            for mode in ('advisory', 'enforce'):
                with self.subTest(text=text, mode=mode):
                    path.write_text(text, encoding='utf-8')
                    self.assertEqual(self.gate('0', mode), (2, ''))

    def test_pass_requires_a_valid_score_at_the_configured_minimum(self):
        for mode in ('advisory', 'enforce'):
            self.write()
            with self.subTest(mode=mode, minimum='81'):
                self.assertEqual(self.gate('0', mode, minimum='81'), (2, ''))
                self.assertEqual(self.gate('0', mode, minimum='79')[0], 0)
            for score in (None, 77.5, '80', True, float('nan'), float('inf'), -1, 101, 10 ** 400):
                with self.subTest(mode=mode, score=score):
                    self.write()
                    self.edit_json('.json', lambda report_data: report_data['quality_summary'][0].update(overall_score=score))
                    self.assertEqual(self.gate('0', mode), (2, ''))
            with self.subTest(mode=mode, score='missing field'):
                self.write()
                self.edit_json('.json', lambda report_data: report_data['quality_summary'][0].pop('overall_score'))
                self.assertEqual(self.gate('0', mode), (2, ''))

    def test_markdown_outcomes_and_incomplete_count_agree_with_json(self):
        cases = (
            ('passed', (), f'✅ {SECURITY}', f'❌ {SECURITY}'),
            ('passed', (), f'⏭️ SKIPPED {HARNESS}', f'✅ {HARNESS}'),
            ('failed', ('skillspector',), f'❌ C {QUALITY}', f'❌ C {SECURITY}'),
            ('failed', ('skillspector',), '| ⚠️ Incomplete | 1 |', '| ⚠️ Incomplete | 0 |'),
            ('incomplete', ('skillspector',), f'⚠️ INCOMPLETE {SECURITY}', f'❌ {SECURITY}'),
        )
        path = self.reports / (BASE + '.md')
        for status, incomplete, original, changed in cases:
            self.write(status=status, incomplete=incomplete)
            markdown = path.read_text(encoding='utf-8')
            self.assertIn(original, markdown)
            path.write_text(markdown.replace(original, changed), encoding='utf-8')
            for mode in ('advisory', 'enforce'):
                with self.subTest(mode=mode, status=status, changed=changed):
                    self.assertEqual(self.gate('0' if status == 'passed' else '1', mode), (2, ''))

    def test_markdown_score_agrees_at_export_precision(self):
        self.write(score=80.04)
        self.assertEqual(self.gate('0', 'enforce')[0], 0)
        path = self.reports / (BASE + '.md')
        markdown = path.read_text(encoding='utf-8')
        for row in ('| hatch-pet | 89.0 | B |', '| hatch-pet | 80.04 | B |', '| hatch-pet | N/A | B |'):
            path.write_text(markdown.replace('| hatch-pet | 80.0 | B |', row), encoding='utf-8')
            for mode in ('advisory', 'enforce'):
                with self.subTest(mode=mode, row=row):
                    self.assertEqual(self.gate('0', mode), (2, ''))

    def test_markdown_finding_totals_agree_with_json(self):
        self.write(status='failed', independent_errors=1, independent_warnings=2)
        self.assertEqual(self.gate('1')[0], 0)
        path = self.reports / (BASE + '.md')
        markdown = path.read_text(encoding='utf-8')
        for original, changed in (('1 unique finding', '2 unique findings'),
                                  ('1 high', '1 medium'),
                                  ('2 occurrences', '3 occurrences'),
                                  ('2 raw records', '1 raw record'),
                                  ('2 warnings', '1 warning'),
                                  ('Reconciled | 0', 'Reconciled | 1'),
                                  ('| Total Issues |', '| Other |')):
            path.write_text(markdown.replace(original, changed), encoding='utf-8')
            for mode in ('advisory', 'enforce'):
                with self.subTest(mode=mode, changed=changed):
                    self.assertEqual(self.gate('1', mode), (2, ''))
        self.write(status='incomplete', incomplete=['skillspector'], independent_warnings=1)
        self.assertEqual(self.gate('1')[0], 0)

    def test_markdown_requires_reconciled_rows_and_validator_findings(self):
        self.write(status='failed', finding_message='Check [this] | <line>\nagain@here', finding_count=12)
        path = self.reports / (BASE + '.md')
        original = path.read_text(encoding='utf-8')
        self.assertEqual(self.gate('1')[0], 0)
        self.assertIn('2 more issues', original)
        self.assertIn('1 more unique findings', original)
        cases = {
            'missing reconciliation section': re.sub(r'(?s)## Finding Reconciliation.*?(?=## Quality Score)', '', original),
            'missing reconciliation row': re.sub(r'(?m)^\| `F1`.*\n', '', original),
            'wrong reconciliation count': original.replace(' | 2 | Security Scan |', ' | 1 | Security Scan |'),
            'wrong reconciliation remainder': original.replace('1 more unique findings', '2 more unique findings'),
            'wrong reconciliation fallback location': original.replace('sample file.txt:3</code>',
                                                                       'other.txt:3</code>', 1),
            'missing validator row': re.sub(r'(?m)^\| \[INFO\].*\n', '', original),
            'wrong validator message': original.replace('<br>again&#64;here', '<br>changed', 1),
            'wrong validator remainder': original.replace('2 more issues', '3 more issues'),
            'missing details': re.sub(r'(?s)<details>.*?</details>\n', '', original),
            'wrong detail rule': original.replace('- Check: `check: example`', '- Check: `other`', 1),
            'wrong detail ID': original.replace('- Occurrence ID: `O0`', '- Occurrence ID: `other`', 1),
        }
        for case, modified in cases.items():
            with self.subTest(case=case):
                self.assertNotEqual(modified, original)
                path.write_text(modified, encoding='utf-8')
                for mode in ('advisory', 'enforce'):
                    self.assertEqual(self.gate('1', mode), (2, ''))
                    self.assertEqual((self.root / 'output').read_text(encoding='utf-8'), '')

    def test_markdown_details_preserve_exported_surrogate_escapes(self):
        # Raw snippets can contain undecodable bytes on every platform.
        paths = {'finding_path': 'file-\udcff.txt', 'finding_uri': 'file-%FF.txt'} if os.sep == '/' else {}
        self.write(status='failed', finding_content='bytes-\udcff', **paths)
        self.assertEqual(self.gate('1')[0], 0)
        self.edit_markdown(lambda text: text.replace(r'bytes-\udcff', 'changed'))
        self.assertEqual(self.gate('1'), (2, ''))

    def test_sarif_rules_and_results_agree_with_json_findings(self):
        cases = {
            'empty results': lambda run: run['results'].clear(),
            'missing info result': lambda run: run['results'].pop(),
            'duplicate result': lambda run: run['results'].__setitem__(1, run['results'][0]),
            'wrong result rule': lambda run: run['results'][0].update(ruleId='Security-Scan/other'),
            'wrong severity': lambda run: run['results'][0]['properties'].update(severity='critical'),
            'wrong result level': lambda run: run['results'][0].update(level='note'),
            'wrong message': lambda run: run['results'][0]['message'].update(text='Different finding'),
            'missing rule': lambda run: run['tool']['driver']['rules'].clear(),
            'wrong rule level': lambda run: run['tool']['driver']['rules'][0]['defaultConfiguration'].update(level='error'),
        }
        for name, change in cases.items():
            self.write(status='failed')
            self.edit_json('.sarif.json', lambda report_data: change(report_data['runs'][0]))
            for mode in ('advisory', 'enforce'):
                with self.subTest(mode=mode, case=name):
                    self.assertEqual(self.gate('1', mode), (2, ''))

    def test_sarif_locations_agree_with_json_even_when_messages_match(self):
        cases = {
            'wrong file': [{'physicalLocation': {'artifactLocation': {'uri': 'other.txt'},
                                                 'region': {'startLine': 3}}}],
            'wrong line': [{'physicalLocation': {'artifactLocation': {'uri': 'sample%20file.txt'},
                                                 'region': {'startLine': 99}}}],
            'missing region': [{'physicalLocation': {'artifactLocation': {'uri': 'sample%20file.txt'}}}],
            'malformed location': [{'physicalLocation': None}],
            'empty locations': [],
        }
        for name, locations in cases.items():
            self.write(status='failed')
            self.edit_json('.sarif.json', lambda document: document['runs'][0]['results'][0].update(locations=locations))
            for mode in ('advisory', 'enforce'):
                with self.subTest(mode=mode, case=name):
                    self.assertEqual(self.gate('1', mode), (2, ''))

    def test_sarif_uses_exporter_path_and_line_encoding(self):
        outside = self.root / 'outside @ file.txt'
        for path, uri, line in (('nested\\café #%.md', 'nested/caf%C3%A9%20%23%25.md', '3'),
                                ('notes:v2.md', './notes:v2.md', None),
                                (str(self.skill / 'sample file.txt'), 'sample%20file.txt', 3),
                                (str(outside), self.outside_uri(outside), 2)):
            with self.subTest(path=path, line=line):
                self.write(status='failed', finding_path=path, finding_uri=uri, finding_line=line)
                self.assertEqual(self.gate('1')[0], 0)

    @staticmethod
    def outside_uri(path):
        # The SARIF exporter leaves @ and : in the path component unescaped.
        uri = urlsplit(path.as_uri())
        return uri._replace(path=uri.path.replace('%40', '@').replace('%3A', ':')).geturl()

    def check_outside_file_under_alias(self):
        parent = self.root / 'parent'
        parent.mkdir()
        alias = self.root / 'alias'
        try:
            alias.symlink_to(parent, target_is_directory=True)
        except OSError:
            # Windows runners without symlink privileges still exercise path normalization.
            alias = parent / '..' / parent.name
        outside = self.temporary_root(alias) / 'outside file.txt'
        self.write(status='failed', finding_path=str(outside), finding_uri=self.outside_uri(outside))
        self.assertEqual(self.gate('1')[0], 0)

    def test_sarif_outside_file_under_symlinked_temp_directory(self):
        self.check_outside_file_under_alias()

    def test_outside_file_without_symlink_privileges(self):
        with patch.object(Path, 'symlink_to', side_effect=PermissionError):
            self.check_outside_file_under_alias()

    def test_sarif_manifest_anchor_is_required_only_for_skill_wide_findings(self):
        self.write(status='failed')
        def use_dot(data):
            self.result(data)['findings'][1].update(file_path='.')
            data['finding_groups'][0]['occurrences'][0].update(file_path='.')

        self.edit_json('.json', use_dot)
        self.edit_markdown(lambda text: text.replace('<code></code>', '<code>.</code>').replace('- File: ``', '- File: `.`'))
        self.assertEqual(self.gate('1')[0], 0)

        def edit_anchor(document, **fields):
            location = document['runs'][0]['results'][1]['locations'][0]['physicalLocation']
            location.update(fields)

        self.edit_json('.sarif.json', lambda document: edit_anchor(document, artifactLocation={'uri': 'other/SKILL.md'}))
        self.assertEqual(self.gate('1'), (2, ''))
        self.write(status='failed')
        self.edit_json('.sarif.json', lambda document: edit_anchor(document, region={'startLine': True}))
        self.assertEqual(self.gate('1'), (2, ''))
        self.edit_json('.json', lambda report_data: self.result(report_data)['findings'][1].update(file_path='other.txt'))
        self.edit_json('.sarif.json', lambda document: edit_anchor(document, region={'startLine': 1}))
        self.assertEqual(self.gate('1'), (2, ''))

    def test_skill_wide_location_falls_back_to_the_root_without_a_manifest(self):
        (self.skill / 'SKILL.md').unlink()
        self.write(status='failed')

        def use_root(document):
            result = document['runs'][0]['results'][1]
            result['message']['text'] = 'Check this line'
            result['locations'] = [{'physicalLocation': {'artifactLocation': {'uri': '.'}}}]

        self.edit_json('.sarif.json', use_root)
        self.assertEqual(self.gate('1')[0], 0)

    def test_json_finding_totals_agree_with_the_finding_records(self):
        self.write(status='failed')
        self.edit_json('.json', lambda report_data: self.result(report_data)['findings'].clear())

        def clear_sarif_evidence(document):
            run = document['runs'][0]
            run['tool']['driver']['rules'].clear()
            run['results'].clear()

        self.edit_json('.sarif.json', clear_sarif_evidence)
        for mode in ('advisory', 'enforce'):
            with self.subTest(mode=mode):
                self.assertEqual(self.gate('1', mode), (2, ''))

    def test_raw_finding_total_includes_informational_records(self):
        self.write(status='failed')
        self.edit_json('.json', lambda report_data: report_data['finding_counts'].update(raw_occurrences=1))
        path = self.reports / (BASE + '.md')
        path.write_text(path.read_text(encoding='utf-8').replace('2 raw records', '1 raw record'), encoding='utf-8')
        self.assertEqual(self.gate('1'), (2, ''))

    def test_public_bundle_excludes_finding_text_private_locations_and_log(self):
        email = 'person@example.invalid'
        self.write(status='failed', finding_message=email, finding_path=email + '.txt',
                   finding_uri=email + '.txt', check=email, category=email, finding_content=email)
        for suffix in ('.json', '.sarif.json'):
            self.edit_json(suffix, lambda data: data.update(finding_metadata={'message': email, 'nested': [email]}))
        (self.reports / 'console.log').write_text(email, encoding='utf-8')
        code, summary = self.gate('1')
        self.assertEqual(code, 0)
        public = self.root / 'public'
        self.assertEqual({p.name for p in public.iterdir()}, {'summary.json', 'summary.md', 'findings.json'})
        self.assertIn('`findings.json`', summary)
        self.assertIn('git ls-tree -rz --name-only <revision>', summary)
        self.assertNotIn(email, summary)
        for path in public.iterdir():
            self.assertNotIn(email, path.read_text(encoding='utf-8'))
        index = json.loads((public / 'findings.json').read_text(encoding='utf-8'))
        self.assertEqual(index['findings'], [{'category': 'other', 'severity': severity}
                                             for severity in ('high', 'info')])

    def test_public_index_distinguishes_equal_severity_findings_at_different_sources(self):
        self.write(status='failed')
        self.assertEqual(self.gate('1')[0], 0)
        public = self.root / 'public'
        index = public / 'findings.json'
        first = json.loads(index.read_text(encoding='utf-8'))
        summary = (public / 'summary.json').read_bytes()
        self.write(status='failed', finding_path='other.txt', finding_uri='other.txt')
        self.assertEqual(self.gate('1')[0], 0)
        second = json.loads(index.read_text(encoding='utf-8'))
        self.assertEqual((public / 'summary.json').read_bytes(), summary)
        tree = subprocess.check_output(['git', 'ls-tree', '-rz', '--name-only', first['revision']],
                                       cwd=self.skill).split(b'\0')
        for report_data, name in ((first, b'sample file.txt'), (second, b'other.txt')):
            high, info = report_data['findings']
            self.assertEqual((high['severity'], tree[high['file_index']], high['line']), ('high', name, 3))
            self.assertEqual(info, {'category': 'SECURITY', 'severity': 'info'})

    def test_public_index_distinguishes_reviewed_rules_at_the_same_source(self):
        public = self.root / 'public'
        private = 'person@example.invalid'
        cases = {
            'BANDIT': (f'B307:{private}', 'B307', f'B602:{private}', 'B602', f'B999:{private}'),
            'SECURITY': (f'{private} (P1)', 'P1', f'{private} (P2)', 'P2', f'{private} (ZZ99)'),
        }
        for category, (first, first_id, second, second_id, unknown) in cases.items():
            with self.subTest(category=category):
                entries = []
                summaries = []
                for check, expected in ((first, first_id), (second, second_id), (unknown, None)):
                    self.write(status='failed', category=category, check=check, finding_message=private)
                    self.assertEqual(self.gate('1')[0], 0)
                    data = (public / 'findings.json').read_text(encoding='utf-8')
                    self.assertNotIn(private, data)
                    entries.append(json.loads(data)['findings'][0])
                    summaries.append((public / 'summary.json').read_bytes())
                    self.assertEqual(entries[-1].pop('check', None), expected)
                self.assertEqual(entries[0], entries[1])
                self.assertEqual(summaries[0], summaries[1])

    def test_public_index_uses_reviewed_check_names_and_hides_sensitive_coordinates(self):
        public = self.root / 'public'
        cases = (('PII', 'emails', 'emails'), ('SECRET', 'example-credential', None),
                 ('SCRIPT_LINT', 'magic_numbers', 'magic_numbers'))
        for category, check, public_check in cases:
            with self.subTest(category=category):
                self.write(status='failed', category=category, check=check)
                self.assertEqual(self.gate('1')[0], 0)
                high = json.loads((public / 'findings.json').read_text(encoding='utf-8'))['findings'][0]
                self.assertEqual(high.get('check'), public_check)
                self.assertEqual('file_index' in high, category == 'SCRIPT_LINT')
                self.assertEqual('line' in high, category == 'SCRIPT_LINT')
        self.write(status='failed', category='SCRIPT_LINT', check='magic_numbers',
                   finding_path='untracked.py', finding_uri='untracked.py')
        self.assertEqual(self.gate('1')[0], 0)
        high = json.loads((public / 'findings.json').read_text(encoding='utf-8'))['findings'][0]
        self.assertEqual(high, {'category': 'SCRIPT_LINT', 'severity': 'high', 'check': 'magic_numbers'})

    def test_public_bundle_is_ready_only_after_an_accepted_report(self):
        output = self.root / 'output'
        self.write(status='failed')
        self.assertEqual(self.gate('1', 'enforce')[0], 1)
        self.assertEqual(output.read_text(encoding='utf-8'), 'bundle_ready=true\n')
        for status in ('137', 'unavailable'):
            with self.subTest(status=status):
                self.gate(status)
                self.assertEqual(output.read_text(encoding='utf-8'), '')

    def test_unknown_mode_fails(self):
        self.write()
        self.assertEqual(self.gate('0', 'advisroy')[0], 2)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.text = WORKFLOW.read_text(encoding='utf-8')

    def test_scan_uses_the_installed_skill_name(self):
        name = re.search(r'(?m)^name: (\S+)$', (ROOT / 'SKILL.md').read_text(encoding='utf-8')).group(1)
        self.assertEqual(re.findall(r'(?m)^  SKILL_NAME: (\S+)$', self.text), [name])

    def test_scan_is_keyless_and_pinned(self):
        self.assertNotIn('secrets.', self.text)
        self.assertNotIn('pull_request_target', self.text)
        self.assertRegex(self.text, r'(?m)^  SKILLEVALUATOR: skillevaluator==1\.5\.0$')
        uses = re.findall(r'uses: (\S+)', self.text)
        self.assertTrue(uses)
        for action in uses:
            # Repository policy refuses to start a workflow that uses any other action.
            self.assertRegex(action, r'^actions/(?:checkout|setup-python|upload-artifact)@[0-9a-f]{40}$')
        command = ' '.join(self.text.replace('\\\n', ' ').split())
        self.assertIn('validate . --type skill --profile default --tiers 1 -c --no-llm '
                      '-r json,markdown,sarif -o "$reports" --min-score "$TIER1_MIN_SCORE"', command)
        self.assertEqual(re.findall(r"(?m)^  TIER1_MIN_SCORE: '(\d+)'$", self.text), ['80'])

    def test_pull_requests_scan_only_when_they_change_the_check(self):
        triggers = re.search(r'(?ms)^on:\n(.*?)^concurrency:', self.text).group(1)
        lines = [line for line in triggers.splitlines() if not line.lstrip().startswith('#')]
        paths = [path.relative_to(ROOT).as_posix() for path in (WORKFLOW, GATE)]
        filtered = ['  pull_request:', '    paths:', *(f'      - {path}' for path in paths)]
        everywhere = ['  schedule:', "    - cron: '17 6 * * 1,4'", '  workflow_dispatch:']
        # Once enforced, the check must report on every pull request.
        enforced = re.search(r'(?m)^  TIER1_MODE: (\w+)$', self.text).group(1) == 'enforce'
        self.assertEqual(lines, (['  pull_request:'] if enforced else filtered) + everywhere)

    def test_job_uses_the_self_hosted_linux_runners_without_docker(self):
        self.assertEqual(re.findall(r'(?m)^ *runs-on: (.+)$', self.text), ['[self-hosted, linux, x64, cs-linux]'])
        self.assertNotRegex(self.text, r'(?m)^ *docker ')

    def test_all_reports_stay_in_a_read_only_job(self):
        self.assertEqual(re.findall(r'(?m)^ *permissions:\n((?: +\S.*\n)+?)(?=\S)', self.text), ['  contents: read\n'])
        self.assertNotIn(': write', self.text)
        self.assertNotIn('github.token', self.text)
        paths = re.findall(r'(?m)^ {10,12}(\$\{\{ runner\.temp \}\}/skillevaluator-public/[^\n]+)$', self.text)
        self.assertEqual(paths, [f'${{{{ runner.temp }}}}/skillevaluator-public/{name}'
                                 for name in ('summary.json', 'summary.md', 'findings.json')])
        self.assertIn("if: ${{ !cancelled() && steps.verdict.outputs.bundle_ready == 'true' }}", self.text)
        self.assertIn('if: ${{ always() }}', self.text)
        self.assertIn('rm -rf "$RUNNER_TEMP/skillevaluator"', self.text)

    def test_only_pull_requests_share_a_concurrency_group(self):
        self.assertIn("github.event_name == 'pull_request' && format('pr-{0}', github.event.pull_request.number) || format('run-{0}', github.run_id)", self.text)
        self.assertIn('cancel-in-progress: true', self.text)
        self.assertIn('name: skillevaluator-tier1-${{ github.run_id }}-${{ github.run_attempt }}', self.text)

    def test_workflows_coexist_without_colliding(self):
        advisory = ADVISORY_WORKFLOW.read_text(encoding='utf-8')
        self.assertNotEqual(WORKFLOW, ADVISORY_WORKFLOW)
        gate_names = re.findall(r'(?m)^name: (.+)$', self.text)
        advisory_names = re.findall(r'(?m)^name: (.+)$', advisory)
        self.assertTrue(gate_names and advisory_names)
        self.assertNotEqual(gate_names, advisory_names)
        gate_jobs = re.findall(r'(?m)^  ([a-z0-9_-]+):\n    name: (.+)$', self.text)
        advisory_jobs = re.findall(r'(?m)^  ([a-z0-9_-]+):\n    name: (.+)$', advisory)
        self.assertTrue(gate_jobs and advisory_jobs)
        self.assertNotEqual([job_id for job_id, _ in gate_jobs], [job_id for job_id, _ in advisory_jobs])
        self.assertNotEqual([job_name for _, job_name in gate_jobs], [job_name for _, job_name in advisory_jobs])
        gate_artifacts = re.findall(r'(?m)^ {10}name: (.+)$', self.text)
        advisory_artifacts = re.findall(r'(?m)^ {10}name: (.+)$', advisory)
        self.assertTrue(gate_artifacts and advisory_artifacts)
        self.assertNotEqual(gate_artifacts, advisory_artifacts)
        self.assertIn('.github/scripts/skillevaluator_gate.py', self.text)
        self.assertNotIn('scripts/skillevaluator_ci.py', self.text)
        self.assertIn('scripts/skillevaluator_ci.py', advisory)
        self.assertNotIn('.github/scripts/skillevaluator_gate.py', advisory)
        self.assertNotIn(f'- {ADVISORY_WORKFLOW.relative_to(ROOT).as_posix()}', self.text)


if __name__ == '__main__':
    unittest.main()
