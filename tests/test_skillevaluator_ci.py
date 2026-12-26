"""The SkillEvaluator job fails on missing evidence and stays advisory only on a real verdict."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / '.github/scripts/skillevaluator_gate.py'
WORKFLOW = ROOT / '.github/workflows/skillevaluator.yml'
BASE = 'skillevaluator-output-20261224-fixture'


class GateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reports = self.root / 'reports'
        self.reports.mkdir()

    def write(self, *, status='passed', incomplete=(), successful=None, base=BASE):
        report = dict(overall_passed=status == 'passed', overall_status=status, incomplete_scans=list(incomplete),
                      severity_counts=dict(critical=2, high=13, medium=44, low=381),
                      quality_summary=[dict(overall_score=77.5)])
        successful = not incomplete if successful is None else successful
        sarif = dict(version='2.1.0', **{'$schema': 'https://docs.oasis-open.org/sarif/sarif/v2.1.0/errata01/os/schemas/sarif-schema-2.1.0.json'}, runs=[dict(tool=dict(driver=dict(name='SkillEvaluator', rules=[])), properties=dict(status=status), invocations=[dict(executionSuccessful=successful)], results=[])])
        (self.reports / (base + '.json')).write_text(json.dumps(report), encoding='utf-8')
        (self.reports / (base + '.sarif.json')).write_text(json.dumps(sarif), encoding='utf-8')
        label = {'passed': '✅ PASSED', 'failed': '❌ FAILED', 'incomplete': '⚠️ INCOMPLETE'}.get(status, '❌ FAILED')
        scanners = '**Incomplete scanners:** ' + ', '.join(incomplete) + '\n' if incomplete else ''
        (self.reports / (base + '.md')).write_text('# SkillEvaluator Validation Report\n\n**Status:** ' + label + '\n\n## Summary\n\n| Validator Results | 1 |\n| ⚠️ Incomplete | ' + str(bool(incomplete) and 1 or 0) + ' |\n\n## Results\n\n### ❌ SECURITY\n' + scanners, encoding='utf-8')

    def gate(self, status, mode='advisory'):
        summary = self.root / 'summary'
        summary.write_text('', encoding='utf-8')
        result = subprocess.run([sys.executable, '-I', str(GATE), str(self.reports), status, mode, str(self.root / 'public')],
                                env={**os.environ, 'GITHUB_STEP_SUMMARY': str(summary)},
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.stderr, '')
        return result.returncode, summary.read_text(encoding='utf-8')

    def test_pass_is_green_in_both_modes(self):
        self.write()
        for mode in ('advisory', 'enforce'):
            with self.subTest(mode=mode):
                code, summary = self.gate('0', mode)
                self.assertEqual(code, 0)
                self.assertIn(f'passed ({mode})', summary)

    def test_failed_verdict_blocks_only_when_enforced(self):
        self.write(status='failed')
        code, summary = self.gate('1')
        self.assertEqual(code, 0)
        self.assertIn('| 77.5 | 2 | 13 | 44 | 381 |', summary)
        self.assertEqual(self.gate('1', 'enforce')[0], 1)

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
        def edit_json(suffix, change):
            path = self.reports / (BASE + suffix)
            data = json.loads(path.read_text(encoding='utf-8'))
            change(data)
            path.write_text(json.dumps(data), encoding='utf-8')

        cases = [
            lambda: (self.reports / (BASE + '.md')).write_text('# SkillEvaluator Validation Report\n', encoding='utf-8'),
            lambda: (self.reports / (BASE + '.md')).write_text('# SkillEvaluator Validation Report\n\n**Status:** ❌ FAILED\n\n## Summary\n\n## Results\n', encoding='utf-8'),
            lambda: edit_json('.sarif.json', lambda x: x['runs'][0].pop('tool')),
            lambda: edit_json('.sarif.json', lambda x: x['runs'][0].update(results=[{}])),
            lambda: edit_json('.json', lambda x: x.update(overall_status='unexpected')),
            lambda: (self.reports / (BASE + '.md')).write_text('# SkillEvaluator Validation Report\n\n**Status:** ✅ PASSED\n\n## Summary\n\n## Results\n', encoding='utf-8'),
        ]
        for change in cases:
            with self.subTest(change=change):
                self.write(status='failed', incomplete=['skillspector'])
                change()
                self.assertEqual(self.gate('1')[0], 2)

    def test_incomplete_verdict_is_accepted(self):
        self.write(status='incomplete', incomplete=['skillspector'])
        self.assertEqual(self.gate('1')[0], 0)

    def test_public_bundle_excludes_finding_text_and_log(self):
        self.write(status='failed')
        email = 'person@example.invalid'
        for suffix in ('.json', '.sarif.json'):
            path = self.reports / (BASE + suffix)
            data = json.loads(path.read_text(encoding='utf-8'))
            data['finding_metadata'] = {'message': email, 'nested': [email]}
            if suffix == '.sarif.json':
                data['runs'][0]['results'] = [{'ruleId': 'pii/email', 'message': {'text': email}}]
            else:
                data['results'] = [{'findings': [{'message': email, 'metadata': {'match': email}}]}]
            path.write_text(json.dumps(data), encoding='utf-8')
        with (self.reports / (BASE + '.md')).open('a', encoding='utf-8') as stream:
            stream.write('Finding: ' + email + '\n')
        (self.reports / 'console.log').write_text(email, encoding='utf-8')
        code, summary = self.gate('1')
        self.assertEqual(code, 0)
        public = self.root / 'public'
        self.assertEqual({p.name for p in public.iterdir()}, {'summary.json', 'summary.md'})
        self.assertNotIn(email, summary)
        for path in public.iterdir():
            self.assertNotIn(email, path.read_text(encoding='utf-8'))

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
        self.assertRegex(self.text, r'(?m)^  SKILLEVALUATOR: skillevaluator==\d+\.\d+\.\d+$')
        uses = re.findall(r'uses: (\S+)', self.text)
        self.assertTrue(uses)
        for action in uses:
            # Repository policy refuses to start a workflow that uses any other action.
            self.assertRegex(action, r'^actions/(?:checkout|setup-python|upload-artifact)@[0-9a-f]{40}$')
        command = ' '.join(self.text.replace('\\\n', ' ').split())
        self.assertIn('validate . --type skill --profile default --tiers 1 -c --no-llm '
                      '-r json,markdown,sarif -o "$reports" --min-score 80', command)

    def test_pull_requests_scan_only_when_they_change_the_check(self):
        triggers = re.search(r'(?ms)^on:\n(.*?)^concurrency:', self.text).group(1)
        lines = [line for line in triggers.splitlines() if not line.lstrip().startswith('#')]
        paths = [path.relative_to(ROOT).as_posix() for path in (WORKFLOW, GATE)]
        filtered = ['  pull_request:', '    paths:', *(f'      - {path}' for path in paths)]
        everywhere = ['  push:', '    branches: [main]', '  workflow_dispatch:']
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
        self.assertIn('path: ${{ runner.temp }}/skillevaluator-public/\n', self.text)
        self.assertIn('if: ${{ always() }}', self.text)
        self.assertIn('rm -rf "$RUNNER_TEMP/skillevaluator"', self.text)

    def test_only_pull_requests_share_a_concurrency_group(self):
        self.assertIn("github.event_name == 'pull_request' && format('pr-{0}', github.event.pull_request.number) || format('run-{0}', github.run_id)", self.text)
        self.assertIn('cancel-in-progress: true', self.text)
        self.assertIn('name: skillevaluator-tier1-${{ github.run_id }}-${{ github.run_attempt }}', self.text)


if __name__ == '__main__':
    unittest.main()
