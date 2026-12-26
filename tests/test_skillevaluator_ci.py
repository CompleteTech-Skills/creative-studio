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
SCHEMA = 'https://docs.oasis-open.org/sarif/sarif/v2.1.0/errata01/os/schemas/sarif-schema-2.1.0.json'
SKILL_WIDE_NOTE = 'This finding applies to the whole skill and is reported at its manifest.'


class GateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reports = self.root / 'reports'
        self.reports.mkdir()

    def write(self, *, status='passed', incomplete=(), successful=None, base=BASE,
              finding_message='Check this line'):
        passed = status == 'passed'
        quality_passed = status != 'failed'
        quality = dict(overall_score=80 if quality_passed else 77.5, grade='B' if quality_passed else 'C')
        findings, sarif_results, rules = [], [], []
        if status == 'failed':
            # Two distinct findings share an ID. The last descriptor wins, and
            # INFO is emitted in SARIF even though the severity totals exclude it.
            check = 'check: example'
            rule_id = 'SECURITY/check-example'
            for severity, level, path in (('high', 'error', 'sample file.txt'), ('info', 'note', '')):
                metadata = {'detail': finding_message} if path else None
                findings.append(dict(category='SECURITY', check_name=check, severity=severity,
                                     message=finding_message, file_path=path, line_number=3 if path else None,
                                     line_content=None, metadata=metadata))
                properties = dict(category='SECURITY', validator='SECURITY', checkName=check, severity=severity)
                if metadata:
                    properties['metadata'] = metadata
                message = finding_message if path else f'{finding_message} {SKILL_WIDE_NOTE}'
                location = dict(artifactLocation=dict(uri='sample%20file.txt' if path else 'SKILL.md'),
                                region=dict(startLine=3 if path else 1))
                sarif_results.append(dict(ruleId=rule_id, level=level, message=dict(text=message),
                                          properties=properties, locations=[dict(physicalLocation=location)]))
            rules.append(dict(id=rule_id, name=check, shortDescription=dict(text=check),
                              defaultConfiguration=dict(level='note')))
        security_status = 'failed' if findings else 'incomplete' if incomplete else 'passed'
        results = [dict(validator='SECURITY', status=security_status, skipped=False,
                        incomplete_scans=list(incomplete), findings=findings),
                   dict(validator='QUALITY', status='passed' if quality_passed else 'failed', skipped=False,
                        incomplete_scans=[], findings=[], quality=quality),
                   dict(validator='DEPENDENCY', status='skipped', skipped=True, incomplete_scans=[], findings=[])]
        report = dict(overall_passed=passed, overall_status=status, incomplete_scans=list(incomplete),
                      severity_counts=dict(critical=0, high=int(bool(findings)), medium=0, low=0),
                      quality_summary=[quality], total_validators=len(results), results=results)
        successful = not incomplete if successful is None else successful
        sarif = {'version': '2.1.0', '$schema': SCHEMA, 'runs': [
            dict(tool=dict(driver=dict(name='SkillEvaluator', rules=rules)), properties=dict(status=status),
                 invocations=[dict(executionSuccessful=successful)], results=sarif_results),
        ]}
        (self.reports / (base + '.json')).write_text(json.dumps(report), encoding='utf-8')
        (self.reports / (base + '.sarif.json')).write_text(json.dumps(sarif), encoding='utf-8')
        label = {'passed': '✅ PASSED', 'failed': '❌ FAILED', 'incomplete': '⚠️ INCOMPLETE'}.get(status, '❌ FAILED')
        scanners = '**Incomplete scanners:** ' + ', '.join(incomplete) + '\n' if incomplete else ''
        security_heading = {'failed': '❌', 'incomplete': '⚠️ INCOMPLETE', 'passed': '✅'}[security_status]
        quality_heading = '❌' if status == 'failed' else '✅'
        markdown = ('# SkillEvaluator Validation Report\n\n'
                    f'**Status:** {label}\n\n## Summary\n\n| Validator Results | {len(results)} |\n'
                    f'| ⚠️ Incomplete | {int(bool(incomplete))} |\n\n## Results\n\n'
                    f'### {security_heading} SECURITY\n\n{scanners}\n'
                    f'### {quality_heading} {quality["grade"]} QUALITY\n\n- Quality check finished\n\n'
                    '### ⏭️ SKIPPED DEPENDENCY\n\n- Skip reason: No dependencies\n\n'
                    '---\n*Generated by SkillEvaluator*')
        (self.reports / (base + '.md')).write_text(markdown, encoding='utf-8')

    def edit_json(self, suffix, change):
        path = self.reports / (BASE + suffix)
        data = json.loads(path.read_text(encoding='utf-8'))
        change(data)
        path.write_text(json.dumps(data), encoding='utf-8')

    def gate(self, status, mode='advisory', *, minimum='80'):
        summary = self.root / 'summary'
        summary.write_text('', encoding='utf-8')
        result = subprocess.run([sys.executable, '-I', str(GATE), str(self.reports), status, mode, str(self.root / 'public')],
                                env={**os.environ, 'GITHUB_STEP_SUMMARY': str(summary), 'TIER1_MIN_SCORE': minimum},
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
        self.assertIn('| 77.5 | 0 | 1 | 0 | 0 |', summary)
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
        self.write(status='incomplete', incomplete=['skillspector', 'gitleaks'])
        code, summary = self.gate('1')
        self.assertEqual(code, 0)
        self.assertIn('Incomplete scanners: 2', summary)

    def test_markdown_requires_all_results_and_footer(self):
        self.write()
        path = self.reports / (BASE + '.md')
        original = path.read_text(encoding='utf-8')
        self.assertEqual(self.gate('0', 'enforce')[0], 0)
        partial = original.split('### ✅ B QUALITY')[0]
        cases = [
            partial,
            partial + '\n---\n*Generated by SkillEvaluator*',
            original.rsplit('\n---\n', 1)[0],
            original.replace('| Validator Results | 3 |', '| Validator Results | 2 |'),
            original.replace('| Validator Results | 3 |', '| Validator Results | 3 |\n| Validator Results | 3 |'),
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
                    self.edit_json('.json', lambda report: report['quality_summary'][0].update(overall_score=score))
                    self.assertEqual(self.gate('0', mode), (2, ''))
            with self.subTest(mode=mode, score='missing field'):
                self.write()
                self.edit_json('.json', lambda report: report['quality_summary'][0].pop('overall_score'))
                self.assertEqual(self.gate('0', mode), (2, ''))

    def test_markdown_outcomes_and_incomplete_count_agree_with_json(self):
        cases = (
            ('passed', (), '✅ SECURITY', '❌ SECURITY'),
            ('passed', (), '⏭️ SKIPPED DEPENDENCY', '✅ DEPENDENCY'),
            ('failed', ('skillspector',), '❌ C QUALITY', '❌ C SECURITY'),
            ('failed', ('skillspector',), '| ⚠️ Incomplete | 1 |', '| ⚠️ Incomplete | 0 |'),
            ('incomplete', ('skillspector',), '⚠️ INCOMPLETE SECURITY', '❌ SECURITY'),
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

    def test_sarif_rules_and_results_agree_with_json_findings(self):
        cases = {
            'empty results': lambda run: run['results'].clear(),
            'missing info result': lambda run: run['results'].pop(),
            'duplicate result': lambda run: run['results'].__setitem__(1, run['results'][0]),
            'wrong result rule': lambda run: run['results'][0].update(ruleId='SECURITY/other'),
            'wrong severity': lambda run: run['results'][0]['properties'].update(severity='critical'),
            'wrong result level': lambda run: run['results'][0].update(level='note'),
            'wrong message': lambda run: run['results'][0]['message'].update(text='Different finding'),
            'missing rule': lambda run: run['tool']['driver']['rules'].clear(),
            'wrong rule level': lambda run: run['tool']['driver']['rules'][0]['defaultConfiguration'].update(level='error'),
        }
        for name, change in cases.items():
            self.write(status='failed')
            self.edit_json('.sarif.json', lambda report: change(report['runs'][0]))
            for mode in ('advisory', 'enforce'):
                with self.subTest(mode=mode, case=name):
                    self.assertEqual(self.gate('1', mode), (2, ''))

    def test_json_finding_totals_agree_with_the_finding_records(self):
        self.write(status='failed')
        self.edit_json('.json', lambda report: report['results'][0]['findings'].clear())

        def clear_sarif_evidence(document):
            run = document['runs'][0]
            run['tool']['driver']['rules'].clear()
            run['results'].clear()

        self.edit_json('.sarif.json', clear_sarif_evidence)
        for mode in ('advisory', 'enforce'):
            with self.subTest(mode=mode):
                self.assertEqual(self.gate('1', mode), (2, ''))

    def test_public_bundle_excludes_finding_text_and_log(self):
        email = 'person@example.invalid'
        self.write(status='failed', finding_message=email)
        for suffix in ('.json', '.sarif.json'):
            self.edit_json(suffix, lambda data: data.update(finding_metadata={'message': email, 'nested': [email]}))
        path = self.reports / (BASE + '.md')
        path.write_text(path.read_text(encoding='utf-8').replace('\n---\n', '\nFinding: ' + email + '\n\n---\n'), encoding='utf-8')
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
