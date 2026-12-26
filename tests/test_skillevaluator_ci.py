"""The SkillEvaluator job fails on missing evidence and stays advisory only on a real verdict."""
import html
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


def markdown_text(value):
    escaped = html.escape(' '.join(value.split()), quote=False)
    for char in '#`*_[]@|':
        escaped = escaped.replace(char, f'&#{ord(char)};')
    return escaped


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
              finding_content=None, finding_count=2, bandit_applicable=True):
        passed = status == 'passed'
        quality_passed = status != 'failed'
        if score is None:
            score = 80 if quality_passed else 77.5
        quality = dict(overall_score=score, grade='B' if quality_passed else 'C', skill_name='hatch-pet')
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
                                     file_path=path, line_number=line, line_content=content, suggestion=None,
                                     finding_id=finding_id, occurrence_id=occurrence_id, metadata=metadata))
                if located:
                    groups.append(dict(finding_id=finding_id, severity=severity, message=message,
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
            rules.append(dict(id=rule_id, name=check, shortDescription=dict(text=check),
                              defaultConfiguration=dict(level=sarif_results[-1]['level'])))
        for group in groups:
            group['occurrences'].sort(key=lambda occurrence: occurrence['file_path'])
        results = []
        for name, check_id in VALIDATORS:
            skipped = name == HARNESS and harness_skip
            scans = list(incomplete) if name == SECURITY else []
            records = findings if name == finding_validator else []
            outcome = ('failed' if records or (name == QUALITY and not quality_passed)
                       else 'incomplete' if scans else 'skipped' if skipped else 'passed')
            result = dict(validator=name, status=outcome, passed=outcome in ('passed', 'skipped'), skipped=skipped,
                          skip_reason='No supported skills or plugins found' if skipped else None,
                          incomplete_scans=scans, findings=records, legacy=dict(messages=[]),
                          publication_evidence=dict(schema_version=1, producer='skillevaluator.tier1',
                                                    tier=1, check_id=check_id))
            scanner = {SECURITY: 'skillspector', CODE_RISK: 'bandit', 'Secrets Detection': 'gitleaks'}.get(name)
            if scanner and scanner not in scans and (name != CODE_RISK or bandit_applicable):
                result['scanners'] = {scanner: 'fixture-version'}
            if name == CODE_RISK and not bandit_applicable:
                result['legacy']['messages'] = ['Found 0 Python, 1 Shell, 0 JavaScript/TypeScript files']
            if name == QUALITY:
                result['quality'] = quality
            results.append(result)
        report = dict(version='1.5.0', overall_passed=passed, overall_status=status, incomplete_scans=list(incomplete),
                      severity_counts=dict(critical=0, high=len(groups), medium=0, low=0),
                      finding_counts=dict(unique_findings=len(groups), distinct_occurrences=len(findings),
                                          raw_occurrences=len(findings), duplicates_removed=0,
                                          unique_by_severity=dict(critical=0, high=len(groups), medium=0, low=0, info=0)),
                      finding_groups=groups, message_counts=dict(independent_errors=independent_errors,
                                                                 independent_warnings=independent_warnings),
                      quality_summary=[quality], total_validators=len(results), results=results)
        successful = not incomplete if successful is None else successful
        sarif = {'version': '2.1.0', '$schema': SCHEMA, 'runs': [
            dict(tool=dict(driver=dict(name='SkillEvaluator', rules=rules)), properties=dict(status=status),
                 invocations=[dict(executionSuccessful=successful)], results=sarif_results),
        ]}
        (self.reports / (base + '.json')).write_text(json.dumps(report), encoding='utf-8')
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
                    f'| Validator Results | {len(results)} |', f'| ⚠️ Incomplete | {int(bool(incomplete))} |',
                    f'| Total Issues | {issues} |', '| Duplicate Occurrences Reconciled | 0 |', '',
                    *reconciliation, '## Quality Score', '',
                    '| Skill | Score | Grade | Type | Correctness | Discoverability | Reliability | Efficiency |',
                    '|-------|-------|-------|------|-------------|-----------------|-------------|------------|',
                    f'| hatch-pet | {score:.1f} | {quality["grade"]} | — | 0.0 | 0.0 | 0.0 | 0.0 |', '', '## Results', '']
        labels = {'failed': '❌', 'incomplete': '⚠️ INCOMPLETE', 'passed': '✅', 'skipped': '⏭️ SKIPPED'}
        for result in results:
            name = result['validator']
            grade = f' {quality["grade"]}' if name == QUALITY else ''
            markdown.extend([f"### {labels[result['status']]}{grade} {name}", ''])
            if result['incomplete_scans']:
                markdown.extend(['**Incomplete scanners:** ' + ', '.join(result['incomplete_scans']), ''])
            if result['skipped']:
                markdown.append('- Skip reason: ' + result['skip_reason'])
            if result['findings']:
                markdown.extend(self.markdown_findings(findings))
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
            details.extend([f"**{number}. {markdown_text(finding['message'])}**", f"- File: `{location}`",
                            f"- Check: `{finding['check_name']}`", f"- Finding ID: `{finding['finding_id']}`",
                            f"- Occurrence ID: `{finding['occurrence_id']}`"])
            if content := finding['line_content']:
                details.append(f"- Content: `{content}`")
            details.append('')
        if len(findings) > 10:
            table.append(f'| ... | *{len(findings) - 10} more issues* | |')
            details.extend([f'*... and {len(findings) - 10} more issues*', ''])
        return [*table, '', *details, '</details>', '']

    def edit_markdown(self, change):
        path = self.reports / (BASE + '.md')
        path.write_text(change(path.read_text(encoding='utf-8')), encoding='utf-8')

    def result(self, report, name=SECURITY):
        return next(result for result in report['results'] if result['validator'] == name)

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
                if case == 'missing':
                    def omit(report):
                        report['results'].remove(self.result(report))
                        report['total_validators'] -= 1

                    self.edit_json('.json', omit)
                    self.edit_markdown(lambda text: text.replace(heading + '\n\n', '')
                                       .replace('Validator Results | 12', 'Validator Results | 11'))
                elif case == 'duplicate':
                    self.edit_json('.json', lambda report: self.result(report).update(validator=CODE_RISK))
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
                    self.edit_json('.json', lambda report: self.result(report).update(fields))
                    self.edit_markdown(lambda text: text.replace(heading, replacement))
                    if case == 'incomplete':
                        self.edit_markdown(lambda text: text.replace('| ⚠️ Incomplete | 0 |', '| ⚠️ Incomplete | 1 |'))
                for mode in ('advisory', 'enforce'):
                    self.assertEqual(self.gate('0', mode), (2, ''))
                    self.assertEqual((self.root / 'output').read_text(encoding='utf-8'), '')

    def test_passing_external_checks_require_completion_receipts(self):
        for name in (SECURITY, CODE_RISK, 'Secrets Detection'):
            with self.subTest(validator=name):
                self.write()
                self.edit_json('.json', lambda report: self.result(report, name).pop('scanners'))
                self.assertEqual(self.gate('0', 'enforce'), (2, ''))

        self.write(harness_skip=False, bandit_applicable=False)
        self.assertEqual(self.gate('0', 'enforce')[0], 0)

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
                    self.edit_json('.json', lambda report: report['quality_summary'][0].update(overall_score=score))
                    self.assertEqual(self.gate('0', mode), (2, ''))
            with self.subTest(mode=mode, score='missing field'):
                self.write()
                self.edit_json('.json', lambda report: report['quality_summary'][0].pop('overall_score'))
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

    @unittest.skipUnless(os.sep == '/', 'POSIX filenames can contain bytes that are not UTF-8')
    def test_markdown_details_preserve_exported_surrogate_escapes(self):
        self.write(status='failed', finding_path='file-\udcff.txt', finding_uri='file-%FF.txt')
        self.assertEqual(self.gate('1')[0], 0)
        self.edit_markdown(lambda text: text.replace(r'- File: `file-\udcff.txt:3`', '- File: `other.txt:3`'))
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
            self.edit_json('.sarif.json', lambda report: change(report['runs'][0]))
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
        for path, uri, line in (('nested\\café #%.md', 'nested/caf%C3%A9%20%23%25.md', '3'),
                                ('notes:v2.md', './notes:v2.md', None),
                                (str(self.skill / 'sample file.txt'), 'sample%20file.txt', 3),
                                (str(self.root / 'outside file.txt'), (self.root / 'outside file.txt').as_uri(), 2)):
            with self.subTest(path=path, line=line):
                self.write(status='failed', finding_path=path, finding_uri=uri, finding_line=line)
                self.assertEqual(self.gate('1')[0], 0)

    def test_sarif_outside_file_under_symlinked_temp_directory(self):
        parent = self.root / 'parent'
        parent.mkdir()
        alias = self.root / 'alias'
        try:
            alias.symlink_to(parent, target_is_directory=True)
        except OSError as error:
            self.skipTest(f'Directory symlinks unavailable: {error}')
        outside = self.temporary_root(alias) / 'outside file.txt'
        self.write(status='failed', finding_path=str(outside), finding_uri=outside.as_uri())
        self.assertEqual(self.gate('1')[0], 0)

    def test_sarif_manifest_anchor_is_required_only_for_skill_wide_findings(self):
        self.write(status='failed')
        self.edit_json('.json', lambda report: self.result(report)['findings'][1].update(file_path='.'))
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
        self.edit_json('.json', lambda report: self.result(report)['findings'][1].update(file_path='other.txt'))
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
        self.edit_json('.json', lambda report: self.result(report)['findings'].clear())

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
        self.edit_json('.json', lambda report: report['finding_counts'].update(raw_occurrences=1))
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
        for report, name in ((first, b'sample file.txt'), (second, b'other.txt')):
            high, info = report['findings']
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


if __name__ == '__main__':
    unittest.main()
