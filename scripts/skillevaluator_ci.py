#!/usr/bin/env python3
"""Run two complementary keyless Tier 1 scans and check their evidence."""
import json
from collections import Counter
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

LIMIT = 64 * 1024 * 1024
EXCLUDED = {'rig-3d', 'production-pilot'}
SCANNERS = {'skillspector', 'bandit', 'semgrep', 'gitleaks', 'pip-audit'}
SECURITY = 'Security Scan'
DEPENDENCY = 'Dependency Vulnerability Audit'
FULL = {SECURITY, DEPENDENCY, 'Schema & Repository Governance',
        'Semantic Version Validation', 'PII Scan', 'License Compliance',
        'Code Risk Analysis', 'Secrets Detection', 'Code Integrity & Hygiene',
        'Unicode Smuggling Detection', 'QUALITY', 'SCRIPT_LINT', 'Harness Compatibility'}


def copy_security_tree(source, target):
    source = source.resolve()
    def ignore(directory, names):
        relative = Path(directory).relative_to(source)
        if relative == Path('.'):
            return {'.git'} & set(names)
        if relative == Path('examples'):
            return EXCLUDED & set(names)
        return set()
    shutil.copytree(source, target, ignore=ignore, symlinks=True)
    size = sum(p.lstat().st_size for p in target.rglob('*') if p.is_file() and not p.is_symlink())
    if size >= LIMIT:
        raise ValueError('security copy reaches the 64 MiB limit')


def validate_report(data, code, scan):
    if not isinstance(data, dict) or code not in (0, 1):
        raise ValueError('scanner failed or report is invalid')
    results = data.get('results')
    if not isinstance(results, list) or not results or data.get('total_validators') != len(results):
        raise ValueError('missing validator evidence')
    expected = FULL if scan == 'full' else {SECURITY}
    names = [r.get('validator') for r in results if isinstance(r, dict)]
    if len(names) != len(expected) or set(names) != expected:
        raise ValueError('missing, unexpected or duplicate validators')
    skipped = {SECURITY, DEPENDENCY} if scan == 'full' else set()
    for result in results:
        if (result.get('status') == 'skipped') != (result['validator'] in skipped):
            raise ValueError('unexpected validator execution state')
        if result['validator'] in skipped and result.get('skip_reason') != 'skipped with --skip':
            raise ValueError('unexpected skip reason')
    incomplete = []
    totals = {k: 0 for k in ('errors', 'warnings', 'critical_count', 'high_count', 'medium_count', 'low_count')}
    for result in results:
        if not isinstance(result, dict) or type(result.get('passed')) is not bool:
            raise ValueError('invalid validator')
        status = result.get('status')
        scans = result.get('incomplete_scans')
        if status not in ('passed', 'failed', 'incomplete', 'skipped') or result['passed'] != (status in ('passed', 'skipped')):
            raise ValueError('contradictory validator status')
        if not isinstance(scans, list) or any(not isinstance(s, str) for s in scans):
            raise ValueError('invalid scanner completeness')
        if status == 'incomplete' and not scans:
            raise ValueError('incomplete validator without scanner evidence')
        if scans:
            reported, scanners = result.get('reported_incomplete_scans'), result.get('scanners')
            if not isinstance(reported, list) or not isinstance(scanners, dict) or set(scans) != set(reported) or any(s not in SCANNERS or s not in scanners for s in scans):
                raise ValueError('unreported scanner failure')
            incomplete.extend(scans)
        counts = result.get('summary')
        if not isinstance(counts, dict) or any(type(counts.get(k)) is not int or counts[k] < 0 for k in totals):
            raise ValueError('invalid validator counts')
        for key in totals:
            totals[key] += counts[key]
    incomplete = list(dict.fromkeys(incomplete))
    passed = all(r['passed'] for r in results)
    status = data.get('overall_status')
    if type(data.get('overall_passed')) is not bool or data['overall_passed'] != passed or (code == 0) != passed:
        raise ValueError('exit code and verdict disagree')
    expected_status = 'passed' if passed else ('failed' if any(not r['passed'] and r['status'] == 'failed' for r in results) else 'incomplete')
    if status != expected_status or (status == 'incomplete' and not incomplete) or data.get('incomplete_scans') != incomplete:
        raise ValueError('overall status contradicts scanner evidence')
    if data.get('total_errors') != totals['errors'] or data.get('total_warnings') != totals['warnings'] or data.get('severity_counts') != {k: totals[k + '_count'] for k in ('critical', 'high', 'medium', 'low')}:
        raise ValueError('report counts disagree')
    return data


def read_reports(directory, basename, code, scan):
    try:
        report = json.loads((directory / (basename + '.json')).read_text(encoding='utf-8'))
        markdown = (directory / (basename + '.md')).read_text(encoding='utf-8')
        sarif = json.loads((directory / (basename + '.sarif.json')).read_text(encoding='utf-8'))
        validate_report(report, code, scan)
        if (not markdown.startswith('# SkillEvaluator Validation Report\n')
                or f"**Status:** " not in markdown
                or f"{report['overall_status'].upper()}" not in markdown.split('**Status:** ', 1)[1].splitlines()[0]
                or f"| Validator Results | {len(report['results'])} |" not in markdown):
            raise ValueError('Markdown verdict or counts disagree')
        for result in report['results']:
            headings = [line for line in markdown.splitlines() if line.startswith('### ') and line.endswith(result['validator'])]
            if len(headings) != 1:
                raise ValueError('Markdown validator evidence disagrees')
            marker = {'skipped': '⏭️ SKIPPED', 'incomplete': '⚠️ INCOMPLETE', 'passed': '✅', 'failed': '❌'}[result['status']]
            if not headings[0].startswith('### ' + marker):
                raise ValueError('Markdown validator status disagrees')
        runs = sarif.get('runs') if isinstance(sarif, dict) else None
        if sarif.get('version') != '2.1.0' or not isinstance(runs, list) or len(runs) != 1:
            raise ValueError('invalid SARIF run')
        run = runs[0]
        if (run.get('tool', {}).get('driver', {}).get('name') != 'SkillEvaluator'
                or run.get('tool', {}).get('driver', {}).get('version') != report.get('version')
                or run.get('properties', {}).get('status') != report['overall_status']):
            raise ValueError('SARIF identity or verdict disagrees')
        expected = Counter()
        for result in report['results']:
            findings = result.get('findings')
            if not isinstance(findings, list):
                raise ValueError('missing findings')
            for finding in findings:
                expected[(result['validator'], finding['check_name'], finding['severity'], finding['category'], finding['message'])] += 1
        actual = Counter()
        if not isinstance(run.get('results'), list):
            raise ValueError('missing SARIF results')
        for finding in run['results']:
            props = finding['properties']
            message = finding['message']['text']
            # The SARIF reporter appends a note to skill-wide findings.
            candidates = [key for key in expected if key[:4] == (props['validator'], props['checkName'], props['severity'], props['category']) and (message == key[4] or message == key[4] + ' This finding applies to the whole skill and is reported at its manifest.')]
            if len(candidates) != 1:
                raise ValueError('SARIF finding disagrees')
            key = candidates[0]
            def component(value):
                return re.sub(r'[^a-zA-Z0-9._/-]+', '-', value.strip()).strip('-') or 'finding'
            validator, check, severity = map(component, key[:3])
            rule = validator if validator == check else validator + '/' + check
            level = 'error' if severity in ('critical', 'high') else 'warning' if severity == 'medium' else 'note'
            if finding.get('ruleId') != rule or finding.get('level') != level:
                raise ValueError('SARIF rule or severity disagrees')
            actual[key] += 1
        if actual != expected:
            raise ValueError('SARIF findings disagree')
        return report
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError('missing or malformed report') from exc


def main():
    root = Path.cwd().resolve()
    reports = Path(os.environ['RUNNER_TEMP']) / 'skillevaluator-reports'
    reports.mkdir()
    lines = ['## SkillEvaluator Tier 1 (advisory)', '',
             'Full repository: Tier 1 checks except security and dependency audit. Security: copy excluding examples/rig-3d and examples/production-pilot.',
             'LLM checks are disabled. Reports are advisory; see the artifact for findings and publication eligibility.']
    failures = []
    lines.append('Coverage: dependency vulnerability audit skipped for all root requirements*.txt; version ranges and includes are unsupported by the pinned scanner. Review dependencies separately.')
    try:
        with tempfile.TemporaryDirectory(prefix='skillevaluator-', dir=os.environ['RUNNER_TEMP']) as tmp:
            copy = Path(tmp) / 'hatch-pet'
            for name in ('full', 'security'):
                try:
                    target = root
                    options = ['--skip', 'security,dependency']
                    if name == 'security':
                        copy_security_tree(root, copy)
                        target, options = copy, ['--checks', 'security']
                    out = reports / name
                    out.mkdir()
                    cmd = ['skillevaluator', 'tier1', str(target), '--no-llm', '--profile', 'default', *options, '-r', 'json,markdown,sarif', '-o', str(out)]
                    result = subprocess.run(cmd, check=False)
                    data = read_reports(out, 'skillevaluator-tier1', result.returncode, name)
                    lines.append(f"- {name} verdict: {data['overall_status']}; incomplete scanners: {', '.join(data['incomplete_scans']) or 'none reported'}.")
                    if name == 'full':
                        risk = next(r for r in data['results'] if r['validator'] == 'Code Risk Analysis')
                        scanners = risk.get('scanners', {})
                        for tool, scope in [('semgrep', 'packaged rules for supported languages including JavaScript'), ('bandit', 'Python static analysis')]:
                            state = 'reported running' if tool in scanners else 'not reported running (skipped or unavailable)'
                            lines.append(f'- Coverage: {tool}: {state}; checks {scope}.')
                except (OSError, ValueError) as exc:
                    failures.append(name)
                    if name == 'full':
                        lines.append('- Coverage: Semgrep (including JavaScript) and Bandit (Python) execution could not be established.')
                    lines.append(f'- {name}: scan did not produce reliable evidence: {exc}.')
            lines.append('Security coverage excludes examples/rig-3d and examples/production-pilot.')
    except OSError as exc:
        failures.append('setup')
        lines.append(f'- Scan setup failed: {exc}.')
    finally:
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as summary:
            summary.write('\n'.join(lines) + '\n')
    if failures:
        print('\n'.join(lines), file=sys.stderr)
        return 1
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
