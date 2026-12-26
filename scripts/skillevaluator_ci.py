#!/usr/bin/env python3
"""Run two complementary keyless Tier 1 scans and check their evidence."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

LIMIT = 64 * 1024 * 1024
EXCLUDED = {'rig-3d', 'production-pilot'}
SCANNERS = {'skillspector', 'bandit', 'semgrep', 'gitleaks', 'pip-audit'}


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


def validate_report(data, code):
    if not isinstance(data, dict) or code not in (0, 1):
        raise ValueError('scanner failed or report is invalid')
    results = data.get('results')
    if not isinstance(results, list) or not results or data.get('total_validators') != len(results):
        raise ValueError('missing validator evidence')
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


def read_reports(directory, basename, code):
    try:
        report = json.loads((directory / (basename + '.json')).read_text(encoding='utf-8'))
        markdown = (directory / (basename + '.md')).read_text(encoding='utf-8')
        sarif = json.loads((directory / (basename + '.sarif.json')).read_text(encoding='utf-8'))
        if not markdown.strip() or not isinstance(sarif, dict) or sarif.get('version') != '2.1.0' or not isinstance(sarif.get('runs'), list):
            raise ValueError('invalid Markdown or SARIF')
        return validate_report(report, code)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError('missing or malformed report') from exc


def main():
    root = Path.cwd().resolve()
    reports = Path(os.environ['RUNNER_TEMP']) / 'skillevaluator-reports'
    reports.mkdir()
    lines = ['## SkillEvaluator Tier 1 (advisory)', '',
             'Full repository: all Tier 1 checks except security. Security: copy excluding examples/rig-3d and examples/production-pilot.',
             'LLM checks are disabled. Reports are advisory; see the artifact for findings and publication eligibility.']
    try:
        with tempfile.TemporaryDirectory(prefix='skillevaluator-', dir=os.environ['RUNNER_TEMP']) as tmp:
            copy = Path(tmp) / 'hatch-pet'
            copy_security_tree(root, copy)
            for name, target, options in [('full', root, ['--skip', 'security']), ('security', copy, ['--checks', 'security'])]:
                out = reports / name
                out.mkdir()
                cmd = ['skillevaluator', 'tier1', str(target), '--no-llm', '--profile', 'default', *options, '-r', 'json,markdown,sarif', '-o', str(out)]
                result = subprocess.run(cmd, check=False)
                data = read_reports(out, 'skillevaluator-tier1', result.returncode)
                coverage = ', '.join(data['incomplete_scans']) or 'none reported'
                state = {'passed': 'complete', 'failed': 'findings', 'incomplete': 'incomplete'}[data['overall_status']]
                lines.append(f"- {name}: {state}; incomplete scanners: {coverage}.")
            lines.append('Combined coverage is incomplete for the repository security scan because the two example directories were excluded.')
    except (OSError, ValueError) as exc:
        lines.append(f'- Scan did not produce reliable evidence: {exc}.')
        print('\n'.join(lines), file=sys.stderr)
        return 1
    finally:
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as summary:
            summary.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
