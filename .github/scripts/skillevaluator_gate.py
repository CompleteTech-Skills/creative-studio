#!/usr/bin/env python3
"""Validate SkillEvaluator evidence and publish only a safe aggregate summary.

usage: skillevaluator_gate.py REPORTS_DIR SCAN_STATUS advisory|enforce PUBLIC_DIR
"""
import json
import math
import os
from pathlib import Path
import re
import sys


class EvidenceError(ValueError):
    """The reports do not show that a scan finished."""


def load(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise EvidenceError('a JSON report is unreadable') from error
    if not isinstance(value, dict):
        raise EvidenceError('a JSON report is not an object')
    return value


def read_reports(directory, status):
    if status not in ('0', '1'):
        raise EvidenceError('the scanner did not finish normally')
    found = sorted(Path(directory).glob('skillevaluator-output-*.sarif.json'))
    if len(found) != 1:
        raise EvidenceError('expected exactly one set of reports')
    sarif = found[0]
    base = sarif.name[:-len('.sarif.json')]
    try:
        markdown = sarif.with_name(base + '.md').read_text(encoding='utf-8')
    except (OSError, UnicodeError) as error:
        raise EvidenceError('the Markdown report is unreadable') from error
    report, document = load(sarif.with_name(base + '.json')), load(sarif)
    passed, verdict, incomplete = (report.get('overall_passed'), report.get('overall_status'),
                                    report.get('incomplete_scans'))
    counts = report.get('severity_counts')
    if (type(passed) is not bool or verdict not in ('passed', 'failed', 'incomplete')
            or not isinstance(incomplete, list)
            or any(not isinstance(item, str) or not item or '\n' in item or ',' in item for item in incomplete)
            or len(set(incomplete)) != len(incomplete)
            or not isinstance(counts, dict)
            or any(type(counts.get(k)) is not int or counts[k] < 0 for k in ('critical', 'high', 'medium', 'low'))):
        raise EvidenceError('the JSON report has an invalid verdict or counts')
    if passed != (status == '0') or passed != (verdict == 'passed') or (passed and incomplete):
        raise EvidenceError('the JSON verdict contradicts the exit status')
    if verdict == 'incomplete' and not incomplete:
        raise EvidenceError('the JSON incomplete verdict has no incomplete scanner')
    statuses = re.findall(r'^\*\*Status:\*\* (?:✅ PASSED|❌ FAILED|⚠️ INCOMPLETE)$', markdown, re.M)
    expected = {'passed': '**Status:** ✅ PASSED', 'failed': '**Status:** ❌ FAILED',
                'incomplete': '**Status:** ⚠️ INCOMPLETE'}[verdict]
    scanner_lines = re.findall(r'^\*\*Incomplete scanners:\*\* (.+)$', markdown, re.M)
    md_scanners = {item for line in scanner_lines for item in line.split(', ')}
    if (not markdown.startswith('# SkillEvaluator Validation Report\n') or statuses != [expected]
            or '\n## Summary\n' not in markdown or '\n## Results\n' not in markdown
            or not re.search(r'^\| Validator Results \| [1-9][0-9]* \|$', markdown, re.M)
            or not re.search(r'^\| ⚠️ Incomplete \| [0-9]+ \|$', markdown, re.M)
            or not re.search(r'^### (?:✅|❌|⚠️|⏭️) .+', markdown.split('\n## Results\n', 1)[-1], re.M)
            or md_scanners != set(incomplete)):
        raise EvidenceError('the Markdown report is incomplete or disagrees with JSON')
    try:
        runs = document['runs']
        if (document['version'] != '2.1.0' or document['$schema'] !=
                'https://docs.oasis-open.org/sarif/sarif/v2.1.0/errata01/os/schemas/sarif-schema-2.1.0.json'
                or not isinstance(runs, list) or len(runs) != 1):
            raise ValueError
        run = runs[0]
        driver = run['tool']['driver']
        results = run['results']
        invocations = run['invocations']
        if (driver['name'] != 'SkillEvaluator' or not isinstance(driver['rules'], list)
                or not isinstance(results, list) or not isinstance(invocations, list) or len(invocations) != 1
                or run['properties']['status'] != verdict
                or invocations[0]['executionSuccessful'] is not (not incomplete)):
            raise ValueError
        for rule in driver['rules']:
            if not isinstance(rule['id'], str) or not rule['id']:
                raise ValueError
        for result in results:
            if not isinstance(result['ruleId'], str) or not isinstance(result['message']['text'], str):
                raise ValueError
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise EvidenceError('the SARIF report is invalid or disagrees with JSON') from error
    quality = report.get('quality_summary')
    score = quality[0].get('overall_score') if isinstance(quality, list) and quality and isinstance(quality[0], dict) else None
    if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 100:
        score = None
    # Never copy strings, findings, paths or arbitrary metadata from a report.
    return {'status': verdict, 'incomplete_scanner_count': len(incomplete), 'quality_score': score,
            'severity_counts': {key: counts[key] for key in ('critical', 'high', 'medium', 'low')}}


def summarize(report, mode):
    counts = report['severity_counts']
    score = report['quality_score'] if report['quality_score'] is not None else 'unknown'
    return '\n'.join([f'## SkillEvaluator Tier 1: {report["status"]} ({mode})', '',
                      '| Quality | Critical | High | Medium | Low |', '| --- | --- | --- | --- | --- |',
                      '| ' + ' | '.join(str(value) for value in
                                        (score, *(counts[name] for name in ('critical', 'high', 'medium', 'low')))) + ' |',
                      '', f'Incomplete scanners: {report["incomplete_scanner_count"]}', '',
                      'Only aggregate results are retained in the artifact.', ''])


def write_summary(text):
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as stream:
            stream.write(text)


def main(directory, status, mode, public_dir):
    if mode not in ('advisory', 'enforce'):
        print('::error::TIER1_MODE must be advisory or enforce.')
        return 2
    if status == 'unavailable':
        write_summary(f'## SkillEvaluator Tier 1: NOT SCANNED ({mode})\n\nThe scanner could not be installed; this is not a pass.\n')
        print('::warning::NOT SCANNED: SkillEvaluator could not be installed.')
        return 1 if mode == 'enforce' else 0
    try:
        report = read_reports(directory, status)
    except EvidenceError as error:
        print(f'::error::SkillEvaluator did not complete: {error}.')
        return 2
    summary = summarize(report, mode)
    public = Path(public_dir)
    public.mkdir(parents=True, exist_ok=True)
    (public / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (public / 'summary.md').write_text(summary, encoding='utf-8')
    write_summary(summary)
    if report['status'] == 'passed':
        print('SkillEvaluator Tier 1 passed.')
        return 0
    level = 'error' if mode == 'enforce' else 'warning'
    print(f'::{level}::SkillEvaluator Tier 1 did not pass.')
    return 1 if mode == 'enforce' else 0


if __name__ == '__main__':
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
