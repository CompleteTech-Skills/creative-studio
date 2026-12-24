#!/usr/bin/env python3
"""Check SkillEvaluator Tier 1 reports and turn them into a job result.

usage: skillevaluator_gate.py REPORTS_DIR SCAN_STATUS advisory|enforce

The evaluator exits 1 both for a failed verdict and for its own crash, so the
exit status alone proves nothing. Missing, malformed or contradictory reports
fail the job in both modes. Advisory mode only downgrades a genuine verdict.
"""
import json
import os
from pathlib import Path
import sys


class EvidenceError(ValueError):
    """The reports do not show that a scan finished."""


def load(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise EvidenceError(f'{path.suffix} report is unreadable') from error
    if not isinstance(value, dict):
        raise EvidenceError(f'{path.suffix} report is not an object')
    return value


def read_reports(directory, status):
    """Return the verdict and SARIF path once all three reports agree."""
    if status not in ('0', '1'):
        raise EvidenceError(f'the scanner stopped with exit status {status or "unknown"}')
    found = sorted(Path(directory).glob('skillevaluator-output-*.sarif.json'))
    if len(found) != 1:
        raise EvidenceError(f'expected one SARIF report, found {len(found)}')
    sarif = found[0]
    base = sarif.name[:-len('.sarif.json')]
    markdown = sarif.with_name(base + '.md')
    if not markdown.is_file() or not markdown.stat().st_size:
        raise EvidenceError('the Markdown report is missing')
    report, document = load(sarif.with_name(base + '.json')), load(sarif)
    passed, incomplete = report.get('overall_passed'), report.get('incomplete_scans')
    counts = report.get('severity_counts')
    if type(passed) is not bool or not isinstance(incomplete, list) or not isinstance(counts, dict):
        raise EvidenceError('the JSON report has no verdict')
    if passed != (status == '0') or passed != (report.get('overall_status') == 'passed'):
        raise EvidenceError('the JSON verdict contradicts the exit status')
    if passed and incomplete:
        raise EvidenceError('the JSON report passes an incomplete scan')
    try:
        successful = document['runs'][0]['invocations'][0]['executionSuccessful']
    except (KeyError, IndexError, TypeError) as error:
        raise EvidenceError('the SARIF report has no invocation') from error
    if successful is not (not incomplete):
        raise EvidenceError('the SARIF and JSON reports disagree on completeness')
    return report, sarif


def summarize(report, mode):
    counts, quality = report['severity_counts'], report.get('quality_summary')
    score = quality[0].get('overall_score') if isinstance(quality, list) and quality else 'unknown'
    lines = [f'## SkillEvaluator Tier 1: {report["overall_status"]} ({mode})', '',
             '| Quality | Critical | High | Medium | Low |', '| --- | --- | --- | --- | --- |',
             '| ' + ' | '.join(str(value) for value in (
                 score, *(counts.get(name, 0) for name in ('critical', 'high', 'medium', 'low')))) + ' |']
    if report['incomplete_scans']:
        lines += ['', 'Incomplete scanners: ' + ', '.join(map(str, report['incomplete_scans']))]
    return '\n'.join([*lines, '', 'The full reports are in this run\'s artifact.', ''])


def append(variable, text):
    if os.environ.get(variable):
        with open(os.environ[variable], 'a', encoding='utf-8') as stream:
            stream.write(text)


def main(directory, status, mode):
    if mode not in ('advisory', 'enforce'):
        print('::error::TIER1_MODE must be advisory or enforce.')
        return 2
    try:
        report, sarif = read_reports(directory, status)
    except EvidenceError as error:
        print(f'::error::SkillEvaluator did not complete: {error}. See console.log in the artifact.')
        return 2
    append('GITHUB_STEP_SUMMARY', summarize(report, mode))
    # An incomplete scan would close alerts that it never looked at.
    if report['incomplete_scans']:
        print('::warning::The scan is incomplete, so it is not published to Code Scanning.')
    else:
        append('GITHUB_OUTPUT', f'sarif={sarif}\n')
    if report['overall_passed']:
        print('SkillEvaluator Tier 1 passed.')
        return 0
    if mode == 'enforce':
        print('::error::SkillEvaluator Tier 1 did not pass. See the run summary and artifact.')
        return 1
    print('::warning::SkillEvaluator Tier 1 did not pass. This check is advisory.')
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
