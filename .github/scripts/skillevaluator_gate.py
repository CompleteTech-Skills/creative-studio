#!/usr/bin/env python3
"""Validate SkillEvaluator evidence and publish a summary and a safe finding index.

usage: skillevaluator_gate.py REPORTS_DIR SCAN_STATUS advisory|enforce PUBLIC_DIR
Run from the root of the scanned checkout. Reads TIER1_MIN_SCORE from the environment.
"""
from collections import Counter
import errno
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import quote


SEVERITIES = ('critical', 'high', 'medium', 'low')
SARIF_LEVELS = dict(critical='error', high='error', medium='warning', low='note', info='note')
SKILL_WIDE_NOTE = 'This finding applies to the whole skill and is reported at its manifest.'
RESULT_LABELS = {'passed': '✅', 'failed': '❌', 'incomplete': '⚠️ INCOMPLETE', 'skipped': '⏭️ SKIPPED'}
QUALITY_COLUMNS = ('correctness', 'discoverability', 'reliability', 'efficiency')
# Reviewed category names from the Tier 1 validators. Only these categories can carry
# a coordinate, and only when it points to a file in the checked-out Git tree.
LOCATED_CATEGORIES = frozenset({'BANDIT', 'DEPENDENCY', 'HYGIENE', 'LICENSE', 'QUALITY',
                               'SCHEMA', 'SCRIPT_LINT', 'SECURITY', 'UNICODE', 'VERSION'})
PUBLIC_CATEGORIES = LOCATED_CATEGORIES | {'PII', 'SECRET', 'SCAN'}
PUBLIC_CHECKS = {
    'PII': frozenset({'personal_paths', 'home_paths', 'emails', 'ownership_emails', 'phone_numbers', 'ssn',
                      'ip_addresses', 'database_credentials', 'jwt_tokens', 'hardcoded_secrets', 'webhook_urls',
                      'aws_identifiers', 'github_tokens', 'private_keys', 'credit_cards', 'crypto_addresses',
                      'mac_addresses', 'gps_coordinates'}),
    'QUALITY': frozenset({'quality_score', *(f'quality_{name}' for name in QUALITY_COLUMNS)}),
    'SCRIPT_LINT': frozenset({'node_scripts_not_linted', 'read_error', 'parser_limit', 'flat_script', 'deep_nesting',
                             'magic_numbers', 'missing_shebang', 'no_input_validation'}),
}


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


def count_phrase(count, singular):
    if type(count) is not int or count < 0:
        raise ValueError
    return f'{count} {singular}' + ('s' if count != 1 else '')


def markdown_issues(report):
    """Recreate the pinned exporter's Total Issues cell from JSON counts."""
    counts, messages = report['finding_counts'], report['message_counts']
    unique = count_phrase(counts['unique_findings'], 'unique finding')
    breakdown = []
    for severity in ('critical', 'high', 'medium'):
        count = counts['unique_by_severity'][severity]
        if type(count) is not int or not 0 <= count <= counts['unique_findings']:
            raise ValueError
        if count:
            breakdown.append(f'{count} {severity}')
    if breakdown:
        unique += f" ({', '.join(breakdown)})"
    issues = ' / '.join((unique, count_phrase(counts['distinct_occurrences'], 'occurrence'),
                         count_phrase(counts['raw_occurrences'], 'raw record')))
    independent = []
    for kind in ('error', 'warning'):
        count = messages[f'independent_{kind}s']
        phrase = count_phrase(count, kind)
        if count:
            independent.append(phrase)
    if independent:
        independent_issues = ' and '.join(independent) + ' without a finding'
        issues = f'{issues}; {independent_issues}' if counts['unique_findings'] else independent_issues
    return issues


def check_markdown_quality(sections, quality):
    columns = '| Skill | Score | Grade | Type | Correctness | Discoverability | Reliability | Efficiency |'
    separator = '|-------|-------|-------|------|-------------|-----------------|-------------|------------|'
    expected = []
    if quality:
        expected = [columns, separator]
        for item in quality:
            score = item['overall_score']
            if type(score) not in (int, float) or not 0 <= score <= 100:
                raise ValueError
            dimensions = item.get('dimensions', {})
            scores = [f'{dimensions.get(name, {}).get("score", 0):.1f}' for name in QUALITY_COLUMNS]
            expected.append(f"| {item.get('skill_name', '—')} | {score:.1f} | {item.get('grade', '?')} "
                            f"| {item.get('skill_type', '—')} | {' | '.join(scores)} |")
    if sections != ([expected] if quality else []):
        raise ValueError


def check_markdown(markdown, report):
    """Check the summary and result headings against the JSON validator records."""
    try:
        validators = report['results']
        if (not isinstance(validators, list) or not validators
                or type(report['total_validators']) is not int or report['total_validators'] != len(validators)):
            raise ValueError

        headings = []
        scanner_lines = []
        all_scanners = set()
        incomplete_count = 0
        validator_quality = []
        for result in validators:
            name, status, skipped, scanners = (result['validator'], result['status'], result['skipped'],
                                               result['incomplete_scans'])
            grade = result.get('quality', {}).get('grade')
            if 'quality' in result:
                validator_quality.append(result['quality'])
            if (not isinstance(name, str) or not name or '\n' in name or type(skipped) is not bool
                    or status not in RESULT_LABELS or (grade is not None and not isinstance(grade, str))
                    or not isinstance(scanners, list)
                    or any(not isinstance(tool, str) or tool not in report['incomplete_scans'] for tool in scanners)):
                raise ValueError
            heading_status = 'skipped' if skipped and status != 'incomplete' else status
            label = RESULT_LABELS[heading_status]
            if heading_status in ('passed', 'failed') and grade:
                label += f' {grade}'
            headings.append(f'### {label} {name}')
            if scanners:
                scanner_lines.append(', '.join(scanners))
                all_scanners.update(scanners)
            # A blocking finding can make an unfinished validator's heading say FAILED.
            incomplete_count += bool(scanners or status == 'incomplete')

        verdict = report['overall_status']
        status_label = RESULT_LABELS[verdict]
        if verdict != 'incomplete':
            status_label += f' {verdict.upper()}'
        header, body = markdown.split('\n## Summary\n')
        prelude, results = body.split('\n## Results\n')
        summary, *sections = re.split(r'^## ', prelude, flags=re.M)
        quality = report.get('quality_summary', [])
        if quality != validator_quality:
            raise ValueError
        check_markdown_quality([section.removeprefix('Quality Score\n').strip().splitlines()
                                for section in sections if section.startswith('Quality Score\n')], quality)
        duplicates = report['finding_counts']['duplicates_removed']
        if type(duplicates) is not int or duplicates < 0:
            raise ValueError
        if (not header.startswith('# SkillEvaluator Validation Report\n')
                or re.findall(r'^\*\*Status:\*\* .*$', header, re.M) != [f'**Status:** {status_label}']
                or re.findall(r'^\| Validator Results \| .*$', summary, re.M) !=
                [f'| Validator Results | {len(validators)} |']
                or re.findall(r'^\| ⚠️ Incomplete \| .*$', summary, re.M) !=
                [f'| ⚠️ Incomplete | {incomplete_count} |']
                or re.findall(r'^\| Total Issues \|.*$', summary, re.M) !=
                [f'| Total Issues | {markdown_issues(report)} |']
                or re.findall(r'^\| Duplicate Occurrences Reconciled \|.*$', summary, re.M) !=
                [f'| Duplicate Occurrences Reconciled | {duplicates} |']
                or re.findall(r'^### (?:✅|❌|⚠️|⏭️) .+$', results, re.M) != headings
                or re.findall(r'^\*\*Incomplete scanners:\*\* (.+)$', results, re.M) != scanner_lines
                or all_scanners != set(report['incomplete_scans'])
                or not results.endswith('\n---\n*Generated by SkillEvaluator*')):
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise EvidenceError('the Markdown report is incomplete or disagrees with JSON') from error


def rule_component(value):
    return re.sub(r'[^A-Za-z0-9._/-]+', '-', value.strip()).strip('-') or 'finding'


def resolve_report_path(path):
    # Preserve the spelling of a symlink cycle, as the exporter does on Python 3.12.
    try:
        return Path(os.path.realpath(path, strict=True))
    except OSError as error:
        loop = error.errno == errno.ELOOP or getattr(error, 'winerror', None) == 1921
        if loop and path.parent != path:
            return Path(os.path.normpath(resolve_report_path(path.parent) / path.name))
        return path.absolute() if loop else Path(os.path.realpath(path))


def uri_quote(path, safe='/:@'):
    try:
        octets = path.encode('utf-8', 'surrogateescape')
    except UnicodeEncodeError:
        octets = path.encode('utf-8', 'surrogatepass')
    return quote(octets, safe=safe)


def artifact_uri(path, candidate, workspace):
    for absolute in (path, candidate):
        if absolute is not None and absolute.is_relative_to(workspace):
            name = absolute.relative_to(workspace).as_posix()
            uri = uri_quote(name)
            return (f'./{uri}' if ':' in uri.split('/', 1)[0] else uri), name
    name = path.as_posix()
    if name.startswith('//'):
        host, _, rest = name[2:].partition('/')
        return f"file://{uri_quote(host, safe='')}/{uri_quote(rest)}", None
    prefix = 'file://' if name.startswith('/') else 'file:///'
    return prefix + uri_quote(name), None


def positive_line(value):
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            return None
    return value if type(value) is int and value > 0 else None


@lru_cache(maxsize=1024)
def locate_artifact(file_path, workspace, scan_root):
    # A literal backslash in an existing POSIX filename takes precedence over
    # slash normalization of paths reported by validators.
    spelling = Path(file_path)
    if os.sep != '/' or '\\' not in file_path or not os.path.lexists(scan_root / spelling):
        spelling = Path(file_path.replace('\\', '/'))
    native = scan_root / spelling
    resolved = resolve_report_path(native)
    if not file_path or (resolved.is_dir() and resolved == resolve_report_path(scan_root)):
        try:
            names = {entry.name for entry in scan_root.iterdir() if entry.is_file()}
        except OSError:
            names = set()
        manifest = next((name for name in ('SKILL.md', 'skill.md') if name in names), None)
        if manifest:
            anchor = scan_root / manifest
            candidate = resolve_report_path(scan_root) / manifest
            uri, _ = artifact_uri(resolve_report_path(anchor), candidate, workspace)
            return uri, None, 'manifest'
        return artifact_uri(resolved, None, workspace)[0], None, 'skill'
    # For an in-tree symlink targeting a file outside the checkout, the
    # exporter reports the symlink. A path with .. has no lexical fallback.
    candidate = None if '..' in spelling.parts else Path(os.path.normpath(resolve_report_path(scan_root) / spelling))
    uri, relative = artifact_uri(resolved, candidate, workspace)
    return uri, relative, None


def check_location(result, finding, workspace):
    metadata = finding['metadata'] or {}
    scan_root = workspace
    file_path = finding['file_path']
    if isinstance(metadata.get('collection_skill_path'), str):
        scan_root = workspace / metadata['collection_skill_path']
        file_path = metadata.get('artifact_path') or ''
    if file_path is None:
        file_path = ''
    uri, relative, scope = locate_artifact(file_path, workspace, scan_root)
    message = finding['message']
    line = positive_line(finding['line_number']) if scope is None else None
    if scope == 'manifest':
        line = 1
        message += f' {SKILL_WIDE_NOTE}'
    location = {'artifactLocation': {'uri': uri}}
    if line is not None:
        location['region'] = {'startLine': line}
        if scope is None and finding.get('line_content'):
            location['region']['snippet'] = {'text': finding['line_content']}
    if result['locations'] != [{'physicalLocation': location}] or result['message']['text'] != message:
        raise ValueError
    if line is not None and type(result['locations'][0]['physicalLocation']['region']['startLine']) is not int:
        raise ValueError
    return relative, line


def check_sarif(document, report, workspace):
    """Check the result and rule mapping used by SkillEvaluator 1.5.0."""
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
        if (driver['name'] != 'SkillEvaluator' or not isinstance(results, list)
                or not isinstance(invocations, list) or len(invocations) != 1
                or run['properties']['status'] != report['overall_status']
                or invocations[0]['executionSuccessful'] is not (not report['incomplete_scans'])):
            raise ValueError

        findings = []
        for validator in report['results']:
            if not isinstance(validator['findings'], list):
                raise ValueError
            findings.extend((validator['validator'], finding) for finding in validator['findings'])
        rules = {}
        severity_counts = Counter()
        verified = []
        # Both exporters emit every occurrence in validator and finding order, including INFO.
        for (validator, finding), result in zip(findings, results, strict=True):
            check, severity, message, category = (finding['check_name'], finding['severity'],
                                                   finding['message'], finding['category'])
            if not all(isinstance(value, str) for value in (check, severity, message, category)):
                raise ValueError
            validator_id, check_id = rule_component(validator), rule_component(check)
            rule_id = validator_id if check_id == validator_id else f'{validator_id}/{check_id}'
            level = SARIF_LEVELS[severity]
            severity_counts[severity] += 1
            props = result['properties']
            if (result['ruleId'] != rule_id or result['level'] != level or props['validator'] != validator
                    or props['checkName'] != check or props['category'] != category or props['severity'] != severity
                    or props.get('metadata', {}) != (finding['metadata'] or {})):
                raise ValueError
            path, line = check_location(result, finding, workspace)
            verified.append((category, severity, check, path, line))
            # Rule descriptors are shared. The last occurrence sets the default level.
            rules[rule_id] = {'id': rule_id, 'name': check, 'shortDescription': {'text': check},
                              'defaultConfiguration': {'level': level}}
        if driver['rules'] != [rules[rule_id] for rule_id in sorted(rules)]:
            raise ValueError
    except (AttributeError, KeyError, IndexError, OSError, TypeError, ValueError) as error:
        raise EvidenceError('the SARIF report is invalid or disagrees with JSON') from error
    if any(severity_counts[severity] != report['severity_counts'][severity] for severity in SEVERITIES):
        raise EvidenceError('the JSON severity counts disagree with its finding records')
    if len(verified) != report['finding_counts']['raw_occurrences']:
        raise EvidenceError('the JSON raw finding count disagrees with its finding records')
    return verified


def read_reports(directory, status, minimum, workspace):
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
            or any(type(counts.get(k)) is not int or counts[k] < 0 for k in SEVERITIES)):
        raise EvidenceError('the JSON report has an invalid verdict or counts')
    if passed != (status == '0') or passed != (verdict == 'passed') or (passed and incomplete):
        raise EvidenceError('the JSON verdict contradicts the exit status')
    if verdict == 'incomplete' and not incomplete:
        raise EvidenceError('the JSON incomplete verdict has no incomplete scanner')
    quality = report.get('quality_summary')
    score = quality[0].get('overall_score') if isinstance(quality, list) and quality and isinstance(quality[0], dict) else None
    if type(score) not in (int, float) or not 0 <= score <= 100:
        score = None
    if passed and (score is None or score < minimum):
        raise EvidenceError('the JSON report passes without a valid quality score at the configured minimum')
    check_markdown(markdown, report)
    findings = check_sarif(document, report, workspace)
    return {'status': verdict, 'incomplete_scanner_count': len(incomplete), 'quality_score': score,
            'severity_counts': {key: counts[key] for key in SEVERITIES}}, findings


def finding_index(findings, workspace):
    """Project verified findings onto reviewed labels and committed file coordinates."""
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=workspace,
                                           stderr=subprocess.DEVNULL).decode('ascii').strip()
        if not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', revision):
            raise ValueError
        paths = subprocess.check_output(['git', 'ls-tree', '-rz', '--name-only', revision],
                                        cwd=workspace, stderr=subprocess.DEVNULL)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise EvidenceError('the checked-out Git tree could not be indexed') from error
    files = {os.fsdecode(path): index for index, path in enumerate(paths.split(b'\0')) if path}
    index = []
    for category, severity, check, path, line in findings:
        public_category = category if category in PUBLIC_CATEGORIES else 'other'
        item = {'category': public_category, 'severity': severity}
        if check in PUBLIC_CHECKS.get(category, ()):
            item['check'] = check
        if category in LOCATED_CATEGORIES and path in files:
            item['file_index'] = files[path]
            if line is not None:
                item['line'] = line
        index.append(item)
    return {'revision': revision, 'findings': index}


def summarize(report, mode):
    counts = report['severity_counts']
    score = report['quality_score'] if report['quality_score'] is not None else 'unknown'
    return '\n'.join([f'## SkillEvaluator Tier 1: {report["status"]} ({mode})', '',
                      '| Quality | Critical | High | Medium | Low |', '| --- | --- | --- | --- | --- |',
                      '| ' + ' | '.join(str(value) for value in
                                        (score, *(counts[name] for name in SEVERITIES))) + ' |',
                      '', f'Incomplete scanners: {report["incomplete_scanner_count"]}', '',
                      'The artifact contains this summary and a privacy-filtered finding index.', ''])


def write_summary(text):
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as stream:
            stream.write(text)


def main(directory, status, mode, public_dir):
    if mode not in ('advisory', 'enforce'):
        print('::error::TIER1_MODE must be advisory or enforce.')
        return 2
    try:
        minimum = int(os.environ.get('TIER1_MIN_SCORE', ''))
        if not 0 <= minimum <= 100:
            raise ValueError
    except ValueError:
        print('::error::TIER1_MIN_SCORE must be an integer from 0 to 100.')
        return 2
    if status == 'unavailable':
        write_summary(f'## SkillEvaluator Tier 1: NOT SCANNED ({mode})\n\nThe scanner could not be installed; this is not a pass.\n')
        print('::warning::NOT SCANNED: SkillEvaluator could not be installed.')
        return 1 if mode == 'enforce' else 0
    try:
        workspace = Path.cwd().resolve()
        report, findings = read_reports(directory, status, minimum, workspace)
        index = finding_index(findings, workspace)
    except EvidenceError as error:
        print(f'::error::SkillEvaluator did not complete: {error}.')
        return 2
    summary = summarize(report, mode)
    public = Path(public_dir)
    public.mkdir(parents=True, exist_ok=True)
    (public / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (public / 'summary.md').write_text(summary, encoding='utf-8')
    (public / 'findings.json').write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')
    write_summary(summary)
    if output := os.environ.get('GITHUB_OUTPUT'):
        with open(output, 'a', encoding='utf-8') as stream:
            stream.write('bundle_ready=true\n')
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
