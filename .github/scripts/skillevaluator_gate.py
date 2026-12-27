#!/usr/bin/env python3
"""Validate SkillEvaluator evidence and publish a summary and a safe finding index.

usage: skillevaluator_gate.py REPORTS_DIR SCAN_STATUS advisory|enforce PUBLIC_DIR
Run from the root of the scanned checkout. Reads TIER1_MIN_SCORE from the environment.
"""
from collections import Counter
import errno
from functools import lru_cache
import hashlib
import html
import json
import math
from operator import itemgetter
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata
from urllib.parse import quote


SEVERITIES = ('critical', 'high', 'medium', 'low')
SARIF_LEVELS = dict(critical='error', high='error', medium='warning', low='note', info='note')
SKILL_WIDE_NOTE = 'This finding applies to the whole skill and is reported at its manifest.'
RESULT_LABELS = {'passed': '✅', 'failed': '❌', 'incomplete': '⚠️ INCOMPLETE', 'skipped': '⏭️ SKIPPED'}
QUALITY_COLUMNS = ('correctness', 'discoverability', 'reliability', 'efficiency')
QUALITY_VALIDATOR = 'QUALITY'
HARNESS_VALIDATOR = 'Harness Compatibility'
CODE_RISK_VALIDATOR = 'Code Risk Analysis'
# SkillEvaluator 1.5.0, validate --type skill --tiers 1, with the default check selection.
TIER1_VALIDATORS = {
    'Schema & Repository Governance': 'schema',
    'Semantic Version Validation': 'version',
    'Security Scan': 'security',
    'PII Scan': 'pii',
    'License Compliance': 'license',
    CODE_RISK_VALIDATOR: 'code-integrity',
    'Secrets Detection': 'code-integrity',
    'Code Integrity & Hygiene': 'code-integrity',
    'Unicode Smuggling Detection': 'unicode',
    QUALITY_VALIDATOR: 'quality',
    'SCRIPT_LINT': 'lint',
    HARNESS_VALIDATOR: 'harness',
}
EXTERNAL_SCANNERS = {'Security Scan': 'skillspector', CODE_RISK_VALIDATOR: 'bandit', 'Secrets Detection': 'gitleaks'}
HARNESS_SKIP = 'No supported skills or plugins found'
MARKDOWN_LIMIT = 10
MARKDOWN_SEVERITY = dict(critical='[CRIT]', high='[HIGH]', medium='[MED]', low='[LOW]', info='[INFO]')
PRIORITY = {severity: rank for rank, severity in enumerate(MARKDOWN_SEVERITY)}
MARKDOWN_ENTITIES = {ord(char): f'&#{ord(char)};' for char in '#\\`*_[]@'}
FINDINGS_TABLE = '| Severity | Issue | Location |'
FINDINGS_DETAILS = '<summary>View Details</summary>'
# Reviewed category names from the Tier 1 validators. Only these categories can carry
# a coordinate, and only when it points to a file in the checked-out Git tree.
LOCATED_CATEGORIES = frozenset({'BANDIT', 'DEPENDENCY', 'HYGIENE', 'LICENSE', 'QUALITY',
                               'SCHEMA', 'SCRIPT_LINT', 'SECURITY', 'UNICODE', 'VERSION'})
PUBLIC_CATEGORIES = LOCATED_CATEGORIES | {'PII', 'SECRET', 'SCAN'}
# Bandit 1.9.4 built-in checks and SkillSpector 2.13.7 static rule IDs. The
# suffix of a Bandit check and the SkillSpector pattern may contain source text.
BANDIT_RULE_IDS = frozenset('''
    B001 B101 B102 B103 B104 B105 B106 B107 B108 B110 B112 B113 B201 B202
    B301 B302 B303 B304 B305 B306 B307 B308 B310 B311 B312 B313 B314 B315 B316
    B317 B318 B319 B320 B321 B323 B324 B401 B402 B403 B404 B405 B406 B407 B408
    B409 B411 B412 B413 B415 B501 B502 B503 B504 B505 B506 B507 B508 B509
    B601 B602 B603 B604 B605 B606 B607 B608 B609 B610 B611 B612 B613 B614 B615
    B701 B702 B703 B704
'''.split())
SKILLSPECTOR_RULE_IDS = frozenset('''
    AE1 AE2 AE3 AE4 AE5 AE6 AR1 AR2 AR3 AS1 AS2 AS3 AST1 AST2 AST3 AST4 AST5 AST6 AST7 AST8 AST9 AST10
    BH1 BH2 BH3 BH4 DS1 DS2 DS3 DS4 E1 E2 E3 E4 E5 EA1 EA2 EA3 EA4 EA5 LP1 LP2 LP3 LP4 MP1 MP2 MP3
    OH1 OH2 OH3 P1 P2 P3 P4 P5 P6 P7 P8 P9 PE1 PE2 PE3 PE4 PE5 PS0 PS1 PS2 PS3 PS4 RA1 RA2 RP1 RP2 RP3
    SC1 SC2 SC3 SC4 SC5 SC6 SC7 SC8 SC9 SC10 SSRF1 SSRF2 SSRF3 TM1 TM2 TM3 TM4 TP1 TP2 TP3 TP4 TR1 TR2 TR3
    TT1 TT2 TT3 TT4 TT5 TT6 YR1 YR2 YR3 YR4
'''.split())
PUBLIC_CHECKS = {
    'HYGIENE': frozenset({'dead_link', 'invalid_local_link', 'symlink_outside_skill'}),
    'LICENSE': frozenset({'blocked_license', 'frontmatter_license_mismatch', 'license_file_mismatch', 'unknown_license',
                          'unrecognized_license_file', 'unsupported_license_expression'}),
    'PII': frozenset({'personal_paths', 'home_paths', 'emails', 'ownership_emails', 'phone_numbers', 'ssn',
                      'ip_addresses', 'database_credentials', 'jwt_tokens', 'hardcoded_secrets', 'webhook_urls',
                      'aws_identifiers', 'github_tokens', 'private_keys', 'credit_cards', 'crypto_addresses',
                      'mac_addresses', 'gps_coordinates'}),
    'QUALITY': frozenset({'skill_discovery', 'skill_manifest', 'quality_score',
                          *(f'quality_{name}' for name in QUALITY_COLUMNS)}),
    'SCAN': frozenset({'skillspector_hook_waiver_applied', 'skillspector_passive_png_exclusion',
                       'skillspector_reference_caveats'}),
    'SCHEMA': frozenset('''author_format author_missing author_without_email body_heading body_recommended_section
        body_required_section duplicate_key file_readable folder_hierarchy folder_structure frontmatter_checks_skipped
        frontmatter_content frontmatter_field frontmatter_format line_count manifest_exists manifest_naming
        metadata_id_duplicate metadata_id_format metadata_id_missing name_consistency naming_convention
        skill_discovery unexpected_file yaml_complexity yaml_syntax'''.split()),
    'SCRIPT_LINT': frozenset({'node_scripts_not_linted', 'read_error', 'parser_limit', 'flat_script', 'deep_nesting',
                             'magic_numbers', 'missing_shebang', 'no_input_validation'}),
    'SECURITY': frozenset({'skillspector_hook_payload_unverified', 'skillspector_risk_score'}),
    'UNICODE': frozenset({'ascii_smuggling_payload', 'bidi_override', 'bom_marker', 'consecutive_invisible_run',
                          'deprecated_format_control', 'isolated_invisible_char', 'long_invisible_run',
                          'suspicious_invisible_chars'}),
    'VERSION': frozenset({'previous_version_semver', 'version_missing', 'version_monotonic', 'version_semver'}),
}


class EvidenceError(ValueError):
    """The reports do not show that a scan finished."""


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError
    return fields


def finite_number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError
    return value


def load(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique_fields,
                           parse_constant=finite_number, parse_float=finite_number)
    except (OSError, ValueError, RecursionError) as error:
        raise EvidenceError('a JSON report is unreadable') from error
    if not isinstance(value, dict):
        raise EvidenceError('a JSON report is not an object')
    return value


def bandit_not_applicable(result):
    # The code risk check records one of these when it discovers no Python to scan.
    return any(re.fullmatch(r'Found 0 Python, \d+ Shell, \d+ JavaScript/TypeScript files', message)
               for message in result['legacy']['messages']) or any(
        detail['check'] == 'code_file_discovery'
        and detail['metadata'] == {'file_counts': {'py': 0, 'sh': 0, 'js': 0}}
        for detail in result.get('success_details', ()))


def check_execution(result):
    """A producer marker and a scanner version alone do not prove work."""
    name, summary, legacy = result['validator'], result['summary'], result['legacy']
    findings, details = result['findings'], result['success_details']
    counts = Counter(finding['severity'] for finding in findings)
    if (not isinstance(details, list) or not isinstance(summary, dict)
            or not {'checks_performed', 'files_scanned'} <= summary.keys()
            or any(not isinstance(item[key], str) for item in details for key in ('check', 'message'))
            or any(type(value) is not int or value < 0 for value in summary.values())
            or any(summary[key + '_count'] != counts[key] for key in SEVERITIES)
            or any(not isinstance(legacy[key], list) or not all(isinstance(item, str) for item in legacy[key])
                   for key in ('messages', 'errors', 'warnings'))
            or any(summary[key] != len(legacy[key]) for key in ('errors', 'warnings'))):
        raise ValueError
    receipts = result.get('scanners', {})
    scanner = EXTERNAL_SCANNERS.get(name)
    allowed = {scanner} if scanner else set()
    if name == CODE_RISK_VALIDATOR:
        allowed.add('semgrep')
    reported = result.get('reported_incomplete_scans', [])
    gaps = result['incomplete_scans']
    if (not isinstance(receipts, dict) or not receipts.keys() <= allowed or not set(gaps) <= allowed
            or any(not isinstance(version, str) or not version.strip() for version in receipts.values())
            or not isinstance(reported, list) or not set(reported) <= set(gaps) & receipts.keys()):
        raise ValueError
    work = summary['checks_performed'] or summary['files_scanned'] or details or findings
    if result['passed'] and (summary['errors'] or result.get('confirmed_failure') or result.get('gate_failures')):
        raise ValueError
    if result['skipped']:
        if work or receipts:
            raise ValueError
        return
    no_python = name == CODE_RISK_VALIDATOR and bandit_not_applicable(result)
    if scanner and scanner not in gaps and scanner not in receipts and not no_python:
        raise ValueError
    blocking = any(finding['severity'] in ('critical', 'high') or (
        finding['severity'] == 'medium' and (finding['metadata'] or {}).get('fail_on_medium') is True)
        for finding in findings)
    if (result['status'] == 'passed' and not (work or no_python)
            or result['status'] != 'failed' and (blocking or result.get('confirmed_failure'))):
        raise ValueError


def check_validators(report):
    """Reconcile the pinned command's validator lineup and gate outcomes."""
    try:
        results = report['results']
        if (report['version'] != '1.5.0' or not isinstance(results, list)
                or type(report['total_validators']) is not int or report['total_validators'] != len(results)
                or Counter(result['validator'] for result in results) != Counter(TIER1_VALIDATORS.keys())):
            raise ValueError
        outcomes = Counter()
        incomplete = []
        for result in results:
            name, status, passed = result['validator'], result['status'], result['passed']
            skipped, reason, scanners = result['skipped'], result['skip_reason'], result['incomplete_scans']
            findings = result['findings']
            if (result['publication_evidence'] != {'schema_version': 1, 'producer': 'skillevaluator.tier1',
                                                   'tier': 1, 'check_id': TIER1_VALIDATORS[name]}
                    or any(type(result['publication_evidence'][key]) is not int for key in ('schema_version', 'tier'))
                    or status not in RESULT_LABELS or type(skipped) is not bool
                    or passed is not (status in ('passed', 'skipped'))
                    or skipped != (status == 'skipped') or not isinstance(findings, list)
                    or not isinstance(scanners, list) or len(scanners) != len(set(scanners))
                    or (scanners and status not in ('failed', 'incomplete'))
                    or (status == 'incomplete' and not scanners)
                    or ('quality' in result and name != QUALITY_VALIDATOR)):
                raise ValueError
            if skipped:
                if name != HARNESS_VALIDATOR or reason != HARNESS_SKIP or not passed or findings:
                    raise ValueError
            elif reason is not None:
                raise ValueError
            check_execution(result)
            outcomes[status] += 1
            incomplete.extend(scanners)
        expected = 'failed' if 'failed' in outcomes else 'incomplete' if 'incomplete' in outcomes else 'passed'
        totals = {'skipped': outcomes['skipped'], 'advisory_skipped': 0,
                  **{key: sum(row['summary'][key] for row in results) for key in ('errors', 'warnings')}}
        if (report['overall_status'] != expected or report['incomplete_scans'] != list(dict.fromkeys(incomplete))
                or any(type(report['total_' + key]) is not int or report['total_' + key] != count
                       for key, count in totals.items())):
            raise ValueError
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise EvidenceError('the JSON report lacks the required Tier 1 validator evidence or has a contradictory verdict') from error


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


def check_markdown_quality(table, quality):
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
    if table != expected:
        raise ValueError


def markdown_characters(value, *, preserve_newlines=False):
    normalized = value.replace('\r\n', '\n').replace('\r', '\n')
    safe = []
    for char in normalized:
        category = unicodedata.category(char)
        if category.startswith('C') or category in ('Zl', 'Zp'):
            char = '\n' if preserve_newlines and char == '\n' else ' '
        safe.append(char)
    return ''.join(safe)


def markdown_text(value, *, path=False, table=True):
    text = markdown_characters(value)
    if not path:
        text = ' '.join(text.split())
    escaped = html.escape(text, quote=False).translate(MARKDOWN_ENTITIES)
    return escaped.replace('|', '&#124;') if table else escaped


def finding_location(finding):
    path, line = finding['file_path'], finding['line_number']
    return f'{path}:{line}' if line else str(path)


def markdown_finding_detail(number, finding, location):
    lines = [f"**{number}. {markdown_text(finding['message'], table=False)}**", f'- File: `{location}`',
             f"- Check: `{finding['check_name']}`", f"- Finding ID: `{finding['finding_id']}`",
             f"- Occurrence ID: `{finding['occurrence_id']}`"]
    paths = []
    for key, value in (finding['metadata'] or {}).items():
        key = key.casefold()
        if (key == 'path' or key.startswith('path_') or key.endswith('_path')) and isinstance(value, str) and value:
            if value not in paths:
                paths.append(value)
    if paths:
        lines.append('- Related paths: ' + ' <-> '.join(f'`{path}`' for path in paths))
    if finding['line_content']:
        content = finding['line_content'].strip()
        if len(content) > 60:
            content = content[:57] + '...'
        lines.append(f'- Content: `{content}`')
    if finding['suggestion']:
        lines.append(f"- Fix: {finding['suggestion']}")
    return lines


def markdown_findings(findings):
    table = [FINDINGS_TABLE, '|----------|-------|----------|']
    details = ['<details>', FINDINGS_DETAILS, '']
    for number, finding in enumerate(findings[:MARKDOWN_LIMIT], 1):
        severity = finding['severity']
        # This command does not enable the optional LLM verification annotations.
        message = finding['message'].replace('\r\n', '\n').replace('\r', '\n')
        message = '<br>'.join(markdown_text(line) for line in message.split('\n'))
        location = finding_location(finding)
        cell = html.escape(markdown_characters(location, preserve_newlines=True), quote=False)
        cell = cell.replace('|', '&#124;').replace('`', '&#96;').replace('\n', '<br>')
        table.append(f'| {MARKDOWN_SEVERITY[severity]} {severity.upper()} | {message} | <code>{cell}</code> |')
        details.extend([*markdown_finding_detail(number, finding, location), ''])
    remaining = len(findings) - MARKDOWN_LIMIT
    if remaining > 0:
        table.append(f'| ... | *{remaining} more issues* | |')
        details.extend([f'*... and {remaining} more issues*', ''])
    return [*table, '', *details, '</details>', '']


def independent_diagnostics(result):
    # Legacy messages mirror findings, sometimes with a collection label
    # moved from the location to the beginning of the line.
    mirrors = set()
    for finding in result['findings']:
        text = f"[{finding['category']}-{finding['severity'].upper()}] {finding['message']} in "
        location = finding_location(finding)
        prefix = ''
        mirrors.add(text + location)
        while location.startswith('[') and '] ' in location:
            label, _, location = location.partition('] ')
            prefix += label + '] '
            mirrors.add(prefix + text + location)
    return ([line for line in result['legacy'][key] if line not in mirrors] for key in ('errors', 'warnings'))


def markdown_result(result, errors, warnings):
    """Render the pinned Tier 1 result as a unit, including diagnostics without a finding."""
    status, quality = result['status'], result.get('quality', {})
    label = RESULT_LABELS[status]
    if status in ('passed', 'failed') and quality.get('grade'):
        label += f" {quality['grade']}"
    lines = [f"### {label} {result['validator']}"]
    if result['description']:
        lines.append(f"*{result['description']}*")
    lines.append('')
    if quality.get('dimensions'):
        lines.extend([f"**Overall: {quality['overall_score']:.1f}/100 (Grade: {quality.get('grade', '?')})** "
                      f"| Skill Type: {quality.get('skill_type', 'unknown')}", '',
                      '| Dimension | Score | Weight |', '|-----------|-------|--------|'])
        for name, data in quality['dimensions'].items():
            lines.append(f"| {name.title()} | {data.get('score', 0):.1f} | {data.get('weight', 0) * 100:.0f}% |")
        lines.append('')
    reference = result.get('skillspector_reference_summary')
    if reference and status != 'passed':
        qualifier = 'at least ' if reference['reference_occurrences_truncated'] else ''
        lines.extend([f"- skillspector could not completely inspect {reference['affected_artifacts']} referenced "
                      f"artifact(s) across {qualifier}{reference['reference_occurrences']} reference occurrence(s); "
                      "each AE1 finding names the artifact and any reasons SkillSpector gave", ''])

    gaps, findings = result['incomplete_scans'], result['findings']
    if result['skipped']:
        lines.append(f"- Skip reason: {markdown_text(result['skip_reason'], table=False)}")
    elif status == 'passed':
        if result['success_details']:
            lines.extend(f"- [OK] **{item['check']}**: {item['message']}" for item in result['success_details'])
        elif result['legacy']['messages']:
            lines.extend(f'- {item}' for item in result['legacy']['messages'])
        else:
            lines.append('- All checks passed')
        if findings:
            lines.extend(['', f'**Non-blocking findings: {len(findings)}**', ''])
    else:
        if gaps:
            lines.extend([f"**Incomplete scanners:** {', '.join(gaps)}", ''])
        summary = result['summary']
        lines.extend([f"**{summary['errors']} errors, {summary['warnings']} warnings**", ''])
        if errors:
            lines.extend(['**Execution errors:**' if gaps else '**Errors:**', ''])
            lines.extend(f'- ❌ {html.escape(item, quote=False)}' for item in errors[:MARKDOWN_LIMIT])
            if len(errors) > MARKDOWN_LIMIT:
                lines.append(f'- *... and {len(errors) - MARKDOWN_LIMIT} more errors*')
            lines.append('')
    if findings:
        lines.extend(markdown_findings(findings))
    if gaps and not errors:
        lines.extend(f'- ⚠️ {html.escape(item, quote=False)}' for item in warnings[:MARKDOWN_LIMIT])
    return [*lines, '']


def finding_locations(finding):
    """Include locations folded into a single PII or quality record by 1.5.0."""
    path, line = finding['file_path'], finding['line_number']
    yield finding['occurrence_id'], path, line
    metadata = finding['metadata'] or {}
    extra = metadata.get('occurrences')
    if not isinstance(extra, list):
        return
    for location in extra:
        if not isinstance(location, dict) or 'file' not in location:
            continue
        file, number = location['file'], location.get('line')
        if (file, number) == (path, line):
            continue
        # Finding.location_occurrence_id uses an empty source snippet here.
        parts = [finding['finding_id'], str(file or '').replace('\\', '/'),
                 '' if number is None else str(number), '']
        if metadata.get('collection_skill_path'):
            parts.append(str(metadata['collection_skill_path']))
        identity = '\x1f'.join(parts).encode('utf-8', 'surrogatepass')
        yield 'SEO-' + hashlib.sha256(identity, usedforsecurity=False).hexdigest()[:20], file, number


def group_locations(entries):
    locations = {}
    reported = 0
    for finding, validator in entries:
        for key, path, line in finding_locations(finding):
            reported += 1
            if not isinstance(key, str) or not key:
                raise ValueError
            item = locations.setdefault(key, dict(occurrence_id=key, file_path=path,
                                                  line_number=line, validator=validator))
            if validator != item['validator']:
                item['validators'] = sorted({*item.get('validators', ()), item['validator'], validator})

    def order(item):
        line = item['line_number']
        return (str(item['file_path'] or ''), line if isinstance(line, int) else 0,
                item['validator'], item['occurrence_id'])

    return sorted(locations.values(), key=order), reported - len(locations)


def reconcile_findings(results, counts):
    """Rebuild both the per-validator and overall counts from raw evidence."""
    records = {}
    raw = dict.fromkeys(PRIORITY, 0)
    unique = dict.fromkeys(PRIORITY, 0)
    for result in results:
        for finding in result['findings']:
            raw[finding['severity']] += 1
            key = finding['finding_id']
            if not isinstance(key, str) or not key:
                raise ValueError
            records.setdefault(key, []).append((finding, result['validator']))

    groups = []
    duplicates = distinct = 0
    for key, entries in records.items():
        locations, repeated = group_locations(entries)
        duplicates += repeated
        distinct += len(locations)
        first = entries[0][0]
        severity = min((finding['severity'] for finding, _ in entries), key=PRIORITY.get)
        unique[severity] += 1
        group = {field: first[field] for field in ('category', 'check_name', 'message', 'suggestion', 'metadata')}
        group.update(finding_id=key, severity=severity, validators=sorted({validator for _, validator in entries}),
                     occurrences=locations, occurrence_count=len(locations))
        groups.append(group)
    expected = dict(raw_by_severity=raw, unique_by_severity=unique, raw_occurrences=sum(raw.values()),
                    distinct_occurrences=distinct, unique_findings=len(groups), duplicates_removed=duplicates,
                    occurrences_grouped=distinct - len(groups))
    # JSON distinguishes booleans and floats from integer counts.
    if json.dumps(counts, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError
    return groups


def check_markdown_reconciliation(table, report):
    validators = report['results']
    for result in validators:
        reconcile_findings([result], result['finding_counts'])
    groups = reconcile_findings(validators, report['finding_counts'])
    by_id = itemgetter('finding_id')
    if (not isinstance(report['finding_groups'], list)
            or sorted(report['finding_groups'], key=by_id) != sorted(groups, key=by_id)
            or any(type(group['occurrence_count']) is not int for group in report['finding_groups'])):
        raise ValueError
    detailed = {finding['finding_id'] for result in validators for finding in result['findings'][:MARKDOWN_LIMIT]}

    expected = []
    if groups:
        expected.extend(['| Finding ID | Severity | Finding | Occurrences | Validators |',
                         '|------------|----------|---------|-------------|------------|'])
        prioritized = sorted(groups, key=lambda group: (PRIORITY[group['severity']],
                                                        -group['occurrence_count'], group['finding_id']))
        for group in prioritized[:MARKDOWN_LIMIT]:
            finding_id = group['finding_id']
            message = markdown_text(group['message'])
            if finding_id not in detailed:
                located = next((item for item in group['occurrences'] if item['file_path'] and item['line_number']), None)
                if located:
                    message += f'<br><code>{markdown_text(finding_location(located), path=True)}</code>'
            validators = markdown_text(', '.join(group['validators']))
            expected.append(f"| `{finding_id}` | {group['severity'].upper()} | {message} "
                            f"| {group['occurrence_count']} | {validators} |")
        if len(groups) > MARKDOWN_LIMIT:
            expected.append(f'| ... | | *{len(groups) - MARKDOWN_LIMIT} more unique findings* | | |')
    if table != expected:
        raise ValueError


def check_markdown(markdown, report):
    """Check the reported summary, reconciliation and validator evidence against JSON."""
    try:
        validators = report['results']
        outcomes = Counter(result['status'] for result in validators)
        skipped = outcomes['skipped']
        unfinished = sum(bool(result['incomplete_scans']) for result in validators)
        verdict = report['overall_status']
        status_label = RESULT_LABELS[verdict]
        if verdict != 'incomplete':
            status_label += f' {verdict.upper()}'
        header, _, rest = markdown.partition('\n## Summary\n')
        prelude, _, results = rest.partition('\n## Results\n')
        summary, *sections = re.split(r'^## ', prelude, flags=re.M)
        expected = ['| Metric | Value |', '|--------|-------|', f'| Validator Results | {len(validators)} |',
                    f'| Validators Run | {len(validators) - skipped} |', f"| ✅ Passed | {outcomes['passed']} |",
                    f"| ❌ Failed | {outcomes['failed']} |", f'| ⚠️ Incomplete | {unfinished} |']
        if skipped:
            expected.append(f'| ⏭️ Skipped | {skipped} |')
        expected.extend([f'| Total Issues | {markdown_issues(report)} |',
                         f"| Duplicate Occurrences Reconciled | {report['finding_counts']['duplicates_removed']} |"])
        if (not header.startswith('# SkillEvaluator Validation Report\n')
                or re.findall(r'^\*\*Status:\*\* .*$', header, re.M) != [f'**Status:** {status_label}']
                or summary.strip().splitlines() != expected):
            raise ValueError
        quality = [row['quality'] for row in validators if 'quality' in row]
        if report.get('quality_summary', []) != quality:
            raise ValueError
        names = [section.partition('\n')[0] for section in sections]
        if names != (['Finding Reconciliation'] if report['finding_groups'] else []) + (['Quality Score'] if quality else []):
            raise ValueError
        tables = {name: section.partition('\n')[2].strip().splitlines()
                  for name, section in zip(names, sections)}
        check_markdown_reconciliation(tables.get('Finding Reconciliation', []), report)
        check_markdown_quality(tables.get('Quality Score', []), quality)

        # Compare complete bodies instead of searching for headings in raw
        # source excerpts, which can themselves contain Markdown headings.
        lines = ['']
        error_count = warning_count = 0
        for result in validators:
            errors, warnings = independent_diagnostics(result)
            error_count += len(errors)
            warning_count += sum(not item.startswith('Workflow scope: ') for item in warnings)
            lines.extend(markdown_result(result, errors, warnings))
        lines.extend(['---', '*Generated by SkillEvaluator*'])
        rendered = '\n'.join(lines).encode('utf-8', 'backslashreplace').decode('utf-8')
        if (results != rendered.replace('\r\n', '\n').replace('\r', '\n')
                or error_count != report['message_counts']['independent_errors']
                or warning_count != report['message_counts']['independent_warnings']):
            raise ValueError
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError) as error:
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
    expected_message = {'text': message}
    if suggestion := finding['suggestion']:
        if finding['check_name'].startswith('quality_'):
            message = markdown_text(message, table=False)
            suggestion = markdown_text(suggestion, table=False)
        expected_message['markdown'] = f'{message}\n\n**Suggestion:** {suggestion}'
    if result['locations'] != [{'physicalLocation': location}] or result['message'] != expected_message:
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
        if (driver['name'] != 'SkillEvaluator' or driver['version'] != report['version'] or not isinstance(results, list)
                or not isinstance(invocations, list) or len(invocations) != 1
                or run['properties']['status'] != report['overall_status']
                or invocations[0]['executionSuccessful'] is not (not report['incomplete_scans'])):
            raise ValueError
        notifications = [{'descriptor': {'id': f'incomplete/{tool}'}, 'level': 'error',
                          'message': {'text': f'{tool} scan did not complete'}} for tool in report['incomplete_scans']]
        if invocations[0].get('toolExecutionNotifications', []) != notifications:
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
    return verified


def read_reports(directory, status, minimum, workspace):
    if status not in ('0', '1'):
        raise EvidenceError('the scanner did not finish normally')
    directory = Path(directory)
    found = set(directory.glob('skillevaluator-output-*'))
    sarifs = [path for path in found if path.name.endswith('.sarif.json')]
    if len(sarifs) != 1:
        raise EvidenceError('expected exactly one set of reports')
    sarif = sarifs[0]
    base = sarif.name[:-len('.sarif.json')]
    if (found != {sarif, directory / (base + '.md'), directory / (base + '.json')}
            or any(path.is_symlink() or not path.is_file() for path in found)):
        raise EvidenceError('expected exactly one set of regular report files')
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
    check_validators(report)
    quality_result = next(row for row in report['results'] if row['validator'] == QUALITY_VALIDATOR)
    if quality_result['passed'] and (score is None or score < minimum):
        raise EvidenceError('the quality check passes without a valid score at the configured minimum')
    check_markdown(markdown, report)
    findings = check_sarif(document, report, workspace)
    return {'status': verdict, 'incomplete_scanner_count': len(incomplete), 'quality_score': score,
            'severity_counts': {key: counts[key] for key in SEVERITIES}}, findings


def public_rule_id(category, check):
    if check in PUBLIC_CHECKS.get(category, ()):
        return check
    if category == 'BANDIT':
        rule_id, separator, _ = check.partition(':')
        if separator and rule_id in BANDIT_RULE_IDS:
            return rule_id
    if category == 'SECURITY':
        _, separator, suffix = check.rpartition(' (')
        rule_id = suffix.removesuffix(')')
        if separator and suffix.endswith(')') and rule_id in SKILLSPECTOR_RULE_IDS:
            return rule_id
    return None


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
        if rule_id := public_rule_id(category, check):
            item['check'] = rule_id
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
                      'The artifact contains `summary.md`, `summary.json` and `findings.json`.',
                      'Each index entry represents one raw finding. Only reviewed rule IDs and eligible '
                      'committed file locations are included. Raw reports and logs are deleted after the job.',
                      'Resolve `file_index` as a zero-based position in the NUL-separated output of '
                      '`git ls-tree -rz --name-only <revision>` at the revision in the index.', ''])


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
