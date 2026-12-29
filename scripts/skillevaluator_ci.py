#!/usr/bin/env python3
"""Run two complementary keyless Tier 1 scans and check their evidence."""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

LIMIT = 64 * 1024 * 1024
EXCLUDED = {'rig-3d', 'production-pilot'}
VERSION = '1.5.0'
REPORT = 'skillevaluator-tier1'
SUFFIXES = ('.json', '.md', '.sarif.json')
SECURITY = 'Security Scan'
DEPENDENCY = 'Dependency Vulnerability Audit'
RISK = 'Code Risk Analysis'
SECRETS = 'Secrets Detection'
SCANNERS = {SECURITY: {'skillspector'}, DEPENDENCY: {'pip-audit'},
            RISK: {'bandit', 'semgrep'}, SECRETS: {'gitleaks'}}
FULL = {SECURITY, DEPENDENCY, 'Schema & Repository Governance',
        'Semantic Version Validation', 'PII Scan', 'License Compliance',
        RISK, SECRETS, 'Code Integrity & Hygiene',
        'Unicode Smuggling Detection', 'QUALITY', 'SCRIPT_LINT', 'Harness Compatibility'}

REQUIREMENT_GAP = re.compile(
    r'requirements[^\r\n]*\.txt: line [1-9]\d* requires an exact package version; '
    r'URLs, local paths, includes and pip options are not audited'
)
PROJECT_GAP = re.compile(
    r'pyproject\.toml: (?:no static PEP 621 project metadata; supply pinned requirements\.txt'
    r'|dynamic dependency metadata is unsupported; supply pinned requirements\.txt'
    r'|Poetry dependency metadata is not audited; supply pinned requirements\.txt'
    r'|optional-dependencies must be a table of requirement lists'
    r'|(?:dependencies|optional group [^\r\n]+) must be a list'
    r'|(?:dependencies|optional group [^\r\n]+), declaration [1-9]\d*: '
    r'(?:invalid requirement|URL/path dependencies are unsupported|environment marker cannot be evaluated'
    r'|an exact version pin is required; supply resolved requirements\.txt))'
)
AUDIT_SKIP = re.compile(
    r'requirements[^\r\n]*\.txt: pip-audit skipped [1-9]\d* dependency\(ies\); scan coverage is incomplete'
)
NON_PYTHON_INVENTORY = re.compile(r'Found 0 Python, \d+ Shell, \d+ JavaScript/TypeScript files')
BANDIT_PASSWORD = re.compile(r"Possible hardcoded password: (['\"])(.*)\1(?: \(CWE-259\))?", re.DOTALL)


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


def dependency_gaps(result):
    """Recognize pinned-parser omissions while still rejecting audit failures."""
    warnings = result['legacy']['warnings']
    mirrors = set()
    for finding in result['findings']:
        location = finding['file_path']
        if finding['line_number']:
            location += f":{finding['line_number']}"
        tag = f"[{finding['category']}-{finding['severity'].upper()}]"
        mirrors.add(f"{tag} {finding['message']} in {location}")
    diagnostics = [warning for warning in warnings if warning not in mirrors]
    gaps = [warning for warning in diagnostics if REQUIREMENT_GAP.fullmatch(warning) or PROJECT_GAP.fullmatch(warning)]
    if gaps and any(warning not in gaps and not AUDIT_SKIP.fullmatch(warning) for warning in diagnostics):
        raise ValueError('dependency audit has an unexplained coverage failure')
    return len(gaps)


def required_scanner(result, checks, no_python):
    validator = result['validator']
    if validator == SECURITY:
        return 'skillspector'
    if validator == SECRETS:
        return 'gitleaks'
    if validator == RISK and 'code_file_discovery' not in checks and not no_python:
        return 'bandit'
    if validator == DEPENDENCY:
        for detail in result['success_details']:
            if (detail['check'] == 'dependency_file_discovery'
                    or detail['check'] == 'pyproject_dependency_discovery'
                    or (detail['check'] == 'pip_audit' and detail['message'].endswith(': no applicable pins to audit'))):
                continue
            return 'pip-audit'
        if result['incomplete_scans'] or result['findings'] or not checks:
            return 'pip-audit'
    return None


def validate_report(data, code, scan):
    if not isinstance(data, dict) or data.get('version') != VERSION or code not in (0, 1):
        raise ValueError('scanner failed or report is invalid')
    results = data.get('results')
    if not isinstance(results, list) or not results or data.get('total_validators') != len(results):
        raise ValueError('missing validator evidence')
    expected = FULL if scan == 'full' else {SECURITY}
    names = [r.get('validator') for r in results if isinstance(r, dict)]
    if len(names) != len(results) or len(names) != len(expected) or set(names) != expected:
        raise ValueError('missing, unexpected or duplicate validators')
    incomplete = []
    totals = dict.fromkeys(('errors', 'warnings', 'critical_count', 'high_count', 'medium_count', 'low_count'), 0)
    for result in results:
        if not isinstance(result, dict) or type(result.get('passed')) is not bool:
            raise ValueError('invalid validator')
        status = result.get('status')
        scans = result.get('incomplete_scans')
        validator = result['validator']
        expected_skip = scan == 'full' and validator == SECURITY
        inapplicable = validator == 'Harness Compatibility' and result.get('skip_reason') == 'No supported skills or plugins found'
        if (status == 'skipped') != (expected_skip or inapplicable):
            raise ValueError('unexpected validator execution state')
        if expected_skip and result.get('skip_reason') != 'skipped with --skip':
            raise ValueError('unexpected skip reason')
        if status not in ('passed', 'failed', 'incomplete', 'skipped') or result['passed'] != (status in ('passed', 'skipped')):
            raise ValueError('contradictory validator status')
        if not isinstance(scans, list) or any(not isinstance(s, str) for s in scans) or len(set(scans)) != len(scans):
            raise ValueError('invalid scanner completeness')
        if status == 'incomplete' and not scans:
            raise ValueError('incomplete validator without scanner evidence')
        if status in ('passed', 'skipped') and scans:
            raise ValueError('passing validator has incomplete scanners')
        allowed = SCANNERS.get(validator, set())
        scanners = result.get('scanners', {})
        if not isinstance(scanners, dict) or any(
                tool not in allowed or not isinstance(version, str) or not version.strip()
                for tool, version in scanners.items()):
            raise ValueError('invalid scanner provenance')
        reported = result.get('reported_incomplete_scans', [])
        if (not isinstance(reported, list) or any(not isinstance(tool, str) for tool in reported)
                or set(reported) - set(scans)):
            raise ValueError('invalid reported scanner gaps')
        gaps = dependency_gaps(result) if validator == DEPENDENCY else 0
        if gaps and 'pip-audit' not in scans:
            raise ValueError('dependency gaps missing from scanner completeness')
        if scans:
            unreported = set(scans) - set(reported)
            known_gaps = gaps and unreported == {'pip-audit'}
            if set(scans) - scanners.keys() or (unreported and not known_gaps):
                raise ValueError('unreported scanner failure')
            incomplete.extend(scans)
        counts = result.get('summary')
        work = ('checks_performed', 'files_scanned')
        if not isinstance(counts, dict) or any(
                type(counts.get(k)) is not int or counts[k] < 0 for k in (*totals, *work)):
            raise ValueError('invalid validator counts')
        findings = result.get('findings')
        details = result.get('success_details')
        if not isinstance(findings, list) or not isinstance(details, list):
            raise ValueError('invalid validator work evidence')
        if status != 'skipped':
            checks = {detail['check'] for detail in details}
            no_python = validator == RISK and any(NON_PYTHON_INVENTORY.fullmatch(message)
                                                  for message in result['legacy']['messages'])
            scanner = required_scanner(result, checks, no_python)
            if scanner and scanner not in scanners:
                raise ValueError('missing required scanner provenance')
            # Code risk can inventory files without having any Bandit input.
            if not (any(counts[key] for key in work) or findings or reported or no_python):
                raise ValueError('validator has no execution evidence')
        elif findings or details or any(counts[key] for key in work) or scanners:
            raise ValueError('skipped validator has execution evidence')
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


def render_formats(report, target):
    from skillevaluator.reporting import MarkdownReporter, SARIFReporter
    from skillevaluator.reporting.finding_summary import finding_counts, summarize_findings
    from skillevaluator.reporting.retained import retained_results

    results = retained_results(report, allowed_tiers={1})
    if report.get('finding_counts') != finding_counts(summarize_findings(results)):
        raise ValueError('JSON finding counts disagree with occurrences')
    markdown = MarkdownReporter(include_timestamp=False).render_all(results)
    # Each pass scans a skill root which is also its repository or copy root.
    sarif = SARIFReporter(workspace_root=target, scan_root=target, include_timestamp=False)
    return markdown, json.loads(sarif.render_all(results))


def markdown_evidence(markdown):
    lines = markdown.splitlines()
    if not lines or lines[0] != '# SkillEvaluator Validation Report':
        raise ValueError('missing Markdown header')
    statuses = [line for line in lines if line.startswith('**Status:**')]
    if markdown.count('\n## Summary\n') != 1:
        raise ValueError('missing or duplicate Markdown summary')
    # The header can include a generation timestamp. Compare everything
    # from the summary onward, including reconciliation and validator details.
    return statuses, markdown.partition('\n## Summary\n')[2].rstrip('\n')


def sarif_evidence(sarif):
    if sarif['version'] != '2.1.0' or len(sarif['runs']) != 1:
        raise ValueError('invalid SARIF run')
    run = sarif['runs'][0]
    driver = run['tool']['driver']
    # The pinned reporter includes normalized URIs and regions on each
    # result, and any additional occurrences in the finding metadata.
    if not isinstance(run['results'], list):
        raise ValueError('missing SARIF results')
    findings = Counter(json.dumps(finding, sort_keys=True) for finding in run['results'])
    # With timestamps off the pinned exporter omits a successful invocation,
    # but always records incomplete scanners, even when findings also fail the run.
    invocations = run.get('invocations', [{'executionSuccessful': True}])
    if not isinstance(invocations, list) or len(invocations) != 1:
        raise ValueError('invalid SARIF invocations')
    invocation = invocations[0]
    successful = invocation['executionSuccessful']
    notifications = invocation.get('toolExecutionNotifications', [])
    if type(successful) is not bool or not isinstance(notifications, list):
        raise ValueError('invalid SARIF execution evidence')
    return driver['name'], driver['version'], run['properties']['status'], findings, successful, notifications


def read_reports(directory, basename, code, scan, target=None):
    try:
        def read(suffix):
            path = directory / (basename + suffix)
            if path.is_symlink() or path.stat().st_size > 32 * 1024 * 1024:
                raise ValueError('invalid scanner output file')
            return path.read_text(encoding='utf-8')

        report = json.loads(read('.json'))
        markdown = read('.md')
        sarif = json.loads(read('.sarif.json'))
        validate_report(report, code, scan)
        expected_md, expected_sarif = render_formats(report, target or Path(report['target_path']))
        if markdown_evidence(markdown) != markdown_evidence(expected_md):
            raise ValueError('Markdown verdict, summary or results disagree')
        if sarif_evidence(sarif) != sarif_evidence(expected_sarif):
            raise ValueError('SARIF verdict or findings disagree')
        return report
    except (OSError, UnicodeError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise ValueError('missing or malformed report') from exc


def load_redactor():
    spec = importlib.util.spec_from_file_location('tier1_redaction', os.environ['SKILLEVALUATOR_CI_REDACTION'])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # This checkout contains minified JavaScript and serialized 3D assets
    # with long lines. Keep a finite limit while inspecting complete values.
    module.MAX_LINE_CHARS = 1024 * 1024
    return module


def source_values(target, redaction):
    def inaccessible(error):
        raise error

    def contents(root):
        for directory, subdirs, names in os.walk(target, onerror=inaccessible):
            subdirs[:] = [name for name in subdirs if name != '.git']
            if any((Path(directory) / name).is_symlink() for name in subdirs):
                raise ValueError('credential preflight encountered a linked directory')
            for name in names:
                if name != '.git':
                    relative = (Path(directory) / name).relative_to(target)
                    yield root.read_bytes(relative, redaction.MAX_FILE_BYTES)[0]

    with redaction.SecureRoot(target) as root:
        return redaction.collect_sensitive_bytes(contents(root))


def bandit_passwords(report):
    # Bandit B105/B106/B107 quote values that can be shorter than the
    # credential patterns used by the source preflight.
    values = set()
    for result in report['results']:
        for finding in result['findings']:
            if finding['category'] != 'BANDIT' or finding['check_name'].partition(':')[0] not in {'B105', 'B106', 'B107'}:
                continue
            match = BANDIT_PASSWORD.fullmatch(finding['message'])
            if not match:
                raise ValueError('unrecognized Bandit password finding')
            if match[2]:
                values.add(match[2])
    return values


def publish_reports(report, code, scan, target, staged, destination):
    redaction = load_redactor()
    values = source_values(target, redaction) | bandit_passwords(report)
    if len(values) > redaction.MAX_TOKENS or any(
            len(value) < 4 or len(value.encode('utf-8')) > redaction.MAX_TOKEN_BYTES for value in values):
        raise ValueError('credential values exceed safe redaction limits')
    redactor = redaction.Redactor(values)
    safe = redactor.object(report)
    safe['target_path'] = '.'
    redaction.refresh_finding_identities(safe)
    validate_report(safe, code, scan)
    markdown, sarif = render_formats(safe, target)
    outputs = (json.dumps(safe, indent=2, allow_nan=False), markdown, json.dumps(sarif, indent=2, allow_nan=False))
    staged.mkdir()
    for suffix, content in zip(SUFFIXES, outputs, strict=True):
        (staged / (REPORT + suffix)).write_text(content, encoding='utf-8', errors='backslashreplace')
    staged.rename(destination)


def main():
    root = Path.cwd().resolve()
    lines = ['## SkillEvaluator Tier 1 (advisory)', '',
             'Full repository: Tier 1 checks except security. Security: copy excluding examples/rig-3d and examples/production-pilot.',
             'LLM checks are disabled. Findings are advisory. See the artifact for redacted findings and publication eligibility.']
    failures = []
    coverage = {}
    try:
        runner_temp = Path(os.environ['RUNNER_TEMP'])
        reports = runner_temp / 'skillevaluator-reports'
        reports.mkdir()
        with tempfile.TemporaryDirectory(prefix='skillevaluator-', dir=runner_temp) as tmp:
            private = Path(tmp)
            for name in ('full', 'security'):
                phase = 'scan evidence could not be verified'
                try:
                    target = root
                    options = ['--skip', 'security']
                    if name == 'security':
                        target = private / 'hatch-pet'
                        copy_security_tree(root, target)
                        options = ['--checks', 'security']
                    out = private / (name + '-raw')
                    out.mkdir()
                    cmd = ['skillevaluator', 'tier1', str(target), '--no-llm', '--profile', 'default',
                           *options, '-r', 'json,markdown,sarif', '-o', str(out)]
                    result = subprocess.run(cmd, check=False, stdin=subprocess.DEVNULL,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    data = read_reports(out, REPORT, result.returncode, name, target)
                    coverage[name] = data['incomplete_scans']
                    verdict = 'completed' if data['overall_status'] == 'passed' else data['overall_status']
                    lines.append(f"- {name} verdict: {verdict}; incomplete scanners: "
                                 f"{', '.join(data['incomplete_scans']) or 'none reported'}.")
                    if name == 'full':
                        risk = next(r for r in data['results'] if r['validator'] == RISK)
                        scanners = risk.get('scanners', {})
                        for tool, scope in [('semgrep', 'packaged rules for supported languages including JavaScript'),
                                            ('bandit', 'Python static analysis')]:
                            state = 'reported running' if tool in scanners else 'not reported running (skipped or unavailable)'
                            lines.append(f'- Coverage: {tool}: {state}; checks {scope}.')
                        dependency = next(r for r in data['results'] if r['validator'] == DEPENDENCY)
                        gaps = dependency_gaps(dependency)
                        lines.append(f'- Coverage: dependency audit checks supported direct exact pins. '
                                     f'Unsupported declarations or metadata reported: {gaps}. '
                                     'Transitive dependencies are outside the audit scope.')
                    phase = 'redaction or publication failed'
                    publish_reports(data, result.returncode, name, target, private / (name + '-safe'), reports / name)
                except Exception:
                    # Scanner and redactor exceptions can contain source text.
                    failures.append(name)
                    lines.append(f'- {name}: {phase}. Detailed reports withheld.')
                    if name == 'full' and phase == 'scan evidence could not be verified':
                        lines.append('- Coverage: dependency audit, Bandit and Semgrep execution could not be verified.')
    except OSError:
        failures.append('setup')
        lines.append('- Scan setup failed.')
    finally:
        if coverage.keys() != {'full', 'security'}:
            lines.append('- Scan coverage: unverified')
        elif any(coverage.values()):
            lines.append('- Scan coverage: incomplete')
        else:
            lines.append('- Scan coverage: complete for the stated scope')
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as summary:
            summary.write('\n'.join(lines) + '\n')
    if failures:
        print('\n'.join(lines), file=sys.stderr)
        return 1
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
