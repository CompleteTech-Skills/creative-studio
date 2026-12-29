r"""Compare supplied pack measurements with a baseline; no measurements are collected.

``compare_pack`` accepts two iterables of rows. Each row has a nonempty string
``identity``, a ``metrics`` mapping containing the five names in METRICS, and
lists of diagnostic strings named ``rubric_failures`` and
``provenance_failures``. Identities are unique within each input. Identities
and diagnostics must contain no surrogate code points. Tolerances are
nonnegative absolute differences, one per metric; equality passes. Counts
are nonnegative integers. All other measurements are nonnegative finite
numbers. Missing rows and an empty pack fail rather than implying coverage.
The returned JSON-compatible object can be rendered with ``render_markdown``.
Markdown shows nonprintable and default-ignorable characters as Unicode
escapes (double backslashes distinguish literal escape spellings). Identity
spaces are escaped too. Embedded diagnostic line breaks remain distinct
from the generated separators between findings.
When a floating-point difference rounds, ``difference_exact`` contains its
exact decimal value as text; Markdown uses that value for the comparison.
The caller is responsible for supplying measurements and provenance findings.
"""
from __future__ import annotations

import math
import html
import re
from decimal import Decimal, localcontext

METRICS = ('bbox_area_ratio', 'palette_distance', 'frame_diff_variance',
           'mesh_count', 'bone_count')
COUNTS = frozenset(('mesh_count', 'bone_count'))


def _number(value, name, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a number')
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < 0 or (integer and not isinstance(value, int)):
        raise ValueError(f'{name} must be nonnegative and finite' + (' integer' if integer else ''))
    return value


def _valid_text(value):
    return (isinstance(value, str) and bool(value.strip())
            and not re.search(r'[\ud800-\udfff]', value))


def _rows(rows, label):
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f'{label} row must be a mapping')
        identity = row.get('identity')
        if not _valid_text(identity):
            raise ValueError(f'{label} identity must be a nonempty string without surrogates')
        if identity in result:
            raise ValueError(f'duplicate {label} identity: {identity}')
        metrics = row.get('metrics')
        if not isinstance(metrics, dict) or set(metrics) != set(METRICS):
            raise ValueError(f'{label} metrics must contain exactly the required metrics')
        measurements = {key: _number(metrics[key], key, key in COUNTS) for key in METRICS}
        failures = {}
        for key in ('rubric_failures', 'provenance_failures'):
            value = row.get(key)
            if not isinstance(value, list) or any(not _valid_text(x) for x in value):
                raise ValueError(f'{label} {key} must be a list of nonempty strings without surrogates')
            failures[key] = sorted(value)
        result[identity] = {'metrics': measurements, **failures}
    return result


def compare_pack(current, baseline, tolerances):
    """Return a deterministic comparison of supplied rows and absolute tolerances."""
    if not isinstance(tolerances, dict) or set(tolerances) != set(METRICS):
        raise ValueError('tolerances must contain exactly the required metrics')
    limits = {key: _number(tolerances[key], key) for key in METRICS}
    observed = _rows(current, 'current')
    reference = _rows(baseline, 'baseline')
    results = []
    for identity in sorted(observed.keys() | reference.keys()):
        actual = observed.get(identity)
        expected = reference.get(identity)
        comparisons = {}
        regressions = []
        if actual and expected:
            for key in METRICS:
                # Decimal conversion avoids binary float noise at threshold equality.
                with localcontext() as context:
                    context.prec = 800
                    exact_delta = abs(Decimal(str(actual['metrics'][key])) -
                                      Decimal(str(expected['metrics'][key])))
                    exceeded = exact_delta > Decimal(str(limits[key]))
                delta = (int(exact_delta) if key in COUNTS else float(exact_delta))
                comparisons[key] = {'current': actual['metrics'][key],
                                    'baseline': expected['metrics'][key],
                                    'difference': delta, 'tolerance': limits[key],
                                    'exceeded': exceeded}
                if key not in COUNTS and Decimal(str(delta)) != exact_delta:
                    comparisons[key]['difference_exact'] = str(exact_delta)
                if exceeded:
                    regressions.append(key)
        rubric = actual['rubric_failures'] if actual else []
        provenance = actual['provenance_failures'] if actual else []
        baseline_rubric = expected['rubric_failures'] if expected else []
        baseline_provenance = expected['provenance_failures'] if expected else []
        if not expected:
            status = 'missing_baseline'
        elif not actual:
            status = 'missing_current'
        else:
            status = 'fail' if regressions or rubric or provenance or baseline_rubric or baseline_provenance else 'pass'
        results.append({'identity': identity, 'status': status, 'metrics': comparisons,
                        'regressions': regressions, 'rubric_failures': rubric,
                        'provenance_failures': provenance, 'baseline_rubric_failures': baseline_rubric,
                        'baseline_provenance_failures': baseline_provenance})
    return {'status': 'pass' if results and all(row['status'] == 'pass' for row in results) else 'fail',
            'rows': results}


# Unicode DerivedCoreProperties.txt, Default_Ignorable_Code_Point ranges
# that str.isprintable() does not already exclude.
_PRINTABLE_IGNORABLE = re.compile(
    r'[\u034f\u115f-\u1160\u17b4-\u17b5\u180b-\u180d\u180f'
    r'\u3164\ufe00-\ufe0f\uffa0\U000e0100-\U000e01ef]'
)


def _cell(value, *, escape_spaces=False):
    # Escape backslashes too, so literal escape spellings remain distinct.
    visible = []
    for char in str(value):
        if char == '\\':
            visible.append('\\\\')
        elif ((escape_spaces and char == ' ') or not char.isprintable()
              or _PRINTABLE_IGNORABLE.fullmatch(char)):
            code = ord(char)
            visible.append(f'\\u{code:04x}' if code <= 0xffff else f'\\U{code:08x}')
        else:
            visible.append(char)
    value = html.escape(''.join(visible), quote=False)
    return re.sub(r'([\\`*_{}\[\]()#+\-.!|~])', r'\\\1', value)


def render_markdown(summary):
    """Render the same ordered results, including all metric and failure details."""
    lines = [f"Overall status: {_cell(summary['status'])}", '']
    if not summary['rows']:
        lines.extend(['No rows compared.', ''])
    lines.extend(['| Identity | Status | Metric comparisons (current, baseline, difference, tolerance) | Diagnostics |',
                  '| --- | --- | --- | --- |'])
    for row in summary['rows']:
        metrics = '<br>'.join(f"{key}: {values['current']}, {values['baseline']}, "
                              f"{values.get('difference_exact', values['difference'])}, {values['tolerance']}"
                              for key, values in row['metrics'].items())
        diagnostics = ([f'regression: {key}' for key in row['regressions']] +
                       [f'rubric: {value}' for value in row['rubric_failures']] +
                       [f'provenance: {value}' for value in row['provenance_failures']] +
                       [f'baseline rubric: {value}' for value in row['baseline_rubric_failures']] +
                       [f'baseline provenance: {value}' for value in row['baseline_provenance_failures']])
        lines.append(f"| {_cell(row['identity'], escape_spaces=True)} | {row['status']} | {metrics} | "
                     f"{'<br>'.join(_cell(item) for item in diagnostics)} |")
    return '\n'.join(lines) + '\n'
