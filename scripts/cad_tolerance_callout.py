"""Render supplied stack results as an inspection SVG; no statistics are inferred.

``render_inspection_svg`` accepts named (label, percentage) pairs, a worst-case
(lower, upper) interval, mean and standard deviation, specification limits,
optional Cpk, an explicit Cpk threshold, and a common dimensional unit. Values
must be finite and representable without underflow. Distinct dimensions or
Cpk and threshold values that coincide as floats are rejected. Percentages
are individually in [0, 100]. The input percentages
need not sum to 100. Ties are ordered by label. A missing Cpk is unavailable,
including when the spread is zero. This is an illustration, not certification.
"""
import math
from fractions import Fraction
from numbers import Rational, Real
import sys
import textwrap
import xml.etree.ElementTree as ET

SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite number')
    try:
        plotted = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f'{name} must be a finite number') from None
    if not math.isfinite(plotted):
        raise ValueError(f'{name} must be a finite number')
    # Normalize before comparing or subtracting. Mixed scalar arithmetic can
    # round the other operand to a NumPy scalar's lower precision.
    if isinstance(value, Rational):
        value = Fraction(int(value.numerator), int(value.denominator))
    elif hasattr(value, 'as_integer_ratio'):
        value = Fraction(*map(int, value.as_integer_ratio()))
    else:
        raise ValueError(f'{name} must support exact comparison')
    if plotted == 0 and value != 0:
        raise ValueError(f'{name} is too small to plot')
    return value


def _plot_values(*values):
    # Round-trip labels can only distinguish values that remain distinct as floats.
    plotted = tuple(map(float, values))
    for i, value in enumerate(values):
        for j in range(i):
            if value != values[j] and plotted[i] == plotted[j]:
                raise ValueError('distinct values coincide at plotting precision')
    return plotted


def _label(value, name):
    if not isinstance(value, str) or any(
        not (c in '\t\n\r' or '\x20' <= c <= '\ud7ff' or
             '\ue000' <= c <= '\ufffd' or '\U00010000' <= c <= '\U0010ffff')
        for c in value
    ):
        raise ValueError(f'{name} must be XML text')
    return value


def _pair(value, name, strict=False):
    try:
        a, b = value
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a pair') from None
    a, b = _number(a, name), _number(b, name)
    if a > b or (strict and a == b):
        raise ValueError(f'{name} must be ordered')
    return a, b


def _fmt(value):
    return format(value, '.8g')


def render_inspection_svg(*, contributors, worst_case, mean, sigma, spec_limits,
                          cpk, cpk_threshold, unit):
    """Return a deterministic SVG string from already calculated values.

    The normal curve is normalized to its peak and spans mean +/- four sigma.
    The shared dimensional axis includes that range, the worst-case interval,
    and both specification limits. Cpk is never derived from these values.
    """
    unit = _label(unit, 'unit')
    mean, sigma = _number(mean, 'mean'), _number(sigma, 'sigma')
    threshold = _number(cpk_threshold, 'cpk_threshold')
    if sigma < 0 or threshold < 0:
        raise ValueError('sigma and cpk_threshold must be nonnegative')
    if cpk is not None:
        cpk = _number(cpk, 'cpk')
        status = 'pass' if cpk >= threshold else 'fail'
        cpk, threshold = _plot_values(cpk, threshold)
    else:
        status = 'unavailable'
        threshold = float(threshold)
    wc_lo, wc_hi = _pair(worst_case, 'worst_case')
    spec_lo, spec_hi = _pair(spec_limits, 'spec_limits', strict=True)
    dimensions = (spec_lo, spec_hi, mean, wc_lo, wc_hi)
    plotted = _plot_values(*dimensions)
    rows = []
    try:
        for name, percent in contributors:
            name = _label(name, 'contributor name')
            percent = _number(percent, 'contributor percentage')
            if not 0 <= percent <= 100:
                raise ValueError('contributor percentage must be between 0 and 100')
            rows.append((name, percent))
    except (TypeError, ValueError) as exc:
        raise ValueError('invalid contributors') from exc
    # Stable sorts preserve label order on ties without negating unsigned values.
    rows.sort(key=lambda row: row[0])
    rows.sort(key=lambda row: row[1], reverse=True)

    # Keep offsets exact until they have been scaled to the shared axis.
    lo = min(spec_lo - mean, wc_lo - mean, -4 * sigma)
    hi = max(spec_hi - mean, wc_hi - mean, 4 * sigma)
    span = hi - lo
    if span > sys.float_info.max or span <= 0:
        raise ValueError('dimensional range is too large')

    def offset_x(offset):
        return 100 + 700 * float((offset - lo) / span)

    def xpos(value):
        return offset_x(value - mean)

    root = ET.Element(f'{{{SVG}}}svg', {'role': 'img', 'aria-label': 'Stack inspection sheet'})
    def el(parent, tag, **attrs):
        return ET.SubElement(parent, f'{{{SVG}}}{tag}', {k.replace('_', '-'): str(v) for k, v in attrs.items()})
    def text(parent, x, y, value, **attrs):
        node = el(parent, 'text', x=x, y=y, **attrs)
        node.text = value
        return node
    text(root, 30, 30, 'Stack inspection', font_size=20)
    text(root, 30, 55, 'Contribution (%)', font_size=15)
    y = 70
    # Allow one em per character and a gutter before the bar at x=260.
    for name, percent in rows:
        percent = float(percent)
        lines = textwrap.wrap(name, width=18) or ['']
        for index, line in enumerate(lines):
            text(root, 30, y + 15 + index * 16, line, font_size=12)
        el(root, 'rect', x=260, y=y, width=_fmt(4 * percent), height=18,
           fill='#497ca8', **{'class': 'contribution', 'data-name': name,
                              'data-percent': _fmt(percent)})
        text(root, 670, y + 15, f'{_fmt(percent)}%', font_size=12)
        y += 30 + (len(lines) - 1) * 16
    top = y + 25
    baseline = top + 150
    text(root, 30, top, 'Dimensional distribution and worst-case interval', font_size=15)
    el(root, 'line', x1=100, y1=baseline, x2=800, y2=baseline, stroke='#222')
    labels = [_fmt(value) for value in plotted]
    if any(a != b and x == y for i, (a, x) in enumerate(zip(dimensions, labels))
           for b, y in zip(dimensions[i+1:], labels[i+1:])):
        labels = [repr(value) for value in plotted]
    for i, value in enumerate(dimensions):
        if value != plotted[i]:
            labels[i] = str(value)
    def legend_row(y, label, size, **attrs):
        # Reserve one em per character between the axis endpoints.
        for line in textwrap.wrap(label, width=700 // size, drop_whitespace=False,
                                  break_on_hyphens=False, expand_tabs=False):
            text(root, 100, y, line, font_size=size, **attrs)
            y += 18
        return y

    legend_y = baseline + 20
    for index, (ident, value, color, title) in enumerate((('spec-lower', spec_lo, '#b33', 'LSL'),
                                       ('spec-upper', spec_hi, '#b33', 'USL'),
                                       ('mean', mean, '#467', 'Mean'))):
        x = _fmt(xpos(value))
        el(root, 'line', id=ident, x1=x, x2=x, y1=top+20, y2=baseline,
           stroke=color, stroke_dasharray='4 3')
        legend_y = legend_row(legend_y, f'{title}: {labels[index]} {unit}', 11, fill=color)
    if wc_lo == wc_hi:
        el(root, 'circle', id='worst-case', cx=_fmt(xpos(wc_lo)), cy=baseline-12,
           r=6, fill='#df8b22')
    else:
        el(root, 'line', id='worst-case', x1=_fmt(xpos(wc_lo)), x2=_fmt(xpos(wc_hi)),
           y1=baseline-12, y2=baseline-12, stroke='#df8b22', stroke_width=6,
           stroke_linecap='round')
    legend_y = legend_row(legend_y + 4, f'Worst case: {labels[3]} to {labels[4]} {unit}', 12)
    if sigma:
        points = []
        for i in range(81):
            z = Fraction(i - 40, 10)
            x = offset_x(z * sigma)
            y = baseline - 110 * math.exp(-0.5 * z * z)
            points.append(f'{_fmt(x)},{_fmt(y)}')
        el(root, 'polyline', id='normal-curve', points=' '.join(points),
           fill='none', stroke='#267450', stroke_width=2)
    else:
        el(root, 'line', id='zero-spread', x1=_fmt(xpos(mean)), x2=_fmt(xpos(mean)),
           y1=baseline-100, y2=baseline, stroke='#267450', stroke_width=3)
        text(root, 100, legend_y + 2, 'Zero spread (normal curve undefined)', font_size=12)
    height = legend_y + 79
    root.set('viewBox', f'0 0 900 {height}')
    badge = el(root, 'g', id='capability', **{'data-status': status})
    value = 'unavailable' if cpk is None else _fmt(cpk)
    threshold_text = _fmt(threshold)
    if cpk is not None and cpk != threshold and value == threshold_text:
        value, threshold_text = repr(cpk), repr(threshold)
    text(badge, 30, height-20, f'Cpk: {value} | threshold: {threshold_text} | {status.upper()}',
         font_size=15, fill={'pass': '#16713c', 'fail': '#b22', 'unavailable': '#555'}[status])
    return ET.tostring(root, encoding='unicode')
