"""Measure area-light shadow transition widths in decoded scene-linear images.

Inputs are matched, row-major grids of finite scalar luminance samples. The
caller decodes the images and supplies linear luminance; this module never
loads files, applies a display transform, or estimates colour conversion.
Each scan line is a pair of (x, y) pixel-centre coordinates. Samples are
bilinearly interpolated at no more than one-pixel spacing along the line.
The shadow/reference ratio is light transmission: 0 is fully blocked and 1
matches the unshadowed reference. The reported width is the distance between
the interpolated 10% and 90% transmission crossings. Endpoints must reach
both sides of the transition, and exactly one increasing transition must be
present. Lines with weak reference signal, invalid coverage, a second edge,
or an incomplete transition are excluded individually. The aggregate is the
median measured width and its spread (maximum minus minimum); it is a pixel
measurement, not a render validation or an artistic judgment.
"""
from math import ceil, floor, hypot, isfinite
from numbers import Real


MAX_PIXELS = 16_000_000
MAX_LINE_SAMPLES = 2_000_000
MAX_LINES = 4096


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite number')
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f'{name} must be a finite number') from None
    if not isfinite(result):
        raise ValueError(f'{name} must be a finite number')
    return result


def _image(image, name):
    try:
        rows = [list(row) for row in image]
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a rectangular 2D grid') from None
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f'{name} must be a nonempty rectangular 2D grid')
    height, width = len(rows), len(rows[0])
    if height * width > MAX_PIXELS:
        raise ValueError('image exceeds the bounded pixel count')
    for row in rows:
        for sample in row:
            _number(sample, 'image sample')
    return rows


def _point(point, label):
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise ValueError(f'{label} must be an (x, y) pair')
    return tuple(_number(v, label) for v in point)


def _bilinear(image, x, y):
    height, width = len(image), len(image[0])
    if x < 0 or y < 0 or x > width - 1 or y > height - 1:
        return None
    x0, y0 = floor(x), floor(y)
    x1, y1 = min(x0 + 1, width - 1), min(y0 + 1, height - 1)
    fx, fy = x - x0, y - y0
    return ((1-fx)*(1-fy)*image[y0][x0] + fx*(1-fy)*image[y0][x1] +
            (1-fx)*fy*image[y1][x0] + fx*fy*image[y1][x1])


def _crossings(values, threshold):
    crossings = []
    for i, (a, b) in enumerate(zip(values, values[1:])):
        if a < threshold <= b:
            # A single sample interval spanning the complete 10–90 band is a
            # hard pixel edge, not a subpixel ramp inferred from two samples.
            if a < .1 and b >= .9:
                crossings.append(i + .5)
            else:
                crossings.append(i + (threshold - a) / (b - a))
    return crossings


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    return ordered[n // 2] if n % 2 else ordered[n // 2 - 1] / 2 + ordered[n // 2] / 2


def measure_shadow_sweep(reference, shadowed, scan_lines, *, encoding='linear',
                         min_reference=1e-6, max_samples=MAX_LINE_SAMPLES):
    """Measure 10-to-90% widths for caller-defined lines across one shadow edge.

    ``reference`` and ``shadowed`` are equal-sized grids of finite linear
    luminance. ``scan_lines`` contains endpoint pairs ``((x0, y0), (x1, y1))``
    in pixel-centre coordinates. Values between pixels are bilinearly
    interpolated; each line is sampled uniformly with steps at most one pixel.
    A pixel is usable only when its reference is above ``min_reference`` and
    both image coordinates are covered. Every input sample is validated even
    when no line visits it. The combined sampling work is capped by
    ``max_samples`` and hard module limits. Encoded/sRGB inputs are rejected.

    Returns one record per line. Excluded lines have ``width_px: None`` and a
    concise ``exclusion`` reason. If any line is measurable, aggregate width
    is the median of those widths and spread is max minus min; otherwise status
    is ``unmeasurable`` and both aggregate values are null.
    """
    if encoding != 'linear':
        raise ValueError("encoding must be 'linear'")
    minimum = _number(min_reference, 'min_reference')
    if minimum < 0:
        raise ValueError('min_reference must be nonnegative')
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or not 1 <= max_samples <= MAX_LINE_SAMPLES:
        raise ValueError(f'max_samples must be an integer from 1 to {MAX_LINE_SAMPLES}')
    reference, shadowed = _image(reference, 'reference'), _image(shadowed, 'shadowed')
    shape = (len(reference), len(reference[0]))
    if (len(shadowed), len(shadowed[0])) != shape:
        raise ValueError('reference and shadowed dimensions must match')
    try:
        lines = list(scan_lines)
    except TypeError:
        raise ValueError('scan_lines must be a sequence of endpoint pairs') from None
    if not lines or len(lines) > MAX_LINES:
        raise ValueError(f'scan_lines must contain 1 to {MAX_LINES} lines')

    records, widths, work = [], [], 0
    for index, line in enumerate(lines):
        if not isinstance(line, (tuple, list)) or len(line) != 2:
            raise ValueError(f'scan line {index} must contain two endpoints')
        start, end = _point(line[0], 'scan endpoint'), _point(line[1], 'scan endpoint')
        if any(x < 0 or y < 0 or x > shape[1] - 1 or y > shape[0] - 1
               for x, y in (start, end)):
            records.append({'line': index, 'width_px': None, 'exclusion': 'line_outside_image'})
            continue
        distance = hypot(end[0] - start[0], end[1] - start[1])
        count = max(2, ceil(distance) + 1)
        work += count
        if work > max_samples:
            raise ValueError('scan work exceeds max_samples')
        reason = None
        ratios = []
        for j in range(count):
            t = j / (count - 1)
            x, y = start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t
            ref, shad = _bilinear(reference, x, y), _bilinear(shadowed, x, y)
            if ref is None or shad is None:
                reason = 'line_outside_image'
                break
            if not isfinite(ref) or not isfinite(shad):
                reason = 'invalid_interpolation'
                break
            if ref <= minimum:
                reason = 'low_reference_signal'
                break
            ratio = shad / ref
            if not isfinite(ratio):
                reason = 'invalid_transmission'
                break
            ratios.append(ratio)
        if reason is None:
            low, high = _crossings(ratios, .1), _crossings(ratios, .9)
            if len(low) != 1 or len(high) != 1:
                reason = 'ambiguous_multiple_edges' if len(low) > 1 or len(high) > 1 else 'incomplete_transition'
            elif low[0] > high[0]:
                reason = 'incomplete_transition'
        if reason is not None:
            records.append({'line': index, 'width_px': None, 'exclusion': reason})
            continue
        width = (high[0] - low[0]) * distance / (count - 1)
        widths.append(width)
        records.append({'line': index, 'width_px': width, 'exclusion': None})

    return {'status': 'measured' if widths else 'unmeasurable',
            'width_px': _median(widths) if widths else None,
            'spread_px': max(widths) - min(widths) if widths else None,
            'measured_lines': len(widths), 'excluded_lines': len(records) - len(widths),
            'lines': records}
