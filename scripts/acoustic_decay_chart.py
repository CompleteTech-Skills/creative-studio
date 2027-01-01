"""Render offline comparisons of measured impulse response decay curves.

Each series is a mapping containing ``label``, ``samples`` and
``sample_rate``. ``render`` returns deterministic SVG and PNG bytes. Analysis
uses :func:`acoustic_viz.analyze_impulse_response`; no room is simulated.
"""

from html import escape
import io
from itertools import islice
import math

from PIL import Image, ImageDraw

from acoustic_viz import analyze_impulse_response

MAX_WIDTH = 4096
MAX_HEIGHT = 2048
MAX_PIXELS = 4_000_000
MAX_SERIES = 12
MAX_LABEL_LENGTH = 256
MAX_INPUT_SAMPLES = 4_000_000
COLORS = ((29, 78, 137), (190, 75, 38), (53, 125, 81), (129, 77, 157),
          (170, 130, 30), (34, 133, 145), (153, 55, 92), (85, 96, 110),
          (105, 126, 37), (96, 67, 145), (178, 98, 39), (32, 103, 119))


def _series_data(series):
    try:
        items = list(islice(iter(series), MAX_SERIES + 1))
    except TypeError as exc:
        raise ValueError('series must be an iterable of mappings') from exc
    if not 1 <= len(items) <= MAX_SERIES:
        raise ValueError('series count must be between 1 and 12')
    analyzed = []
    for item in items:
        if not hasattr(item, 'get'):
            raise ValueError('each series must be a mapping')
        label = item.get('label')
        if (not isinstance(label, str) or not label or len(label) > MAX_LABEL_LENGTH or
                any(not (c in '\t\n\r' or 0x20 <= ord(c) <= 0xD7FF or
                         0xE000 <= ord(c) <= 0xFFFD or 0x10000 <= ord(c) <= 0x10FFFF)
                    for c in label)):
            raise ValueError('labels must be nonempty valid text up to 256 characters')
        try:
            samples = list(islice(iter(item.get('samples')), MAX_INPUT_SAMPLES + 1))
        except TypeError as exc:
            raise ValueError('samples must be a finite sequence') from exc
        if not 1 <= len(samples) <= MAX_INPUT_SAMPLES:
            raise ValueError('sample count must be between 1 and 4000000')
        rate = item.get('sample_rate')
        result = analyze_impulse_response(samples, rate)
        rate = float(rate)
        analyzed.append((label, result, len(result['edc_db']) / rate))
    return analyzed


def _points(edc, duration, shared_duration, left, right, top, bottom, floor_db):
    """Reduce an EDC to pixel buckets and keep each fit-window crossing."""
    n = len(edc)
    if not n:
        return []
    keep = {0, n - 1}
    pixel_width = right - left
    bucket_count = min(pixel_width, 990)
    if n <= bucket_count * 2:
        keep.update(range(n))
    else:
        # Two samples per horizontal pixel preserve local shape while bounding
        # point count independently of the input recording length.
        for pixel in range(bucket_count + 1):
            index = round(pixel * (n - 1) / bucket_count)
            keep.add(index)
            if index + 1 < n:
                keep.add(index + 1)
    for crossing in (-5.0, -25.0, -35.0):
        for index, level in enumerate(edc):
            if math.isfinite(level) and level <= crossing:
                keep.add(max(0, index - 1))
                keep.add(index)
                break
    output = []
    for index in sorted(keep):
        level = edc[index]
        if not math.isfinite(level):
            continue
        elapsed = duration * index / max(1, n - 1)
        x = left + (right - left) * elapsed / shared_duration
        clamped = max(floor_db, min(0.0, level))
        y = top + (bottom - top) * (-clamped / -floor_db)
        output.append((round(x, 3), round(y, 3)))
    return output


def render(series, *, width=1000, height=600):
    """Return deterministic ``(SVG bytes, PNG bytes)`` comparison charts.

    Canvas size, series count, label length and samples per series are bounded.
    All responses share elapsed-time and dB ranges; time zero is each direct
    arrival, as defined by the acoustic analysis function.
    """
    if (type(width) is not int or type(height) is not int or width < 320 or
            height < 240 or width > MAX_WIDTH or height > MAX_HEIGHT or
            width * height > MAX_PIXELS):
        raise ValueError('canvas dimensions exceed limits')
    data = _series_data(series)
    max_duration = max((duration for _, _, duration in data), default=0.0) or 1.0
    legend_rows = (len(data) + 1) // 2
    legend_height = 20 + legend_rows * 14
    left, right, top = 72, width - 28, 48
    bottom = max(top + 32, height - legend_height - 36)
    lowest = min((value for _, result, _ in data for value in result['edc_db']
                  if math.isfinite(value)), default=-60.0)
    floor_db = max(-120, min(-60, math.floor(lowest / 10) * 10))

    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="16" y="25" font-size="16" font-family="sans-serif">Acoustic decay comparison</text>']

    def draw_text(x, y, value, size=10, color='#222222', anchor=None):
        ascii_value = value.replace('\\', '\\\\').encode('ascii', 'backslashreplace').decode('ascii')
        draw.text((x, y - size), ascii_value, fill=color)
        anch = f' text-anchor="{anchor}"' if anchor else ''
        svg.append(f'<text x="{x:.3f}" y="{y:.3f}" font-size="{size}" font-family="sans-serif" fill="{color}"{anch}>{escape(value)}</text>')

    def draw_line(x1, y1, x2, y2, color, thickness=1):
        draw.line((round(x1), round(y1), round(x2), round(y2)), fill=color, width=thickness)
        hex_color = '#%02x%02x%02x' % color
        svg.append(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{hex_color}" stroke-width="{thickness}"/>')

    for db in range(0, floor_db - 1, -10):
        y = top + (bottom - top) * (-db / -floor_db)
        draw_line(left, y, right, y, (224, 228, 232))
        draw_text(left - 9, y + 4, str(db), anchor='end')
    for tick in range(6):
        seconds = max_duration * tick / 5
        x = left + (right - left) * tick / 5
        draw_line(x, top, x, bottom, (239, 241, 243))
        label = f'{seconds:.2f}'.rstrip('0').rstrip('.') or '0'
        draw_text(x, bottom + 18, label, anchor='middle')
    draw_line(left, top, left, bottom, (60, 65, 70))
    draw_line(left, bottom, right, bottom, (60, 65, 70))
    draw_text((left + right) / 2, height - 14, 'Elapsed time from direct arrival (s)', anchor='middle')
    draw_text(left + 4, top - 12, 'Schroeder decay (dB)')
    mid_y = (top + bottom) / 2
    svg.append(f'<text x="18" y="{mid_y:.3f}" font-size="12" font-family="sans-serif" transform="rotate(-90 18 {mid_y:.3f})">Schroeder decay (dB)</text>')

    for index, (label, result, duration) in enumerate(data):
        color = COLORS[index]
        points = _points(result['edc_db'], duration, max_duration,
                         left, right, top, bottom, floor_db)
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
            hex_color = '#%02x%02x%02x' % color
            packed = ' '.join(f'{x:.3f},{y:.3f}' for x, y in points)
            svg.append(f'<polyline class="decay" fill="none" stroke="{hex_color}" stroke-width="2" points="{packed}"/>')

        t30 = 'unavailable' if result['t30'] is None else f"{result['t30']:.3f} s"
        c50_value = result['c50']
        c50 = ('unavailable' if c50_value is None else
               ('inf dB' if math.isinf(c50_value) else f'{c50_value:.2f} dB'))
        metric = f'{label} — T30 {t30}; C50 {c50}'
        if result['direct_sample'] is None:
            metric += '; silence'
        column = index // legend_rows
        row = index % legend_rows
        x = left + column * ((right - left) / 2)
        y = bottom + 28 + row * 14
        draw_line(x, y, x + 18, y, color, 3)
        png_metric = metric
        max_chars = max(16, int(((right - left) / 2 - 28) / 6))
        if len(png_metric) > max_chars:
            png_metric = png_metric[:max_chars - 3] + '...'
        draw_text(x + 24, y + 4, png_metric, size=8, color='#%02x%02x%02x' % color)
        svg.append(f'<text class="metric" data-label="{escape(label, quote=True)}" x="{x + 24}" y="{y + 4}" font-size="10" font-family="sans-serif" fill="#{color[0]:02x}{color[1]:02x}{color[2]:02x}">{escape(metric)}</text>')

    svg.append('</svg>')
    png = io.BytesIO()
    image.save(png, format='PNG', optimize=False, compress_level=9)
    return ''.join(svg).encode('utf-8'), png.getvalue()
