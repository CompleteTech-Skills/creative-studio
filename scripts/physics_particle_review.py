"""Draw a bounded orthographic replay diagnostic from a verified particle cache.

This output is a diagnostic replay. It does not run a solver or claim a
production render or visual review.
"""
import argparse
import html
import json
import math
import os
from pathlib import Path
import sys

import physics_backends as core
from physics_particles import read_samples

MAX_POINTS = 100_000
MAX_SVG_BYTES = 16 * 1024 * 1024
WIDTH, HEIGHT = 1000, 720
MARGIN = 48


def _metric(particle, color_by):
    if color_by == 'age':
        value = particle['age']
    else:
        value = math.sqrt(sum(component * component for component in particle['velocity']))
    core.require(math.isfinite(value) and value >= 0, 'PARTICLE_REVIEW', 'Particle metric must be finite and nonnegative.')
    return value


def _color(value, low, high):
    t = 0.5 if high == low else (value - low) / (high - low)
    t = max(0.0, min(1.0, t))
    # A single blue-to-orange scale shared by every frame and particle.
    red = round(35 + 220 * t)
    green = round(95 + 55 * (1 - abs(2 * t - 1)))
    blue = round(225 - 190 * t)
    return f'#{red:02x}{green:02x}{blue:02x}'


def render(cache, *, start_frame=None, end_frame=None, color_by='speed', max_points=MAX_POINTS):
    """Return SVG bytes and its verified metadata; frame bounds are inclusive."""
    core.require(color_by in ('speed', 'age'), 'PARTICLE_REVIEW', 'Color by must be speed or age.')
    core.require(type(max_points) is int and 1 <= max_points <= MAX_POINTS,
                 'PARTICLE_LIMIT', f'Maximum point count must be in 1..{MAX_POINTS}.')
    result = read_samples(cache, start_frame=start_frame, end_frame=end_frame, max_samples=max_points)
    samples = result['samples']
    points = [(sample, particle) for sample in samples for particle in sample['particles']]
    core.require(bool(samples), 'PARTICLE_REVIEW', 'Selected frame range is empty.')
    core.require(len(points) <= max_points, 'PARTICLE_LIMIT', 'Diagnostic output exceeds the point budget.')
    values = [_metric(particle, color_by) for _, particle in points]
    low, high = (min(values), max(values)) if values else (0.0, 0.0)
    xyz = [particle['position'] for _, particle in points]
    ys = [p[1] for p in xyz] or [0.0]
    xs = [p[0] for p in xyz] or [0.0]
    xmin, xmax = min(xs), max(xs); ymin, ymax = min(ys), max(ys)
    xspan, yspan = max(xmax - xmin, 1e-9), max(ymax - ymin, 1e-9)
    scale = min((WIDTH - 2 * MARGIN) / xspan, (HEIGHT - 2 * MARGIN) / yspan)
    used_w, used_h = xspan * scale, yspan * scale
    left, top = (WIDTH - used_w) / 2, (HEIGHT - used_h) / 2

    def project(position):
        return left + (position[0] - xmin) * scale, HEIGHT - top - (position[1] - ymin) * scale

    by_id = {}
    for sample in samples:
        frame = sample['frame']
        for particle in sample['particles']:
            by_id.setdefault(particle['id'], []).append((frame, particle))

    a, b = samples[0]['frame'], samples[-1]['frame']
    title = f'Particle replay — frames {a}–{b}'
    fixture = html.escape(str(result.get('fixture', 'unknown')))
    review = html.escape(str(result.get('review_status', 'unreviewed')))
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
              '<metadata>' + html.escape(json.dumps({'mode':'replay','fixture':result.get('fixture'),
                  'review_status':result.get('review_status'),'color_by':color_by,'metric_min':low,
                  'metric_max':high,'projection':'orthographic x/y','live_counts':result['live_counts']},
                  sort_keys=True, separators=(',', ':'))) + '</metadata>',
              '<rect width="100%" height="100%" fill="#10151d"/>',
              f'<text x="{MARGIN}" y="30" fill="#fff" font-family="sans-serif" font-size="20">{html.escape(title)}</text>',
              f'<text x="{MARGIN}" y="50" fill="#ccd4df" font-family="sans-serif" font-size="12">REPLAY · fixture {fixture} · review {review} · orthographic x/y · color by {color_by}</text>']
    # Draw line segments only between adjacent observed frames so a death or
    # missing sample always ends the trail.
    for particle_id, trail in by_id.items():
        trail.sort(key=lambda item: item[0])
        for (f0, p0), (f1, p1) in zip(trail, trail[1:]):
            if f1 == f0 + 1:
                x0, y0 = project(p0['position']); x1, y1 = project(p1['position'])
                color = _color(_metric(p1, color_by), low, high)
                pieces.append(f'<line data-particle-id="{html.escape(str(particle_id), quote=True)}" data-frame="{f1}" x1="{x0:.3f}" y1="{y0:.3f}" x2="{x1:.3f}" y2="{y1:.3f}" stroke="{color}" stroke-width="1.5"/>')
    for sample in samples:
        frame = sample['frame']
        time = sample['time']
        seconds = time['numerator'] / time['denominator']
        pieces.append(f'<text x="{WIDTH-MARGIN}" y="{30 + 16 * (frame-a)}" text-anchor="end" fill="#ccd4df" font-family="sans-serif" font-size="12">frame {frame} · {seconds:.3f}s · live {len(sample["particles"])}</text>')
        for particle in sample['particles']:
            x, y = project(particle['position']); color = _color(_metric(particle, color_by), low, high)
            position = ','.join(format(value, '.17g') for value in particle['position'])
            pieces.append(f'<circle data-particle-id="{html.escape(str(particle["id"]), quote=True)}" data-frame="{frame}" data-world-position="{position}" cx="{x:.3f}" cy="{y:.3f}" r="3" fill="{color}"/>')
    metric_label = 'speed' if color_by == 'speed' else 'age'
    metric_unit = 'units/s' if color_by == 'speed' else 's'
    pieces.append(f'<defs><linearGradient id="metric-scale"><stop offset="0%" stop-color="{_color(low, low, high)}"/><stop offset="100%" stop-color="{_color(high, low, high)}"/></linearGradient></defs>')
    pieces.append(f'<rect x="{MARGIN}" y="{HEIGHT-28}" width="180" height="8" fill="url(#metric-scale)"/>')
    pieces.append(f'<text x="{MARGIN}" y="{HEIGHT-34}" fill="#ccd4df" font-family="sans-serif" font-size="12">{metric_label} ({metric_unit}): {low:.3g} – {high:.3g}</text>')
    pieces.append('</svg>')
    data = ('\n'.join(pieces) + '\n').encode('utf-8')
    core.require(len(data) <= MAX_SVG_BYTES, 'PARTICLE_LIMIT', 'Diagnostic SVG exceeds the byte budget.')
    return data, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('review', help='draw a verified cache replay as SVG')
    p.add_argument('cache'); p.add_argument('destination')
    p.add_argument('--start-frame', type=int); p.add_argument('--end-frame', type=int)
    p.add_argument('--color-by', choices=('speed', 'age'), default='speed')
    p.add_argument('--max-points', type=int, default=MAX_POINTS)
    args = parser.parse_args(argv)
    try:
        data, result = render(args.cache, start_frame=args.start_frame, end_frame=args.end_frame,
                              color_by=args.color_by, max_points=args.max_points)
        path = Path(args.destination)
        # Exclusive creation preserves any occupied destination and prevents a
        # symlink from redirecting a diagnostic write.
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
        try:
            with os.fdopen(descriptor, 'wb') as output:
                output.write(data)
        except Exception:
            try: path.unlink()
            except OSError: pass
            raise
        print(json.dumps({'status':'replay-written','destination':path.name,'bytes':len(data),
                          'fixture':result.get('fixture'),'review_status':result.get('review_status')}, sort_keys=True))
        return 0
    except core.BackendError as exc:
        print(json.dumps(exc.report, sort_keys=True), file=sys.stderr)
        return 2
    except OSError as exc:
        print(f'particle review: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
