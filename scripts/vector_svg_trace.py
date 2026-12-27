"""Trace full-canvas component masks to layered SVG without modifying the sources.

trace_svg accepts ordered (id, Pillow image) pairs. L images use luminance as
alpha; images with an alpha channel use that channel. Values >= 128 are inside.
The saddle rule keeps diagonally touching foreground pixels separate. Coordinates
refer to pixel edges and the viewBox covers the original canvas. Empty masks
remain empty layers. Limits apply to the whole call and raise ValueError.

Layer names use simple ASCII identifiers, including digit-leading component
slugs. SVG IDs retain names except that digit-leading names and names starting
with ``_trace_`` gain the prefix ``_trace_``. Strip one prefix to recover the
original name; the prefix is escaped in this way to prevent collisions.

Simplification removes exactly collinear vertices, a conservative zero-error
RDP case for every epsilon. This keeps narrow holes and islands intact even when
an arbitrarily large epsilon was requested.
"""
import math
import re
from xml.sax.saxutils import quoteattr

from PIL import Image

LIMITS = dict(pixels=1_000_000, work=3_000_000, vertices=150_000,
              layers=1024, side=16384)
_ID = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}\Z')
_PREFIX = '_trace_'


def svg_id(name):
    """Encode a layer name as a reversible, CSS-friendly SVG identifier."""
    if not isinstance(name, str) or not _ID.fullmatch(name):
        raise ValueError('layer IDs must be simple identifiers')
    return _PREFIX + name if name[0].isdigit() or name.startswith(_PREFIX) else name


def layer_name(identifier):
    """Recover a layer name from an identifier produced by svg_id."""
    if not isinstance(identifier, str):
        raise ValueError('invalid encoded layer ID')
    name = identifier[len(_PREFIX):] if identifier.startswith(_PREFIX) else identifier
    if svg_id(name) != identifier:
        raise ValueError('invalid encoded layer ID')
    return name


def _mask_channel(image):
    """Snapshot the mask before the iterator can reuse or close the image."""
    bands = image.getbands()
    for channel in ('A', 'a'):
        if channel in bands:
            return image.getchannel(channel)
    return image.convert('L')


def _loops(alpha, budget):
    width, height = alpha.size
    pixels = alpha.load()
    def inside(x, y):
        return 0 <= x < width and 0 <= y < height and pixels[x, y] >= 128

    # Each edge midpoint is represented in half-pixel integer units.
    # Cell corners are TL, TR, BR, BL; saddles isolate foreground corners.
    cases = {1: ((0, 3),), 2: ((0, 1),), 3: ((1, 3),),
             4: ((1, 2),), 5: ((0, 3), (1, 2)), 6: ((0, 2),),
             7: ((2, 3),), 8: ((2, 3),), 9: ((0, 2),),
             10: ((0, 1), (2, 3)), 11: ((1, 2),), 12: ((1, 3),),
             13: ((0, 1),), 14: ((0, 3),)}
    graph = dict()
    for y in range(-1, height):
        for x in range(-1, width):
            budget[0] += 1
            if budget[0] > LIMITS['work']:
                raise ValueError('contour work limit exceeded')
            code = (inside(x,y) + 2*inside(x+1,y) + 4*inside(x+1,y+1) + 8*inside(x,y+1))
            if not code or code == 15:
                continue
            points = ((2*x+2,2*y+1), (2*x+3,2*y+2),
                      (2*x+2,2*y+3), (2*x+1,2*y+2))
            for a, b in cases[code]:
                p, q = points[a], points[b]
                graph.setdefault(p, []).append(q)
                graph.setdefault(q, []).append(p)
                budget[1] += 1
                if budget[1] > LIMITS['vertices']:
                    raise ValueError('contour vertex limit exceeded')
    loops = []
    for start in list(graph):
        if start not in graph:
            continue
        points = [start]
        previous, current = None, start
        while True:
            neighbors = graph.pop(current)
            following = neighbors[0] if neighbors[0] != previous else neighbors[1]
            if following == start:
                break
            points.append(following)
            previous, current = current, following
        # Removing points on straight runs is equivalent to RDP at zero error;
        # it cannot change intersections, nesting, or the number of loops.
        reduced = []
        for i, p in enumerate(points):
            a, b = points[i-1], points[(i+1) % len(points)]
            if (p[0]-a[0])*(b[1]-p[1]) != (p[1]-a[1])*(b[0]-p[0]):
                reduced.append(p)
        loops.append(reduced)
    return loops


def trace_svg(layers, *, epsilon_px=0.0):
    """Return UTF-8 SVG bytes for ordered, equally sized component masks."""
    if isinstance(epsilon_px, bool) or not isinstance(epsilon_px, (int, float)) or not math.isfinite(epsilon_px) or epsilon_px < 0:
        raise ValueError('epsilon_px must be finite and nonnegative')
    validated = []
    ids, size, total = set(), None, 0
    for pair in layers:
        if len(validated) >= LIMITS['layers']:
            raise ValueError('invalid layer count')
        name, image = pair
        encoded = svg_id(name)
        if encoded in ids:
            raise ValueError('layer IDs must be unique simple identifiers')
        ids.add(encoded)
        if not isinstance(image, Image.Image):
            raise ValueError('mask must be a Pillow image')
        w, h = image.size
        if not w or not h or max(w, h) > LIMITS['side'] or (size is not None and size != image.size):
            raise ValueError('invalid or inconsistent canvas')
        size = image.size
        total += w*h
        if total > LIMITS['pixels']:
            raise ValueError('input pixel limit exceeded')
        validated.append((encoded, _mask_channel(image)))
    if not validated:
        raise ValueError('invalid layer count')
    budget = [0, 0]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">']
    def number(n):
        return str(n//2) if n % 2 == 0 else f'{n//2}.5'
    for encoded, alpha in validated:
        paths = []
        for loop in _loops(alpha, budget):
            coordinates = [f'{number(x)} {number(y)}' for x, y in loop]
            paths.append('M ' + ' L '.join(coordinates) + ' Z')
        parts.append(f'<path id={quoteattr(encoded)} fill-rule="evenodd" d={quoteattr(" ".join(paths))}/>')
    parts.append('</svg>')
    return ''.join(parts).encode('utf-8')
