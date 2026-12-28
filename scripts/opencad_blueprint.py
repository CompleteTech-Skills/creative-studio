"""Single indexed mesh, orthographic +Z hidden-line SVG.

Positions are in canonical metres; SVG coordinates and dimension labels are in
millimetres. Face winding must be consistent and shared edges must use shared
indices. Degenerate faces are rejected. Work is bounded by the edge/triangle
pair limit; this is a small-mesh drawing routine, not a general CAD renderer.
"""
from collections import defaultdict
import math
import xml.etree.ElementTree as ET


_MAX_PAIRS = 1_000_000


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _normal(a, b, c):
    u, v = _sub(b, a), _sub(c, a)
    n = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
    length = math.hypot(*n)
    if not math.isfinite(length) or length == 0:
        raise ValueError('mesh contains a degenerate triangle')
    return tuple(x / length for x in n)


def _integer_positions(points):
    """Scale each axis exactly so visibility predicates use integer arithmetic."""
    # Float denominators are powers of two, so the largest is a common
    # multiple. Each axis scale cancels in the clipping ratios.
    axes = []
    for axis in range(3):
        ratios = [p[axis].as_integer_ratio() for p in points]
        scale = max(d for _, d in ratios)
        axes.append([n * (scale // d) for n, d in ratios])
    return list(zip(*axes))


def _clip_positive(lo, hi, a, b):
    """Restrict [lo, hi] to (1-t)*a + t*b >= 0."""
    if a >= 0 and b >= 0:
        return lo, hi
    if a < 0 and b < 0:
        return None
    # Only divide for a crossing within the edge.
    t = a / (a - b)
    if a < 0:
        lo = max(lo, t)
    else:
        hi = min(hi, t)
    return (lo, hi) if lo < hi else None


def _covered_interval(p, q, triangle):
    a, b, c = triangle
    area = _cross(_sub(b, a), _sub(c, a))
    if area == 0:
        return None
    # Keep barycentric weights multiplied by |area|. The same positive
    # factor at both endpoints preserves signs and crossing locations.
    sign = 1 if area > 0 else -1
    def weights(point):
        u, v, w = _sub(a, point), _sub(b, point), _sub(c, point)
        return sign * _cross(v, w), sign * _cross(w, u), sign * _cross(u, v)

    wp, wq = weights(p), weights(q)
    interval = (0.0, 1.0)
    for x, y in zip(wp, wq):
        interval = _clip_positive(*interval, x, y)
        if interval is None:
            return None
    # Only a strictly nearer triangle hides the edge.
    zp = sum(w * (v[2] - p[2]) for w, v in zip(wp, triangle))
    zq = sum(w * (v[2] - q[2]) for w, v in zip(wq, triangle))
    if zp == zq == 0:
        return None
    return _clip_positive(*interval, zp, zq)


def _projected_strokes(edges):
    """Sweep collinear projections together, including reversed edges."""
    # Group whole edges before considering their visibility cuts. There are
    # at most three selected edges per triangle, so this stays within O(E*F).
    groups = []
    for p, q, pieces in edges:
        dx, dy = _sub(q, p)
        length = math.hypot(dx, dy)
        if not length:
            continue
        for origin, direction, events in groups:
            if all(abs(_cross(direction, _sub(v, origin))) <= length * 1e-12
                   for v in (p, q)):
                break
        else:
            origin = p
            direction = (dx / length, dy / length)
            events = []
            groups.append((origin, direction, events))

        # Order endpoints along the dominant axis of the first edge.
        axis = int(abs(direction[1]) > abs(direction[0]))
        sign = 1 if direction[axis] > 0 else -1
        def endpoint(t):
            x, y = q if t == 1 else (p[0] + dx*t, p[1] + dy*t)
            return (sign * (x, y)[axis], x, y)

        for lo, hi, hidden in pieces:
            a, b = sorted((endpoint(lo), endpoint(hi)))
            if a[0] < b[0]:
                events.append((a, 1, hidden))
                events.append((b, -1, hidden))

    for _, _, events in groups:
        # Keep touching visible edges distinct, but continue the dash
        # pattern through a shared endpoint of two hidden pieces.
        def event_order(event):
            point, delta, hidden = event
            return point[0], -delta if hidden else delta

        visible_count = hidden_count = 0
        start = style = None
        for point, delta, hidden in sorted(events, key=event_order):
            if hidden:
                hidden_count += delta
            else:
                visible_count += delta
            current = None
            if visible_count or hidden_count:
                current = visible_count == 0
            if current != style:
                if style is not None and start[0] < point[0]:
                    yield start[1:], point[1:], style
                start, style = point, current


def blueprint_svg(mesh, crease_angle_deg=30.0):
    """Return a deterministic SVG string for one indexed rig_models.Mesh.

    The eye is at +Z. Boundaries, silhouettes and dihedral angles at least the
    threshold are drawn; coplanar seams are omitted even at zero threshold.
    Hidden portions have a dashed stroke. Input is limited to one million
    candidate edge/triangle pairs and finite, nondegenerate triangles.
    """
    if isinstance(crease_angle_deg, bool) or not isinstance(crease_angle_deg, (int, float)) or not math.isfinite(crease_angle_deg) or not 0 <= crease_angle_deg <= 180:
        raise ValueError('crease angle must be between 0 and 180 degrees')
    try:
        positions = [tuple(float(x) for x in p) for p in mesh.positions]
        faces = [tuple(int(i) for i in face) for face in mesh.triangles]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid mesh') from exc
    if not positions or not faces or any(len(p) != 3 or not all(math.isfinite(x) for x in p) for p in positions):
        raise ValueError('mesh needs finite 3D positions and triangles')
    if any(len(f) != 3 or any(i < 0 or i >= len(positions) or i != raw for i, raw in zip(f, original)) for f, original in zip(faces, mesh.triangles)):
        raise ValueError('invalid triangle indices')
    normals = []
    adjacency = defaultdict(list)
    for index, face in enumerate(faces):
        normals.append(_normal(*(positions[i] for i in face)))
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            adjacency[tuple(sorted((a, b)))].append(index)
    edges = []
    for edge, adjacent in sorted(adjacency.items()):
        selected = len(adjacent) != 2
        if not selected:
            n, m = (normals[i] for i in adjacent)
            dot = sum(x*y for x, y in zip(n, m))
            cross = (n[1]*m[2]-n[2]*m[1], n[2]*m[0]-n[0]*m[2], n[0]*m[1]-n[1]*m[0])
            angle = math.degrees(math.atan2(math.hypot(*cross), dot))
            silhouette = (n[2] <= 0 <= m[2] or m[2] <= 0 <= n[2]) and (n[2] != 0 or m[2] != 0)
            selected = silhouette or (angle > 1e-7 and angle + 1e-12 >= crease_angle_deg)
        if selected:
            edges.append((edge, adjacent))
    if len(edges) * len(faces) > _MAX_PAIRS:
        raise ValueError('mesh exceeds drawing work limit')
    used = [positions[i] for i in sorted({i for face in faces for i in face})]
    minx, maxx = min(p[0] for p in used), max(p[0] for p in used)
    miny, maxy = min(p[1] for p in used), max(p[1] for p in used)
    span = max(maxx-minx, maxy-miny, max(p[2] for p in used)-min(p[2] for p in used))
    width, height = (maxx-minx)*1000, (maxy-miny)*1000
    if not all(math.isfinite(x) for x in (span, width, height)):
        raise ValueError('mesh dimensions are too large')
    def fmt(x):
        return format(0.0 if abs(x) < 1e-12 else x, '.12g')
    label_text = f'Width: {fmt(width)} mm; Height: {fmt(height)} mm'
    # Fix the text advance in SVG units so the viewport does not depend on
    # the font installed by the viewer. Leave space for glyph overhang.
    label_width = len(label_text) * 5
    viewport_width = max(width, 1, label_width + 4)
    root = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', viewBox=f'0 0 {fmt(viewport_width)} {fmt(max(height, 1) + 20)}', width=f'{fmt(viewport_width)}mm', height=f'{fmt(max(height, 1) + 20)}mm')
    exact = _integer_positions(positions)
    triangles = [tuple(exact[i] for i in f) for f in faces]
    def point(v):
        return ((v[0]-minx)*1000, (maxy-v[1])*1000)

    projected = []
    for (i, j), adjacent in edges:
        p, q = positions[i], positions[j]
        if p[:2] == q[:2]:
            continue
        intervals = []
        for k, tri in enumerate(triangles):
            if k not in adjacent:
                interval = _covered_interval(exact[i], exact[j], tri)
                if interval is not None:
                    intervals.append(interval)
        merged = []
        for lo, hi in sorted(intervals):
            if merged and lo <= merged[-1][1] + 1e-12:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        pieces = []
        start = 0.0
        for lo, hi in merged:
            if lo > start + 1e-12:
                pieces.append((start, lo, False))
            if hi > lo + 1e-12:
                pieces.append((lo, hi, True))
            start = max(start, hi)
        if start < 1 - 1e-12:
            pieces.append((start, 1.0, False))
        projected.append((point(p), point(q), pieces))

    for (x1, y1), (x2, y2), hidden in _projected_strokes(projected):
        attrs = {'class': 'edge', 'x1': fmt(x1), 'y1': fmt(y1), 'x2': fmt(x2), 'y2': fmt(y2), 'stroke': 'black', 'stroke-width': '0.4'}
        if hidden:
            # Fit at least two dash-gap cycles along the projected piece.
            dash = min(4.0, math.hypot(x2 - x1, y2 - y1) / 4)
            attrs['stroke-dasharray'] = f'{dash:.12g},{dash:.12g}'
        ET.SubElement(root, 'line', attrs)
    label = ET.SubElement(root, 'text', {'x': '2', 'y': fmt(max(height, 1)+10), 'font-size': '5', 'font-family': 'monospace', 'textLength': fmt(label_width), 'lengthAdjust': 'spacingAndGlyphs'})
    label.text = label_text
    return ET.tostring(root, encoding='unicode', short_empty_elements=True)
