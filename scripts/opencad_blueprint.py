"""Single indexed mesh, orthographic +Z hidden-line SVG.

Positions are in canonical metres; SVG coordinates and dimension labels are in
millimetres. Face winding must be consistent and shared edges must use shared
indices. Degenerate faces are rejected. Work is bounded by the edge/triangle
pair limit; this is a small-mesh drawing routine, not a general CAD renderer.
"""
from collections import defaultdict
from decimal import Context
from fractions import Fraction
import math
from numbers import Integral
import xml.etree.ElementTree as ET


_MAX_PAIRS = 1_000_000
_STROKE_WIDTH = 0.4


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _cross3(u, v):
    return (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])


def _normal(a, b, c):
    n = _cross3(_sub(b, a), _sub(c, a))
    if not any(n):
        raise ValueError('mesh contains a degenerate triangle')
    return n


def _crease(n, m, threshold):
    # Keep both products exact through cancellation. Their common scale
    # cancels in atan2, even when the original products exceed float range.
    cross = _cross3(n, m)
    dot = sum(x*y for x, y in zip(n, m))
    if not any(cross):
        return dot < 0
    scale = max(abs(dot), *map(abs, cross))
    angle = math.degrees(math.atan2(math.hypot(*(x / scale for x in cross)), dot / scale))
    return angle >= threshold or math.isclose(angle, threshold, rel_tol=1e-15)


def _integer_positions(points):
    """Use one power-of-two scale to preserve angles as well as visibility."""
    ratios = [[(int(x), 1) if isinstance(x, Integral) else x.as_integer_ratio()
               for x in point] for point in points]
    scale = max(d for row in ratios for _, d in row)
    return [tuple(n * (scale // d) for n, d in row) for row in ratios], scale


def _clip_positive(lo, hi, a, b):
    """Restrict [lo, hi] to (1-t)*a + t*b >= 0."""
    if a >= 0 and b >= 0:
        return lo, hi
    if a < 0 and b < 0:
        return None
    # Even cuts that round to the same float can be millimetres apart.
    t = Fraction(a, a - b)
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
    interval = (0, 1)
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
    groups = {}
    for p, q, pieces in edges:
        # A primitive integer direction and line offset identify coincident
        # projections without merging the sides of a very thin triangle.
        u, v = _sub(q[:2], p[:2])
        divisor = math.gcd(u, v)
        if u < 0 or (u == 0 and v < 0):
            divisor = -divisor
        direction = (u // divisor, v // divisor)
        key = (direction, _cross(direction, p))
        direction, events = groups.setdefault(key, ((u, v), []))

        # Order endpoints along the dominant axis of the first edge.
        axis = int(abs(direction[1]) > abs(direction[0]))
        sign = 1 if direction[axis] > 0 else -1
        def endpoint(t):
            x, y = p[0] + u*t, p[1] + v*t
            return (sign * (x, y)[axis], x, y)

        for lo, hi, hidden in pieces:
            a, b = sorted((endpoint(lo), endpoint(hi)))
            if a[0] < b[0]:
                events.append((a, 1, hidden))
                events.append((b, -1, hidden))

    for _, events in groups.values():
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
        positions, scale = _integer_positions(mesh.positions)
        faces = [tuple(int(i) for i in face) for face in mesh.triangles]
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid mesh') from exc
    if not positions or not faces or any(len(p) != 3 for p in positions):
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
            silhouette = (n[2] <= 0 <= m[2] or m[2] <= 0 <= n[2]) and (n[2] != 0 or m[2] != 0)
            selected = silhouette or _crease(n, m, crease_angle_deg)
        if selected:
            edges.append((edge, adjacent))
    if len(edges) * len(faces) > _MAX_PAIRS:
        raise ValueError('mesh exceeds drawing work limit')
    used = [positions[i] for i in sorted({i for face in faces for i in face})]
    minx, maxx = min(p[0] for p in used), max(p[0] for p in used)
    miny, maxy = min(p[1] for p in used), max(p[1] for p in used)

    def mm(distance):
        return float(distance * 1000 / scale)

    try:
        width, height = mm(maxx - minx), mm(maxy - miny)
    except OverflowError as exc:
        raise ValueError('mesh dimensions are too large') from exc
    label_text = f'Width: {width:.12g} mm; Height: {height:.12g} mm'
    # Fix the text advance in SVG units so the viewport does not depend on
    # the font installed by the viewer. Leave space for glyph overhang.
    label_width = len(label_text) * 5
    # Move the viewBox origin to inset the drawing without changing its scale.
    margin = max(2, _STROKE_WIDTH / 2, math.ulp(width), math.ulp(height))
    viewport_width = max(width, label_width) + 2 * margin
    viewport_height = max(height, 1) + 20 + 2 * margin
    root = ET.Element('svg', xmlns='http://www.w3.org/2000/svg',
                      viewBox=f'{-margin} {-margin} {viewport_width} {viewport_height}',
                      width=f'{viewport_width}mm', height=f'{viewport_height}mm')
    triangles = [tuple(positions[i] for i in f) for f in faces]

    # Reserve at least 12 fractional digits in mm even at the far edge.
    # An absolute float coordinate there can lose a whole short stroke.
    digits = len(str(int(max(width, height))))
    numbers = Context(prec=max(20, digits + 12))

    def coordinate(distance):
        n, d = distance.as_integer_ratio()
        return str(numbers.divide(n * 1000, d * scale))

    projected = []
    for (i, j), adjacent in edges:
        p, q = positions[i], positions[j]
        if p[:2] == q[:2]:
            continue
        intervals = []
        for k, tri in enumerate(triangles):
            if k not in adjacent:
                interval = _covered_interval(p, q, tri)
                if interval is not None:
                    intervals.append(interval)
        merged = []
        for lo, hi in sorted(intervals):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        pieces = []
        start = 0
        for lo, hi in merged:
            if lo > start:
                pieces.append((start, lo, False))
            pieces.append((lo, hi, True))
            start = hi
        if start < 1:
            pieces.append((start, 1, False))
        projected.append((p, q, pieces))

    for a, b, hidden in _projected_strokes(projected):
        attrs = {'class': 'edge',
                 'x1': coordinate(a[0] - minx), 'y1': coordinate(maxy - a[1]),
                 'x2': coordinate(b[0] - minx), 'y2': coordinate(maxy - b[1]),
                 'stroke': 'black', 'stroke-width': str(_STROKE_WIDTH)}
        if hidden:
            # Fit at least two dash-gap cycles along the projected piece.
            dash = min(4.0, math.hypot(mm(b[0] - a[0]), mm(b[1] - a[1])) / 4)
            attrs['stroke-dasharray'] = f'{dash:.12g},{dash:.12g}'
        ET.SubElement(root, 'line', attrs)
    label = ET.SubElement(root, 'text', {'x': '0', 'y': str(max(height, 1)+10), 'font-size': '5', 'font-family': 'monospace', 'textLength': str(label_width), 'lengthAdjust': 'spacingAndGlyphs'})
    label.text = label_text
    return ET.tostring(root, encoding='unicode', short_empty_elements=True)


def blueprint_sheet_svg(mesh, part_info=None, projection='third-angle', crease_angle_deg=30.0):
    """Draw front, top, right, and isometric orthographic views in metric units.

    ``part_info`` is an optional mapping with ``title``, ``part_number``,
    ``revision`` and ``material`` fields. Each view is classified in its own
    orthonormal basis. ``projection`` selects the conventional view placement.
    """
    if projection not in ('first-angle', 'third-angle'):
        raise ValueError("projection must be 'first-angle' or 'third-angle'")
    if isinstance(crease_angle_deg, bool) or not isinstance(crease_angle_deg, (int, float)) or not math.isfinite(crease_angle_deg) or not 0 <= crease_angle_deg <= 180:
        raise ValueError('crease angle must be between 0 and 180 degrees')
    info = {} if part_info is None else dict(part_info)
    try:
        positions, _ = _integer_positions(mesh.positions)
        raw_faces = list(mesh.triangles)
        faces = [tuple(int(i) for i in face) for face in raw_faces]
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid mesh') from exc
    if not positions or not faces or any(len(p) != 3 for p in positions):
        raise ValueError('mesh needs finite 3D positions and triangles')
    adjacency = defaultdict(list)
    for index, face in enumerate(faces):
        if len(face) != 3 or any(i < 0 or i >= len(positions) or i != raw
                                 for i, raw in zip(face, raw_faces[index])):
            raise ValueError('invalid triangle indices')
        _normal(*(positions[i] for i in face))
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            adjacency[tuple(sorted((a, b)))].append(index)
    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))
    def cross(a, b):
        return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    def unit(a):
        length = math.sqrt(dot(a, a))
        return tuple(x/length for x in a)
    eye = unit((1, 1, 1))
    iso_right = unit(cross((0, 0, 1), eye))
    iso_up = unit(cross(eye, iso_right))
    bases = {
        'front': ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
        'top': ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        'right': ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
        'isometric': (iso_right, iso_up, eye),
    }
    # Apply the established selected-edge × triangle budget across views.
    # Normal directions are transformed by the same view basis as the mesh.
    normals = [_normal(*(positions[i] for i in face)) for face in faces]
    selected_total = 0
    for _, _, view_eye in bases.values():
        selected = 0
        for adjacent in adjacency.values():
            if len(adjacent) != 2:
                selected += 1
                continue
            n, m = (normals[i] for i in adjacent)
            nd, md = dot(n, view_eye), dot(m, view_eye)
            if ((nd <= 0 <= md or md <= 0 <= nd) and (nd != 0 or md != 0)) or _crease(n, m, crease_angle_deg):
                selected += 1
        selected_total += selected
    if selected_total * len(faces) > _MAX_PAIRS:
        raise ValueError('mesh exceeds drawing work limit')
    used_indices = sorted({i for face in faces for i in face})
    used_positions = [mesh.positions[i] for i in used_indices]
    remap = {old: new for new, old in enumerate(used_indices)}
    view_faces = [tuple(remap[i] for i in face) for face in faces]
    rendered = {}
    projected_sizes = {}
    for name, basis in bases.items():
        transformed = [tuple(dot(p, axis) for axis in basis) for p in used_positions]
        proxy = type('MeshView', (), {'positions': transformed, 'triangles': view_faces})()
        rendered[name] = ET.fromstring(blueprint_svg(proxy, crease_angle_deg))
        projected_sizes[name] = tuple((max(p[j] for p in transformed)-min(p[j] for p in transformed))*1000 for j in (0,1))

    extents = [float((max(p[i] for p in used_positions)-min(p[i] for p in used_positions))*1000) for i in range(3)]
    cell = max(1.0, *(max(size) for size in projected_sizes.values())) + 22
    margin, header = 12.0, 30.0
    title_text = ' | '.join(f'{k}: {v}' for k, v in
                            [('Title', str(info.get('title', 'Part drawing')))] +
                            [(key.replace('_', ' ').title(), str(info[key]))
                             for key in ('part_number', 'revision', 'material') if key in info])
    sheet_w = max(2*cell + 2*margin, len(title_text)*3 + 2*margin)
    sheet_h = 2*cell + 2*margin + header
    sheet = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', width=f'{sheet_w:g}mm', height=f'{sheet_h:g}mm', viewBox=f'0 0 {sheet_w:g} {sheet_h:g}', attrib={'data-projection': projection})
    if projection == 'third-angle':
        slots = {'front':(0,1), 'top':(0,0), 'right':(1,1), 'isometric':(1,0)}
    else:
        slots = {'front':(1,0), 'top':(1,1), 'right':(0,0), 'isometric':(0,1)}
    for name, (col, row) in slots.items():
        view = rendered[name]
        x = margin + col*cell
        y = header + margin + row*cell
        group = ET.SubElement(sheet, 'g', {'data-view':name, 'transform':f'translate({x:.12g} {y:.12g})'})
        for child in list(view):
            if child.tag.endswith('text'):
                continue
            group.append(child)
        ET.SubElement(group, 'text', {'class':'view-label','x':'0','y':'-4','font-size':'5'}).text = name.upper()
        # Horizontal and vertical dimensions are in the same millimetre scale.
        dims = projected_sizes[name]
        for index, (axis, value) in enumerate(zip(('width','height'), dims)):
            y_dim = dims[1] + 8 + index*5
            ET.SubElement(group, 'text', {'class':'dimension','data-axis':axis,'x':'0','y':f'{y_dim:.12g}','font-size':'4'}).text = f'{value:.12g} mm'
    ET.SubElement(sheet, 'text', {'class':'title-block','x':str(margin),'y':'18',
                                  'font-size':'5','font-family':'monospace',
                                  'textLength':str(len(title_text)*3),
                                  'lengthAdjust':'spacingAndGlyphs'}).text = title_text
    ET.SubElement(sheet, 'text', {'class':'overall-dimensions','x':str(margin),'y':'25','font-size':'4'}).text = 'Overall X × Y × Z: ' + ' × '.join(f'{v:.12g} mm' for v in extents)
    return ET.tostring(sheet, encoding='unicode', short_empty_elements=True)
