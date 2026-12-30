"""Cut lengths and two-pose tension checks for sampled wire paths.

Each wire has string wire_id, from_connector and to_connector fields and a
path_m sequence of at least two XYZ points in meters. Pose mappings have two
pose names, each mapping every wire_id to its two endpoint positions in meters.
Paths and endpoints must already be evaluated in a common coordinate frame.
These checks do not evaluate joints, route wires, or detect pinching.
"""

from decimal import Context, Decimal, localcontext
from html import escape
import math
import re
from itertools import chain, pairwise


def _point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError('coordinates must be XYZ triples')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value):
        raise ValueError('coordinates must be finite numbers')
    try:
        point = tuple(float(x) for x in value)
    except OverflowError as exc:
        raise ValueError('coordinates must be finite numbers') from exc
    if not all(math.isfinite(x) for x in point):
        raise ValueError('coordinates must be finite numbers')
    return point


def _distance(a, b):
    length = math.dist(_point(a), _point(b))
    if not math.isfinite(length):
        raise ValueError('distance is not finite')
    return length


def _lengths(wires):
    if not isinstance(wires, (list, tuple)):
        raise ValueError('wires must be a sequence')
    lengths = []
    ids = set()
    for wire in wires:
        if not isinstance(wire, dict):
            raise ValueError('wire must be a mapping')
        for key in ('wire_id', 'from_connector', 'to_connector'):
            if not isinstance(wire.get(key), str) or not wire[key]:
                raise ValueError(f'{key} must be a nonempty string')
        if wire['wire_id'] in ids:
            raise ValueError('duplicate wire_id')
        ids.add(wire['wire_id'])
        path = wire.get('path_m')
        if not isinstance(path, (list, tuple)) or len(path) < 2:
            raise ValueError('path must contain at least two points')
        try:
            length = math.fsum(_distance(a, b) for a, b in zip(path, path[1:]))
        except OverflowError as exc:
            raise ValueError('path length is not finite') from exc
        if not math.isfinite(length) or not math.isfinite(length * 1000):
            raise ValueError('path length is not finite')
        lengths.append((wire, length))
    return lengths


def make_cut_list(wires):
    """Return JSON-compatible rows with segment-summed cut lengths in mm."""
    return [{'wire_id': wire['wire_id'], 'from_connector': wire['from_connector'],
             'to_connector': wire['to_connector'], 'cut_length_mm': length * 1000}
            for wire, length in _lengths(wires)]




def _drawing_metadata(wire):
    """Validate annotations used by the assembly drawing."""
    color = wire.get('color', '#333333')
    if (not isinstance(color, str) or not color or len(color) > 40
            or any(ord(char) < 32 for char in color)):
        raise ValueError('color must be a short text label')
    stroke = color if re.fullmatch(
        r'(?:#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{4}|[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})|[A-Za-z]{1,20})', color) else '#555555'
    diameter = wire.get('bundle_diameter_mm', 0)
    if isinstance(diameter, bool) or not isinstance(diameter, (int, float)):
        raise ValueError('bundle_diameter_mm must be a finite nonnegative number')
    try:
        diameter = float(diameter)
    except OverflowError as exc:
        raise ValueError('bundle_diameter_mm must be a finite nonnegative number') from exc
    if not math.isfinite(diameter) or diameter < 0:
        raise ValueError('bundle_diameter_mm must be a finite nonnegative number')
    labels = []
    for name in ('heatshrink_label', 'from_pin', 'to_pin'):
        value = wire.get(name, '')
        if not isinstance(value, str):
            raise ValueError(f'{name} must be a string')
        if len(value) > 200 or any(ord(char) < 32 for char in value):
            raise ValueError(f'{name} is too long or contains control characters')
        labels.append(value)
    return color, stroke, diameter, *labels


def _xml_text(value):
    return escape(str(value), quote=True)


def make_nailboard(wires):
    """Return deterministic assembly SVG and companion cut-list rows.

    The SVG is topological: connector positions are diagram coordinates on a
    regular grid. Physical lengths always come from the original sampled
    ``path_m`` data via :func:`make_cut_list`.
    """
    lengths = _lengths(wires)
    cut_list = make_cut_list(wires)
    if not lengths:
        raise ValueError('at least one wire is required')
    metadata, adjacency, edge_pairs = {}, {}, set()
    used_pins = set()
    for wire, _ in lengths:
        for name in ('wire_id', 'from_connector', 'to_connector'):
            value = wire[name]
            if (len(value) > 200 or any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF
                                        for char in value)):
                raise ValueError(f'{name} is too long or contains invalid XML text')
        a, b = wire['from_connector'], wire['to_connector']
        if a == b:
            raise ValueError('cyclic layout: a wire cannot connect a connector to itself')
        pair = tuple(sorted((a, b)))
        if pair in edge_pairs:
            raise ValueError('ambiguous layout: multiple wires connect the same connectors')
        edge_pairs.add(pair)
        adjacency.setdefault(a, []).append((b, wire['wire_id']))
        adjacency.setdefault(b, []).append((a, wire['wire_id']))
        metadata[wire['wire_id']] = _drawing_metadata(wire)
        _, _, _, _, from_pin, to_pin = metadata[wire['wire_id']]
        for connector, pin in ((a, from_pin), (b, to_pin)):
            if pin:
                terminal = (connector, pin)
                if terminal in used_pins:
                    raise ValueError('ambiguous layout: connector pin is assigned to multiple wires')
                used_pins.add(terminal)

    root = min(adjacency)
    seen, queue, parent = {root}, [root], {root: None}
    while queue:
        here = queue.pop(0)
        for there, _ in sorted(adjacency[here]):
            if there not in seen:
                seen.add(there)
                parent[there] = here
                queue.append(there)
    if len(seen) != len(adjacency):
        raise ValueError('disconnected layout: all wires must form one connected tree')
    if len(edge_pairs) != len(adjacency) - 1:
        raise ValueError('cyclic layout: only connected tree layouts are supported')

    children = {connector: [] for connector in adjacency}
    for connector, p in parent.items():
        if p is not None:
            children[p].append(connector)
    positions, next_leaf = {}, [0]

    def place(connector, depth):
        ordered = sorted(children[connector])
        if ordered:
            child_x = [place(child, depth + 1) for child in ordered]
            x = math.fsum(child_x) / len(child_x)
        else:
            x = 120.0 + next_leaf[0] * 130.0
            next_leaf[0] += 1
        positions[connector] = (x, 90.0 + depth * 100.0)
        return x

    place(root, 0)
    min_x = min(x for x, _ in positions.values())
    max_x = max(x for x, _ in positions.values())
    max_y = max(y for _, y in positions.values())
    max_label = max([len(wire['wire_id']) for wire, _ in lengths]
                    + [len(wire.get('heatshrink_label', '')) for wire, _ in lengths]
                    + [len(connector) for connector in adjacency])
    table_chars = max(len(wire['from_connector']) + len(wire.get('from_pin', ''))
                     + len(wire['to_connector']) + len(wire.get('to_pin', ''))
                     + len(wire['wire_id']) + 32 for wire, _ in lengths)
    width = max(320, int(max_x - min_x + 240), max_label * 8 + 40, table_chars * 6 + 20)
    height = max(240, int(max_y + 100)) + max(60, 16 + 14 * len(lengths))
    if len(positions) > 500 or len(lengths) > 1000 or width > 4096 or height > 4096:
        raise ValueError('layout exceeds supported drawing size')
    shift = 120 - min_x
    positions = {key: (x + shift, y) for key, (x, y) in positions.items()}
    by_id = {wire['wire_id']: wire for wire, _ in lengths}
    cuts = {row['wire_id']: row for row in cut_list}
    rows = []
    for wire_id in sorted(by_id):
        wire, cut = by_id[wire_id], cuts[wire_id]
        x1, y1 = positions[wire['from_connector']]
        x2, y2 = positions[wire['to_connector']]
        color, stroke, diameter, heat, from_pin, to_pin = metadata[wire_id]
        rows.append((wire, cut, x1, y1, x2, y2, color, stroke, diameter,
                     heat or wire_id, from_pin, to_pin, (x1+x2)/2, (y1+y2)/2))

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<title>Harness assembly drawing</title>',
           '<desc>Diagram layout; cut lengths use sampled XYZ paths.</desc>',
           '<g fill="none" stroke-linecap="round">']
    for wire, cut, x1, y1, x2, y2, color, stroke, diameter, label, fp, tp, mx, my in rows:
        stroke_width = max(2, min(12, 2 + diameter / 2))
        svg.append(f'<path d="M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}" stroke="{_xml_text(stroke)}" stroke-width="{stroke_width:.1f}"/>')
        svg.append(f'<text x="{mx:.1f}" y="{my-7:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#111">{_xml_text(label)}</text>')
        svg.append(f'<text x="{mx:.1f}" y="{my+10:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#333">{_xml_text(cut["cut_length_mm"])} mm · Ø {_xml_text(diameter)} mm · {_xml_text(color)}</text>')
    svg.append('</g><g fill="#fff" stroke="#111" stroke-width="2">')
    for connector in sorted(positions):
        x, y = positions[connector]
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8"/>')
    svg.append('</g><g font-family="sans-serif" font-size="12" fill="#111">')
    for connector in sorted(positions):
        x, y = positions[connector]
        svg.append(f'<text x="{x:.1f}" y="{y-14:.1f}" text-anchor="middle">{_xml_text(connector)}</text>')
    table_y = height - 16 - 14 * len(rows)
    for index, row in enumerate(rows):
        wire, cut, fp, tp = row[0], row[1], row[10], row[11]
        y = table_y + index * 14
        svg.append(f'<text x="8" y="{y}" font-size="10">{_xml_text(wire["from_connector"])}:{_xml_text(fp)} → {_xml_text(wire["to_connector"])}:{_xml_text(tp)} · {_xml_text(wire["wire_id"])} · {_xml_text(cut["cut_length_mm"])} mm</text>')
    svg.append('</g></svg>')
    return {'svg': '\n'.join(svg), 'cut_list': cut_list}


def _decimal_distance(a, b):
    deltas = (Decimal(str(x)) - Decimal(str(y)) for x, y in zip(a, b))
    return sum(d * d for d in deltas).sqrt()


def _tension_lengths(path, pair, length, chord, required):
    # Subtraction can lose precision at the scale of the coordinates. Allow
    # for both endpoints of every segment and the chord in the fallback test.
    coordinate_scale = max(abs(x) for point in chain(path, pair) for x in point)
    scale = max(length, required, coordinate_scale)
    if abs(length - required) > 8 * len(path) * math.ulp(scale):
        return length, chord, required

    with localcontext(Context(prec=60)) as ctx:
        routed = sum(_decimal_distance(a, b) for a, b in pairwise(path))
        chord = _decimal_distance(*pair)
        required = chord * Decimal('1.02')
        # Discard guard digits from independently rounded square roots.
        ctx.prec = 40
        return +routed, +chord, +required


def check_tension(wires, poses):
    """Return each wire/pose failing 1.02 times the endpoint chord in meters.

    Exactly two named poses and endpoint pairs for every wire are required.
    Near the margin, compare distances from the decimal coordinate strings.
    """
    lengths = _lengths(wires)
    if not isinstance(poses, dict) or len(poses) != 2:
        raise ValueError('exactly two named poses are required')
    ids = {wire['wire_id'] for wire, _ in lengths}
    failures = []
    for pose, endpoints in poses.items():
        if not isinstance(pose, str) or not pose or not isinstance(endpoints, dict) or set(endpoints) != ids:
            raise ValueError('each pose must contain endpoints for every wire')
        for wire, length in lengths:
            pair = endpoints[wire['wire_id']]
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError('each wire needs two endpoints')
            chord = _distance(*pair)
            required = chord * 1.02
            if not math.isfinite(required):
                raise ValueError('required length is not finite')
            routed, chord, required = _tension_lengths(wire['path_m'], pair, length, chord, required)
            if routed < required:
                failures.append({'wire_id': wire['wire_id'], 'pose': pose,
                                 'chord_m': float(chord), 'required_length_m': float(required),
                                 'routed_length_m': float(routed)})
    return failures
