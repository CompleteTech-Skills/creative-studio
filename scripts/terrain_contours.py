"""Bounded marching squares over Scene3D height samples.

Levels are integer multiples of the interval, including zero and negative
multiples. Samples exactly at a level are on the high side. Flat level edges
therefore appear only where they border lower samples. Ambiguous saddles use
an asymptotic decider, with a fixed tie break. Isolated points are omitted.
The output is a list of dictionaries containing level, major and X/Y/Z points;
closed paths repeat their first point. SVG projects +X right and +Z down.
"""
from fractions import Fraction
import json
from itertools import groupby
import math
import struct
import sys
from xml.etree import ElementTree as ET

from scene3d_terrain import Heightfield

MAX_LEVELS = 256
MAX_SEGMENTS = 1_000_000


def _saddle_determinant(values, level):
    """Return the determinant scaled by a positive square, preserving its sign."""
    # All denominators are powers of two. Scale to common integer units
    # before subtraction so neither offsets nor products lose precision.
    ratios = [v.as_integer_ratio() for v in (*values, level)]
    scale = max(d for _, d in ratios)
    a, b, c, d, h = (num * (scale // den) for num, den in ratios)
    return (a - h) * (c - h) - (b - h) * (d - h)


def _exact_crossing(u, v, a, b, level):
    """Round in meters when the edge fraction would lose bits or vanish."""
    start = Fraction(a)
    ratio = (Fraction(level) - start) / (Fraction(b) - start)
    origin = Fraction(u)
    return float(origin + ratio * (Fraction(v) - origin))


def _crossing(u, v, a, b, level):
    """Interpolate the varying coordinate from the nearer height a."""
    delta = b - a
    t = (level - a) / delta
    if t < sys.float_info.min:
        return _exact_crossing(u, v, a, b, level)
    # On edges bisected by the origin, use the midpoint only when it
    # is closer than u. Near u, the residual can round to ±delta.
    if t > 0.25 and u == -v:
        residual = math.fsum((level, level, -a, -b))
        coordinate = v * (residual / delta)
    else:
        coordinate = u + t * (v - u)
    # Rounding the height span can snap an interior crossing to a
    # corner even for normal t. Confirm it before stitching the path.
    if coordinate == u or coordinate == v:
        return _exact_crossing(u, v, a, b, level)
    return coordinate


def extract_contours(terrain, contour_interval_m, major_every=5, *, max_levels=MAX_LEVELS,
                     max_segments=MAX_SEGMENTS):
    """Return deterministic polylines in centered, Y-up meters.

    The segment limit is a conservative upper bound (two segments per cell per
    level), checked before scanning cells. Lower caller limits may be supplied.
    """
    if not isinstance(terrain, Heightfield):
        raise ValueError('Expected a Scene3D Heightfield')
    if (type(contour_interval_m) not in (int, float) or
            not math.isfinite(contour_interval_m) or contour_interval_m <= 0):
        raise ValueError('Interval must be positive and finite')
    if type(major_every) is not int or major_every < 1:
        raise ValueError('major_every must be a positive integer')
    if (type(max_levels) is not int or not 1 <= max_levels <= MAX_LEVELS or
            type(max_segments) is not int or not 1 <= max_segments <= MAX_SEGMENTS):
        raise ValueError('Invalid contour budget')
    h = terrain.heights
    lo, hi = float(h.min()), float(h.max())
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError('Heights must be finite')
    # Avoid creating huge integer ranges or overflowing a division for tiny intervals.
    low_ratio, high_ratio = lo / contour_interval_m, hi / contour_interval_m
    if not math.isfinite(low_ratio) or not math.isfinite(high_ratio):
        raise ValueError('Too many contour levels')
    first, last = math.ceil(low_ratio), math.floor(high_ratio)
    # Division and the multiplication used by the scan can round differently.
    # Correct both bounds using the latter, before applying the budgets. Limit
    # the search as very large indices can map many integers to the same float.
    def level_at(index):
        try:
            return index * contour_interval_m
        except OverflowError:
            return math.inf if index > 0 else -math.inf

    for _ in range(max_levels + 1):
        if level_at(first) < lo:
            first += 1
        elif level_at(first - 1) >= lo:
            first -= 1
        else:
            break
    else:
        raise ValueError('Contour budget exceeded')
    for _ in range(max_levels + 1):
        if level_at(last) > hi:
            last -= 1
        elif level_at(last + 1) <= hi:
            last += 1
        else:
            break
    else:
        raise ValueError('Contour budget exceeded')
    levels = max(0, last - first + 1)
    n = terrain.resolution
    if levels > max_levels or levels * (n - 1) ** 2 * 2 > max_segments:
        raise ValueError('Contour budget exceeded')
    # Distinct indices can round to the same float, duplicating paths and
    # potentially assigning the same elevation to both SVG layers.
    for index in range(first + 1, last + 1):
        if level_at(index) <= level_at(index - 1):
            raise ValueError('Contour levels must be strictly increasing')
    center = (n - 1) / 2
    # Normalize first so the endpoints are exactly ±0.5 before scaling,
    # matching the inclusive bounds used by Heightfield.sample().
    offsets = [(i - center) / (n - 1) for i in range(n)]
    xs = [offset * terrain.width for offset in offsets]
    zs = [offset * terrain.depth for offset in offsets]
    result = []
    for index in range(first, last + 1):
        level = index * contour_interval_m
        edges, nodes = set(), {}
        for z in range(n - 1):
            for x in range(n - 1):
                vertices = ((x, z), (x + 1, z), (x + 1, z + 1), (x, z + 1))
                values = [float(h[vz, vx]) for vx, vz in vertices]
                crossings = {}
                for edge in range(4):
                    a, b = edge, (edge + 1) % 4
                    if (values[a] >= level) == (values[b] >= level):
                        continue
                    # Start at the nearer height so a tiny offset never
                    # has to survive rounding a fraction close to one.
                    if abs(values[b] - level) < abs(values[a] - level):
                        a, b = b, a
                    va, vb = vertices[a], vertices[b]
                    ax, az = xs[va[0]], zs[va[1]]
                    if values[a] == level:
                        key = ('v', *va)
                        point = (ax, az)
                    else:
                        key = ('e', *sorted((va, vb)))
                        bx, bz = xs[vb[0]], zs[vb[1]]
                        if ax != bx:
                            point = (_crossing(ax, bx, values[a], values[b], level), az)
                        else:
                            point = (ax, _crossing(az, bz, values[a], values[b], level))
                    nodes.setdefault(key, point)
                    crossings[edge] = key
                if len(crossings) == 2:
                    pairs = [tuple(crossings.values())]
                elif len(crossings) == 4:
                    q = _saddle_determinant(values, level)
                    pairs = [(crossings[a], crossings[b]) for a, b in
                             (((0, 1), (2, 3)) if q >= 0 else ((3, 0), (1, 2)))]
                else:
                    pairs = []
                for a, b in pairs:
                    if a != b:
                        edges.add(tuple(sorted((a, b))))
        adjacency = {key: set() for edge in edges for key in edge}
        for a, b in edges:
            adjacency[a].add(b)
            adjacency[b].add(a)
        def order(key):
            return (nodes[key], key)
        # Start at endpoints and junctions, then walk any remaining rings.
        starts = sorted((k for k in adjacency if len(adjacency[k]) != 2), key=order)
        starts += sorted(adjacency, key=order)
        for start in starts:
            while adjacency[start]:
                path = [start]
                current = start
                while adjacency[current]:
                    nxt = min(adjacency[current], key=order)
                    adjacency[current].remove(nxt)
                    adjacency[nxt].remove(current)
                    path.append(nxt)
                    current = nxt
                    if current == start or len(adjacency[current]) != 1:
                        break
                # Distinct crossings can round to the same coordinate. Collapse
                # runs only after stitching so their neighbors stay connected.
                points = [[x, level, z] for (x, z), _ in groupby(map(nodes.get, path))]
                if len(points) < 2:
                    continue
                result.append({'level': level, 'major': index % major_every == 0, 'points': points})
    return result


def render_svg(terrain, contours):
    """Render extracted contours as major and minor SVG groups in meters."""
    root = ET.Element('svg', xmlns='http://www.w3.org/2000/svg',
                      viewBox=f'{-terrain.width / 2} {-terrain.depth / 2} {terrain.width} {terrain.depth}')
    for major, name, width in ((False, 'minor', 0.04), (True, 'major', 0.1)):
        group = ET.SubElement(root, 'g', id=name, fill='none', stroke='#222222',
                              **{'stroke-width': str(width)})
        for contour in contours:
            if contour['major'] != major:
                continue
            points = contour['points']
            commands = [f'{"M" if i == 0 else "L"} {x} {z}'
                        for i, (x, _, z) in enumerate(points)]
            if len(points) > 2 and points[0] == points[-1]:
                commands[-1] = 'Z'
            ET.SubElement(group, 'path', d=' '.join(commands),
                          **{'data-elevation': str(contour['level'])})
    return ET.tostring(root, encoding='unicode')


def _overlay_records(contours):
    """Validate extracted contour polylines for stable interchange exports."""
    if not isinstance(contours, (list, tuple)):
        raise ValueError('Contours must be a sequence')
    def finite_number(value):
        if type(value) not in (int, float):
            return False
        try:
            return math.isfinite(value)
        except OverflowError:
            return False

    records = []
    segments = 0
    for contour in contours:
        if not isinstance(contour, dict) or set(contour) != {'level', 'major', 'points'}:
            raise ValueError('Invalid contour record')
        level = contour['level']
        if not finite_number(level):
            raise ValueError('Contour levels must be finite numbers')
        if type(contour['major']) is not bool:
            raise ValueError('Contour classification must be boolean')
        points = contour['points']
        if not isinstance(points, (list, tuple)) or len(points) < 2:
            raise ValueError('Contour paths need at least two points')
        normalized = []
        for point in points:
            if (not isinstance(point, (list, tuple)) or len(point) != 3 or
                    any(not finite_number(value)
                        for value in point)):
                raise ValueError('Contour points must be finite X/Y/Z numbers')
            x, y, z = point
            if y != level:
                raise ValueError('Contour point elevation must match its level')
            normalized.append([x, y, z])
        segments += len(normalized) - 1
        if segments > MAX_SEGMENTS:
            raise ValueError('Contour segment budget exceeded')
        records.append({'level': level, 'major': contour['major'], 'points': normalized})
    return records


def export_polyline_json(contours):
    """Return deterministic compact JSON for extracted contour polylines."""
    document = {'coordinate_system': 'world_x_elevation_y_world_z_m',
                'contours': _overlay_records(contours),
                'format': 'hatch-terrain-contours', 'version': 1}
    try:
        return json.dumps(document, allow_nan=False, ensure_ascii=True,
                          separators=(',', ':'), sort_keys=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Contour data cannot be represented as JSON') from exc


def export_glb_lines(contours):
    """Return a GLB with one independent glTF LINE_STRIP per contour path."""
    records = _overlay_records(contours)
    binary = bytearray()
    accessors, views, primitives = [], [], []
    for record in records:
        positions = record['points']
        flattened = [coordinate for point in positions for coordinate in point]
        try:
            packed = struct.pack('<' + 'f' * len(flattened), *flattened)
            decoded = struct.unpack('<' + 'f' * len(flattened), packed)
        except (OverflowError, struct.error) as exc:
            raise ValueError('Contour coordinates are not representable as GLB float32') from exc
        if not all(math.isfinite(value) for value in decoded):
            raise ValueError('Contour coordinates are not representable as GLB float32')
        packed_level = struct.unpack('<f', struct.pack('<f', record['level']))[0]
        if any(decoded[index * 3 + 1] != packed_level
               for index in range(len(positions))):
            raise ValueError('Contour elevation is not representable consistently as GLB float32')
        offset = len(binary)
        binary.extend(packed)
        view_index = len(views)
        views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(packed)})
        xyz = [decoded[i:i+3] for i in range(0, len(decoded), 3)]
        accessor_index = len(accessors)
        accessors.append({'bufferView': view_index, 'componentType': 5126,
                          'count': len(positions), 'type': 'VEC3',
                          'min': [min(point[axis] for point in xyz) for axis in range(3)],
                          'max': [max(point[axis] for point in xyz) for axis in range(3)]})
        primitives.append({'attributes': {'POSITION': accessor_index}, 'mode': 3,
                           'extras': {'level': record['level'], 'major': record['major']}})
    document = {'asset': {'version': '2.0', 'generator': 'Creative Studio terrain contours'},
                'scene': 0, 'scenes': [{'nodes': [0] if primitives else []}]}
    if primitives:
        document.update({'nodes': [{'mesh': 0}], 'meshes': [{'primitives': primitives}],
                         'accessors': accessors, 'bufferViews': views,
                         'buffers': [{'byteLength': len(binary)}]})
    json_chunk = json.dumps(document, allow_nan=False, separators=(',', ':'),
                            sort_keys=True).encode('utf-8')
    json_chunk += b' ' * (-len(json_chunk) % 4)
    binary.extend(b'\0' * (-len(binary) % 4))
    chunks = struct.pack('<II', len(json_chunk), 0x4E4F534A) + json_chunk
    if primitives:
        chunks += struct.pack('<II', len(binary), 0x004E4942) + binary
    return struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks
