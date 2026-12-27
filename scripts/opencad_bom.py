"""Offline BOM inventory for indexed triangle meshes in millimetres.

Coordinates are compared exactly after subtracting the minimum on each axis;
no tolerance, rotations, unit conversion or mesh repair is applied. Duplicate
coordinate vertices remain distinct. Ambiguous coincident vertices are searched
up to a fixed limit; more complex meshes raise ValueError.
"""

import csv
from fractions import Fraction
import hashlib
import html
import io
import itertools
import json
import math
import numbers


_MAX_LABELINGS = 100_000


def _canonical_mesh(vertices, triangles):
    points = []
    for vertex in vertices:
        if len(vertex) != 3 or any(isinstance(v, bool) or not isinstance(v, numbers.Real)
                                   or not math.isfinite(v) for v in vertex):
            raise ValueError('vertices must contain finite three-dimensional coordinates')
        points.append(tuple(Fraction(v) for v in vertex))
    if not points:
        raise ValueError('mesh must have vertices')
    faces = []
    for triangle in triangles:
        if (len(triangle) != 3 or any(isinstance(i, bool) or not isinstance(i, int)
                                      or i < 0 or i >= len(points) for i in triangle)):
            raise ValueError('triangles must contain three valid vertex indices')
        faces.append(tuple(triangle))
    minima = [min(p[axis] for p in points) for axis in range(3)]
    normalized = [tuple(p[a] - minima[a] for a in range(3)) for p in points]
    dimensions = []
    for axis in range(3):
        extent = max(p[axis] for p in normalized)
        try:
            dimension = extent.numerator if extent.denominator == 1 else float(extent)
            if not math.isfinite(dimension):
                raise ValueError('coordinate range is too large')
        except OverflowError as exc:
            raise ValueError('coordinate range is too large') from exc
        dimensions.append(dimension)
    # A face contributes its two following coordinates in winding order at
    # every corner. The sorted multiset is invariant under face and vertex
    # reordering, and separates cap and wall vertices at a split rim.
    incident = [[] for _ in normalized]
    for a, b, c in faces:
        for vertex, following, preceding in ((a, b, c), (b, c, a), (c, a, b)):
            incident[vertex].append((normalized[following], normalized[preceding],
                                     vertex == following, vertex == preceding,
                                     following == preceding))
    groups = {}
    for index, point in enumerate(normalized):
        key = (point, tuple(sorted(incident[index])))
        groups.setdefault(key, []).append(index)
    ordered = sorted(groups)
    # Check the product before itertools.product materializes its pools.
    labelings = 1
    for key in ordered:
        for factor in range(2, len(groups[key]) + 1):
            labelings *= factor
            if labelings > _MAX_LABELINGS:
                raise ValueError('mesh canonicalization exceeds the 100000 labeling limit')
    best = None
    for ordering in itertools.product(*(itertools.permutations(groups[p]) for p in ordered)):
        old_indices = list(itertools.chain.from_iterable(ordering))
        remap = {old: new for new, old in enumerate(old_indices)}
        canonical_faces = []
        for face in faces:
            a, b, c = (remap[i] for i in face)
            canonical_faces.append(min((a, b, c), (b, c, a), (c, a, b)))
        candidate = tuple(sorted(canonical_faces))
        if best is None or candidate < best:
            best = candidate
    canonical_points = [key[0] for key in ordered for _ in groups[key]]
    exact_points = [[(v.numerator, v.denominator) for v in p] for p in canonical_points]
    payload = json.dumps([exact_points, best], separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('ascii')).hexdigest(), dimensions


def geometry_signature(vertices, triangles):
    """Hash translated, reindexed geometry while preserving winding and topology."""
    return _canonical_mesh(vertices, triangles)[0]


def inventory(parts):
    """Group records with name, material, vertices and triangles into JSON rows.

    Names and materials are strings, coordinates and resulting bounding box
    dimensions are in millimetres. Rows and names are sorted for repeatability.
    """
    groups = {}
    for part in parts:
        name, material = part['name'], part['material']
        if not isinstance(name, str) or not isinstance(material, str):
            raise ValueError('name and material must be strings')
        signature, dimensions = _canonical_mesh(part['vertices'], part['triangles'])
        key = (signature, material)
        if key not in groups:
            groups[key] = {'material': material, 'bbox_mm': dimensions, 'instance_names': []}
        groups[key]['instance_names'].append(name)
    rows = []
    for row in groups.values():
        row['instance_names'].sort()
        row['quantity'] = len(row['instance_names'])
        row['part_name'] = row['instance_names'][0]
        rows.append(row)
    return sorted(rows, key=lambda row: (row['part_name'], row['material'], row['bbox_mm'],
                                        row['instance_names']))


_FIELDS = ('part_name', 'material', 'quantity', 'bbox_mm', 'instance_names')


def to_csv(rows):
    """Render rows as CSV, encoding list-valued fields as JSON arrays."""
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=_FIELDS, lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(row[key], ensure_ascii=False) if isinstance(row[key], list)
                         else row[key] for key in _FIELDS})
    return output.getvalue()


def _markdown(value):
    text = html.escape(str(value), quote=False).replace('\\', '\\\\').replace('|', r'\|')
    for char in '`*_[]':
        text = text.replace(char, '\\' + char)
    return text.replace('\r\n', '\n').replace('\r', '\n').replace('\n', '<br>')


def to_markdown(rows):
    """Render a Markdown table, escaping labels and retaining instance names."""
    lines = ['| Part name | Material | Quantity | Bounding dimensions (mm) | Instance names |',
             '| --- | --- | ---: | --- | --- |']
    for row in rows:
        names = '<br>'.join(_markdown(name) for name in row['instance_names'])
        dimensions = ' × '.join(str(value) for value in row['bbox_mm'])
        lines.append('| ' + ' | '.join((_markdown(row['part_name']), _markdown(row['material']),
                                        str(row['quantity']), dimensions, names)) + ' |')
    return '\n'.join(lines) + '\n'
