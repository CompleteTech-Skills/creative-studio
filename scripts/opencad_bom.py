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


def _mass_measure(part):
    """Measure one mesh in a translated local frame; return volume and centroid.

    The manifold API is defined in metres. Subtracting the first vertex before
    conversion keeps the geometry near the origin, while the anchor is retained
    for the reported world-space centroid.
    """
    import numpy as np
    from rig_models import Mesh
    from opencad_manifold import solid_measure_report

    source = np.asarray(part['vertices'], dtype=float)
    triangles = np.asarray(part['triangles'], dtype=np.int64)
    if source.ndim != 2 or source.shape[1:] != (3,) or len(source) == 0:
        raise ValueError('vertices must contain finite three-dimensional coordinates')
    if not np.isfinite(source).all():
        raise ValueError('vertices must contain finite three-dimensional coordinates')
    anchor_mm = source[0].copy()
    # Convert both the mesh and offset to metres before taking local moments.
    anchor_m = anchor_mm * 0.001
    local_m = (source - anchor_mm) * 0.001
    report = solid_measure_report(Mesh(str(part['name']), local_m, triangles))
    components = report['components']
    if len(components) != 1:
        return None, None, 'ambiguous solid: expected one connected shell'
    component = components[0]
    reasons = component['unavailable_reasons']
    if reasons:
        if any('winding' in reason for reason in reasons):
            return None, None, 'inconsistent winding'
        if any('boundary' in reason for reason in reasons):
            return None, None, 'open solid'
        return None, None, 'ambiguous or invalid solid: ' + '; '.join(reasons)
    volume = component['signed_volume_m3']
    if volume is None or volume <= 0:
        return None, None, 'ambiguous solid: volume must be positive'
    # Tetrahedral first moments are accumulated relative to a nearby origin.
    # fsum limits cancellation error for meshes with many faces.
    local_moments = [[], [], []]
    signed = []
    for ia, ib, ic in triangles:
        a, b, c = local_m[ia], local_m[ib], local_m[ic]
        v = float(np.dot(a, np.cross(b, c))) / 6.0
        signed.append(v)
        for axis in range(3):
            local_moments[axis].append(v * (a[axis] + b[axis] + c[axis]) / 4.0)
    signed_volume = math.fsum(signed)
    if not math.isfinite(signed_volume) or signed_volume <= 0:
        return None, None, 'ambiguous solid: unstable signed volume'
    center_local = [math.fsum(axis) / signed_volume for axis in local_moments]
    center_m = [float(anchor_m[i] + center_local[i]) for i in range(3)]
    return volume, center_m, None


def _validate_densities(densities):
    if not isinstance(densities, dict):
        raise ValueError('densities must map material names to kg/m^3 values')
    checked = {}
    for material, density in densities.items():
        if not isinstance(material, str):
            raise ValueError('density material names must be strings')
        if (isinstance(density, bool) or not isinstance(density, numbers.Real)
                or not math.isfinite(density) or density <= 0):
            raise ValueError('densities must be finite positive kg/m^3 values')
        checked[material] = float(density)
    return checked


def inventory(parts, densities=None):
    """Group records with name, material, vertices and triangles into JSON rows.

    Names and materials are strings, coordinates and resulting bounding box
    dimensions are in millimetres. Rows and names are sorted for repeatability.
    """
    if densities is not None:
        densities = _validate_densities(densities)
    groups = {}
    for part in parts:
        name, material = part['name'], part['material']
        if not isinstance(name, str) or not isinstance(material, str):
            raise ValueError('name and material must be strings')
        signature, dimensions = _canonical_mesh(part['vertices'], part['triangles'])
        measured = _mass_measure(part) if densities is not None else None
        key = (signature, material)
        if key not in groups:
            groups[key] = {'material': material, 'bbox_mm': dimensions, 'instance_names': []}
            if densities is not None:
                groups[key]['_measurements'] = []
        groups[key]['instance_names'].append(name)
        if densities is not None:
            groups[key]['_measurements'].append((name, measured))
    rows = []
    for row in groups.values():
        row['instance_names'].sort()
        row['quantity'] = len(row['instance_names'])
        row['part_name'] = row['instance_names'][0]
        if densities is not None:
            measurements = sorted(row.pop('_measurements'))
            density = densities.get(row['material'])
            valid = [measurement for _, measurement in measurements if measurement[2] is None]
            row['density_kg_m3'] = density
            row['instance_properties'] = [
                {'instance_name': name,
                 'volume_cm3': volume * 1_000_000 if reason is None else None,
                 'mass_g': volume * density * 1_000 if reason is None and density is not None else None,
                 'center_of_mass_mm': [coordinate * 1000 for coordinate in center]
                 if reason is None else None,
                 'status': ('ok' if reason is None and density is not None else
                            'missing density' if reason is None else reason)}
                for name, (volume, center, reason) in measurements]
            row['volume_cm3'] = (math.fsum(item[0] for item in valid) * 1_000_000
                                 if len(valid) == len(measurements) else None)
            row['mass_g'] = (row['volume_cm3'] * density / 1000 if row['volume_cm3'] is not None
                             and density is not None else None)
            row['status'] = ('ok' if density is not None and len(valid) == len(measurements)
                             else 'missing density' if density is None
                             else 'incomplete: ' + '; '.join(sorted(
                                 {measurement[2] for _, measurement in measurements if measurement[2]})))
        rows.append(row)
    return sorted(rows, key=lambda row: (row['part_name'], row['material'], row['bbox_mm'],
                                        row['instance_names']))


def inventory_report(parts, densities=None):
    """Return BOM rows and safe assembly totals; density values use kg/m³.

    Volume is cubic centimetres, mass is grams, and assembly center of mass is
    millimetres in the input assembly coordinate frame. Totals and center are
    unavailable when any part has invalid geometry or lacks a density.
    """
    rows = inventory(parts, densities)
    if densities is None:
        return {'parts': rows, 'assembly': None}
    ok = all(row['status'] == 'ok' for row in rows)
    if not ok:
        return {'parts': rows, 'assembly': {'status': 'incomplete', 'mass_g': None,
                                            'center_of_mass_mm': None}}
    mass = math.fsum(row['mass_g'] for row in rows)
    if mass == 0:
        center = None
    else:
        moment = [math.fsum(prop['mass_g'] * prop['center_of_mass_mm'][axis]
                            for row in rows for prop in row['instance_properties'])
                  for axis in range(3)]
        center = [value / mass for value in moment]
    return {'parts': rows, 'assembly': {'status': 'ok', 'mass_g': mass,
                                        'center_of_mass_mm': center}}


_FIELDS = ('part_name', 'material', 'quantity', 'bbox_mm', 'instance_names')


def _report_parts(value):
    return value['parts'] if isinstance(value, dict) else value


def to_json(value):
    """Serialize a BOM row list or inventory_report result as strict JSON."""
    if isinstance(value, dict):
        payload = value
    else:
        payload = {'parts': value}
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + '\n'


def to_csv(value):
    """Render rows as CSV, encoding list-valued fields as JSON arrays."""
    rows = _report_parts(value)
    fields = list(_FIELDS)
    if rows and 'volume_cm3' in rows[0]:
        fields.extend(('density_kg_m3', 'volume_cm3', 'mass_g', 'status', 'instance_properties'))
        if isinstance(value, dict) and value.get('assembly') is not None:
            fields.extend(('assembly_status', 'assembly_mass_g', 'assembly_center_of_mass_mm'))
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        record = {key: json.dumps(row[key], ensure_ascii=False, allow_nan=False)
                  if isinstance(row.get(key), (list, dict)) else row.get(key)
                  for key in fields if key in row}
        if isinstance(value, dict) and value.get('assembly') is not None:
            assembly = value['assembly']
            record.update(assembly_status=assembly['status'], assembly_mass_g=assembly['mass_g'],
                          assembly_center_of_mass_mm=json.dumps(assembly['center_of_mass_mm'],
                                                               allow_nan=False))
        writer.writerow(record)
    return output.getvalue()


def _markdown(value):
    text = html.escape(str(value), quote=False).replace('\\', '\\\\').replace('|', r'\|')
    for char in '`*_[]~':
        text = text.replace(char, '\\' + char)
    return text.replace('\r\n', '\n').replace('\r', '\n').replace('\n', '<br>')


def to_markdown(value):
    """Render a Markdown table, escaping labels and retaining instance names."""
    rows = _report_parts(value)
    enriched = bool(rows and 'volume_cm3' in rows[0])
    headers = ['Part name', 'Material', 'Quantity', 'Bounding dimensions (mm)', 'Instance names']
    if enriched:
        headers.extend(['Volume (cm³)', 'Mass (g)', 'Status'])
    separators = ['---:'] * len(headers)
    separators[0] = separators[1] = separators[3] = separators[4] = '---'
    if enriched:
        separators[-1] = '---'
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(separators) + ' |']
    for row in rows:
        names = '<br>'.join(_markdown(name) for name in row['instance_names'])
        dimensions = ' × '.join(str(value) for value in row['bbox_mm'])
        cells = [_markdown(row['part_name']), _markdown(row['material']), str(row['quantity']),
                 dimensions, names]
        if enriched:
            cells.extend(('unavailable' if row['volume_cm3'] is None else str(row['volume_cm3']),
                          'unavailable' if row['mass_g'] is None else str(row['mass_g']),
                          _markdown(row['status'])))
        lines.append('| ' + ' | '.join(cells) + ' |')
    if isinstance(value, dict) and value.get('assembly') is not None:
        assembly = value['assembly']
        lines.append('')
        lines.append('Assembly mass (g): ' + ('unavailable' if assembly['mass_g'] is None
                                                else str(assembly['mass_g'])))
        center = assembly['center_of_mass_mm']
        lines.append('Assembly center of mass (mm): ' +
                     ('unavailable' if center is None else ', '.join(map(str, center))))
    return '\n'.join(lines) + '\n'
