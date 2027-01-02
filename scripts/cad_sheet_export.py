"""Export kerf-compensated nested sheet layouts to SVG, ASCII DXF and JSON."""
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import atomic_publish
from cad_cam_contracts import validate_spec
from cad_sheet_nest import _area, _geometry_float, _prepare, nest_kerf
from rig_errors import RigError, RoundedJsonInteger, finite_json

MAX_PARTS_BYTES = 4 * 1024 * 1024
MAX_PARTS = 256
MAX_VERTICES = 256
MAX_ROTATIONS = 32
DXF_APP_NAME = 'HATCH_CAM'
UTILIZATION_DEFINITION = (
    'nominal_solid_area_mm2 (sum of outer ring areas minus interior hole areas) '
    'divided by total_sheet_area_mm2 (sheets_used * width_mm * height_mm), '
    'expressed as a percentage; kerf allowance and edge margins are not deducted '
    'from sheet area or added to part area.'
)


def _fmt(value):
    return format(value, '.17g')


def _is_real_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, (bool, RoundedJsonInteger)):
        return False
    try:
        converted = float(value)
    except OverflowError:
        return False
    # Preserve the nesting engine's exact integer check before normalizing the ring.
    return math.isfinite(converted) and converted == value


def _spec_float(value, field):
    if isinstance(value, bool):
        raise RigError('CAD_CAM_SCHEMA', f'{field} must be a number.', asset=field)
    converted = float(value)
    if not math.isfinite(converted):
        raise RigError('CAD_CAM_SCHEMA', f'{field} is not representable as a finite float.', asset=field)
    if isinstance(value, Decimal) and value > 0 and converted == 0.0:
        raise RigError('CAD_CAM_SCHEMA', f'{field} underflows float range.', asset=field)
    return converted


def expand_rotations(spec):
    """Expand explicit rotations_deg or a bounded rotation_step_deg to floats."""
    if 'rotations_deg' in spec:
        return [_spec_float(value, f'/rotations_deg/{idx}')
                for idx, value in enumerate(spec['rotations_deg'])]
    step = spec['rotation_step_deg']
    step_dec = step if isinstance(step, Decimal) else Decimal(str(step))
    if not step_dec.is_finite() or step_dec <= 0 or step_dec > 360:
        raise RigError('CAD_CAM_ROTATIONS', 'rotation_step_deg must be in (0, 360].',
                       asset='/rotation_step_deg')
    # Check the limit before building a potentially enormous denominator.
    minimum_step = Decimal(360) / MAX_ROTATIONS
    if step_dec < minimum_step:
        raise RigError(
            'CAD_CAM_ROTATIONS',
            f'rotation_step_deg produces more than {MAX_ROTATIONS} angles.',
            asset='/rotation_step_deg',
            expected=f'>= {minimum_step} degrees',
            observed=str(step_dec),
        )
    step_frac = Fraction(step_dec)
    count = math.ceil(Fraction(360) / step_frac)
    return [float(step_frac * index) for index in range(count)]


def _validate_ring(points, label):
    if not isinstance(points, list) or not 3 <= len(points) <= MAX_VERTICES:
        raise RigError('CAD_CAM_PARTS', f'{label} must be an array of 3 to {MAX_VERTICES} [x, y] pairs.',
                       asset=label)
    ring = []
    for idx, pair in enumerate(points):
        if (not isinstance(pair, list) or len(pair) != 2 or
                not _is_real_number(pair[0]) or not _is_real_number(pair[1])):
            raise RigError('CAD_CAM_PARTS', f'{label}[{idx}] must be a pair of finite numbers '
                           'representable without integer rounding.',
                           asset=f'{label}/{idx}')
        ring.append((float(pair[0]), float(pair[1])))
    return ring


def validate_parts(doc):
    """Validate a local sheet-nest-parts document and return normalized parts."""
    finite_json(doc)
    if not isinstance(doc, dict):
        raise RigError('CAD_CAM_PARTS', 'Parts document must be a JSON object.')
    allowed_top = {'schema_version', 'kind', 'units', 'parts'}
    extra = set(doc) - allowed_top
    if extra:
        raise RigError('CAD_CAM_PARTS', f'Unexpected fields in parts document: {sorted(extra)}.')
    missing = allowed_top - set(doc)
    if missing:
        raise RigError('CAD_CAM_PARTS', f'Missing fields in parts document: {sorted(missing)}.')
    version = doc['schema_version']
    if isinstance(version, bool) or isinstance(version, RoundedJsonInteger) or version != 1:
        raise RigError('CAD_CAM_PARTS', 'schema_version must be integer 1.', asset='/schema_version')
    if doc['kind'] != 'sheet-nest-parts':
        raise RigError('CAD_CAM_PARTS', 'kind must be "sheet-nest-parts".', asset='/kind')
    if doc['units'] != 'mm':
        raise RigError('CAD_CAM_PARTS', 'units must be "mm".', asset='/units')
    raw_parts = doc['parts']
    if not isinstance(raw_parts, list) or not 1 <= len(raw_parts) <= MAX_PARTS:
        raise RigError('CAD_CAM_PARTS', f'parts must contain 1 to {MAX_PARTS} entries.', asset='/parts')

    seen_ids = set()
    normalized = []
    for index, part in enumerate(raw_parts):
        prefix = f'/parts/{index}'
        if not isinstance(part, dict):
            raise RigError('CAD_CAM_PARTS', 'Each part must be an object.', asset=prefix)
        allowed_part = {'id', 'outer', 'holes'}
        extra_part = set(part) - allowed_part
        if extra_part:
            raise RigError('CAD_CAM_PARTS', f'Unexpected part fields: {sorted(extra_part)}.', asset=prefix)
        if 'id' not in part or 'outer' not in part:
            raise RigError('CAD_CAM_PARTS', 'Each part requires id and outer.', asset=prefix)
        ident = part['id']
        if not isinstance(ident, str) or not ident:
            raise RigError('CAD_CAM_PARTS', 'Part id must be a nonempty string.', asset=f'{prefix}/id')
        # SVG data-part-id must preserve the exact ID as XML 1.0 text.
        if not all(c in '\t\n\r' or '\x20' <= c <= '\ud7ff' or
                   '\ue000' <= c <= '\ufffd' or '\U00010000' <= c <= '\U0010ffff'
                   for c in ident):
            raise RigError('CAD_CAM_PARTS', 'Part id contains a character forbidden in XML 1.0.',
                           asset=f'{prefix}/id')
        if ident in seen_ids:
            raise RigError('CAD_CAM_PARTS', f'Duplicate part id: {ident}.', asset=f'{prefix}/id')
        if len(_dxf_part_id_field(ident)) > 255:
            raise RigError('CAD_CAM_PARTS', 'Part id exceeds the 255-byte DXF XDATA string limit.',
                           asset=f'{prefix}/id')
        seen_ids.add(ident)
        outer = _validate_ring(part['outer'], f'{prefix}/outer')
        raw_holes = part.get('holes', [])
        if not isinstance(raw_holes, list):
            raise RigError('CAD_CAM_PARTS', 'holes must be an array of rings.', asset=f'{prefix}/holes')
        holes = [_validate_ring(hole, f'{prefix}/holes/{h_idx}')
                 for h_idx, hole in enumerate(raw_holes)]
        normalized.append({'id': ident, 'outer': outer, 'holes': holes})
    return normalized


def _nominal_solid_area(parts):
    total = Fraction()
    for part in parts:
        total += _area(_prepare(part['outer']))
        for hole in part['holes']:
            total -= _area(_prepare(hole))
    return total


def _svg_path_d(ring):
    commands = [f'M {_fmt(ring[0][0])} {_fmt(ring[0][1])}']
    commands.extend(f'L {_fmt(x)} {_fmt(y)}' for x, y in ring[1:])
    commands.append('Z')
    return ' '.join(commands)


def render_svg(sheet_index, width_mm, height_mm, placements):
    """Render one nested sheet as an SVG document in millimetres."""
    root = ET.Element('svg', {
        'xmlns': 'http://www.w3.org/2000/svg',
        'width': f'{_fmt(width_mm)}mm',
        'height': f'{_fmt(height_mm)}mm',
        'viewBox': f'0 0 {_fmt(width_mm)} {_fmt(height_mm)}',
        'data-sheet': str(sheet_index),
        'data-units': 'mm',
    })
    bounds_group = ET.SubElement(root, 'g', {'id': 'sheet-bounds'})
    ET.SubElement(bounds_group, 'rect', {
        'x': '0', 'y': '0',
        'width': _fmt(width_mm), 'height': _fmt(height_mm),
        'fill': 'none', 'stroke': '#888888', 'stroke-width': '0.2',
        'data-role': 'sheet',
    })
    for placement in placements:
        group = ET.SubElement(root, 'g', {
            'data-part-id': placement['id'],
            'data-sheet': str(sheet_index),
            'data-rotation-deg': _fmt(placement['rotation']),
        })
        ET.SubElement(group, 'path', {
            'd': _svg_path_d(placement['polygon']),
            'data-part-id': placement['id'],
            'data-cut-role': 'outer',
            'fill': 'none', 'stroke': '#000000', 'stroke-width': '0.2',
        })
        for hole_idx, hole in enumerate(placement['holes']):
            ET.SubElement(group, 'path', {
                'd': _svg_path_d(hole),
                'data-part-id': placement['id'],
                'data-cut-role': 'hole',
                'data-hole-index': str(hole_idx),
                'fill': 'none', 'stroke': '#cc0000', 'stroke-width': '0.2',
            })
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding='unicode') + '\n'


def _dxf_part_id_field(ident):
    if ident.isascii() and all(ord(ch) >= 32 and ord(ch) != 127 for ch in ident):
        return f'part_id={ident}'
    return 'part_id_json=' + json.dumps(ident, ensure_ascii=True)


def _append_dxf_ring(pairs, layer, ring, meta_strings):
    pairs.extend([
        (0, 'LWPOLYLINE'),
        (100, 'AcDbEntity'), (8, layer),
        (100, 'AcDbPolyline'), (90, str(len(ring))), (70, '1'),
    ])
    for x, y in ring:
        pairs.extend([(10, _fmt(x)), (20, _fmt(y))])
    pairs.append((1001, DXF_APP_NAME))
    for text in meta_strings:
        pairs.append((1000, text))


def render_dxf(placements):
    """Render one nested sheet as strict ASCII DXF (AC1015, millimetres)."""
    pairs = [
        (0, 'SECTION'), (2, 'HEADER'),
        (9, '$ACADVER'), (1, 'AC1015'),
        (9, '$INSUNITS'), (70, '4'),
        (0, 'ENDSEC'),
        (0, 'SECTION'), (2, 'TABLES'),
        (0, 'TABLE'), (2, 'APPID'), (70, '1'),
        (0, 'APPID'), (2, DXF_APP_NAME), (70, '0'),
        (0, 'ENDTAB'),
        (0, 'ENDSEC'),
        (0, 'SECTION'), (2, 'ENTITIES'),
    ]
    for placement in placements:
        id_field = _dxf_part_id_field(placement['id'])
        _append_dxf_ring(pairs, 'OUTER', placement['polygon'], [id_field, 'role=outer'])
        for hole_idx, hole in enumerate(placement['holes']):
            _append_dxf_ring(pairs, 'INNER', hole, [
                id_field, 'role=hole', f'hole_index={hole_idx}',
            ])
    pairs.extend([(0, 'ENDSEC'), (0, 'EOF')])
    text = ''.join(f'{code}\n{value}\n' for code, value in pairs)
    return text.encode('ascii')


def _publish_files(destination, files):
    destination = Path(destination)
    if destination.name in ('', '.', '..') or '\0' in str(destination):
        raise RigError('CAD_CAM_OUTPUT', 'Destination must name a new output folder.')
    os.fsencode(destination)
    if not destination.parent.is_dir():
        raise RigError('CAD_CAM_OUTPUT', 'Destination parent directory does not exist.')
    if os.path.lexists(destination):
        raise RigError('CAD_CAM_EXISTS', 'Destination already exists; choose a new folder.',
                       asset=str(destination))

    if atomic_publish.windows_private_stage_supported():
        with atomic_publish.windows_private_stage(destination.parent, prefix='.cad-sheet-') as stage:
            for name, data in files.items():
                with (stage.path / name).open('xb') as stream:
                    stream.write(data)
            stage.publish_to(destination)
        return

    with atomic_publish.pinned_directory_fd(destination.parent) as parent:
        with atomic_publish.private_stage_fd(parent, prefix='.cad-sheet-') as stage:
            os.mkdir('set', dir_fd=stage)

            def opener(path, flags):
                return os.open(path, flags, dir_fd=stage)

            for name, data in files.items():
                with open('set/' + name, 'xb', opener=opener) as stream:
                    stream.write(data)
            atomic_publish.rename_no_replace_at(stage, 'set', parent, destination.name)


def build_nested_sheet_bundle(parts_doc, spec):
    """Validate inputs, run kerf-aware nesting, and return (report, files)."""
    validate_spec(spec)
    if spec['kind'] != 'sheet-nest-spec':
        raise RigError('CAD_CAM_KIND', 'Expected a sheet-nest-spec document.')
    parts = validate_parts(parts_doc)
    rotations = expand_rotations(spec)
    width_mm = _spec_float(spec['width_mm'], '/width_mm')
    height_mm = _spec_float(spec['height_mm'], '/height_mm')
    kerf_mm = _spec_float(spec['kerf_mm'], '/kerf_mm')
    margin_mm = _spec_float(spec['edge_margin_mm'], '/edge_margin_mm')

    try:
        result = nest_kerf(
            parts, width_mm, height_mm,
            kerf=kerf_mm, rotations=rotations, margin=margin_mm,
        )
        nominal_solid_area = _nominal_solid_area(parts)
    except ValueError as exc:
        raise RigError('CAD_CAM_NEST', str(exc)) from exc

    sheets_used = result['sheets_used']
    pad_width = max(2, len(str(sheets_used)))
    by_sheet = {idx: [] for idx in range(sheets_used)}
    for placement in result['placements']:
        by_sheet[placement['sheet']].append(placement)

    files = {}
    sheet_entries = []
    for sheet_idx in range(sheets_used):
        sheet_placements = by_sheet[sheet_idx]
        stem = f'sheet-{sheet_idx + 1:0{pad_width}d}'
        svg_name = f'{stem}.svg'
        dxf_name = f'{stem}.dxf'
        files[svg_name] = render_svg(sheet_idx, width_mm, height_mm, sheet_placements).encode('utf-8')
        files[dxf_name] = render_dxf(sheet_placements)
        sheet_entries.append({
            'sheet': sheet_idx,
            'svg': svg_name,
            'dxf': dxf_name,
            'part_ids': [p['id'] for p in sheet_placements],
        })

    sheet_area = Fraction(_geometry_float(width_mm)) * Fraction(_geometry_float(height_mm))
    total_sheet_area = sheet_area * sheets_used
    report = {
        'schema_version': 1,
        'kind': 'sheet-nest-report',
        'units': 'mm',
        'sheet': {
            'width_mm': width_mm,
            'height_mm': height_mm,
            'kerf_mm': kerf_mm,
            'edge_margin_mm': margin_mm,
            'area_mm2': float(sheet_area),
        },
        'rotations_deg': rotations,
        'sheets_used': sheets_used,
        'total_sheet_area_mm2': float(total_sheet_area),
        'nominal_solid_area_mm2': float(nominal_solid_area),
        'material_utilization_pct': result['material_utilization_pct'],
        'utilization_definition': UTILIZATION_DEFINITION,
        'sheets': sheet_entries,
        'placements': [
            {
                'id': p['id'],
                'sheet': p['sheet'],
                'rotation_deg': p['rotation'],
                'translation_mm': [p['translation'][0], p['translation'][1]],
                'outer': [[x, y] for x, y in p['polygon']],
                'holes': [[[x, y] for x, y in hole] for hole in p['holes']],
            }
            for p in result['placements']
        ],
    }
    report_bytes = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode('utf-8')
    files['report.json'] = report_bytes
    return report, files


def export_nested_sheets(parts_doc, spec, destination):
    """Build and exclusively publish nested SVG/DXF/JSON outputs."""
    report, files = build_nested_sheet_bundle(parts_doc, spec)
    try:
        _publish_files(destination, files)
    except FileExistsError as exc:
        raise RigError('CAD_CAM_EXISTS', 'Destination already exists; choose a new folder.',
                       asset=str(destination)) from exc
    return report
