"""Tests for kerf-compensated sheet nesting SVG/DXF export and CLI."""
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'scripts' / 'cad_cam.py'
sys.path.insert(0, str(ROOT / 'scripts'))


def rect(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def parse_svg_paths(svg_path):
    """Parse SVG <path> cut contours with part associations and closedness."""
    root = ET.fromstring(svg_path.read_text(encoding='utf-8'))
    ns = {'svg': 'http://www.w3.org/2000/svg'}
    paths = []
    for elem in root.findall('.//svg:path', ns):
        d = elem.attrib['d'].strip()
        assert d.endswith('Z'), f'SVG path is not closed: {d}'
        tokens = re.findall(r'[MLZ]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?', d)
        points = []
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok in ('M', 'L'):
                points.append((float(tokens[i + 1]), float(tokens[i + 2])))
                i += 3
            elif tok == 'Z':
                i += 1
            else:
                raise AssertionError(f'Unexpected SVG path token: {tok}')
        paths.append({
            'part_id': elem.attrib.get('data-part-id'),
            'role': elem.attrib.get('data-cut-role'),
            'hole_index': (int(elem.attrib['data-hole-index'])
                           if 'data-hole-index' in elem.attrib else None),
            'points': points,
            'closed': d.endswith('Z'),
        })
    return root, paths


def parse_dxf_polylines(dxf_path):
    """Parse ASCII DXF header units and closed LWPOLYLINE entities with XDATA."""
    raw = dxf_path.read_bytes()
    raw.decode('ascii')  # Must be strict ASCII.
    lines = raw.decode('ascii').splitlines()
    assert len(lines) % 2 == 0, 'DXF must contain code/value line pairs'
    pairs = [(int(lines[i].strip()), lines[i + 1]) for i in range(0, len(lines), 2)]

    units = None
    acadver = None
    for idx, (code, val) in enumerate(pairs):
        if code == 9 and val == '$INSUNITS':
            units = int(pairs[idx + 1][1])
        elif code == 9 and val == '$ACADVER':
            acadver = pairs[idx + 1][1]

    entities = []
    in_entities = False
    i = 0
    while i < len(pairs):
        code, val = pairs[i]
        if code == 0 and val == 'SECTION' and i + 1 < len(pairs) and pairs[i + 1] == (2, 'ENTITIES'):
            in_entities = True
            i += 2
            continue
        if in_entities and code == 0 and val == 'ENDSEC':
            break
        if in_entities and code == 0 and val == 'LWPOLYLINE':
            i += 1
            entity = {'layer': None, 'flags': None, 'count': None,
                      'points': [], 'xdata': []}
            cur_x = None
            in_xdata = False
            while i < len(pairs) and pairs[i][0] != 0:
                c, v = pairs[i]
                if c == 8:
                    entity['layer'] = v
                elif c == 70:
                    entity['flags'] = int(v)
                elif c == 90:
                    entity['count'] = int(v)
                elif c == 10:
                    cur_x = float(v)
                elif c == 20:
                    assert cur_x is not None
                    entity['points'].append((cur_x, float(v)))
                    cur_x = None
                elif c == 1001:
                    in_xdata = True
                    entity['xdata'].append(('app', v))
                elif c == 1000 and in_xdata:
                    entity['xdata'].append(('str', v))
                i += 1
            assert entity['count'] == len(entity['points'])
            entities.append(entity)
            continue
        i += 1
    return {'acadver': acadver, 'insunits': units, 'polylines': entities}


def xdata_meta(entity):
    meta = {}
    for kind, val in entity['xdata']:
        if kind == 'str' and '=' in val:
            key, rest = val.split('=', 1)
            meta[key] = rest
    return meta


def ring_area(ring):
    total = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        total += x1 * y2 - x2 * y1
    return abs(total) * 0.5


class CadSheetExportTests(unittest.TestCase):
    def _run_nest(self, parts_doc, spec_doc, destination):
        return self._run_nest_json(json.dumps(parts_doc), json.dumps(spec_doc), destination)

    def _run_nest_json(self, parts_json, spec_json, destination):
        with tempfile.TemporaryDirectory() as tmp:
            parts_path = Path(tmp) / 'parts.json'
            spec_path = Path(tmp) / 'spec.json'
            parts_path.write_text(parts_json, encoding='utf-8')
            spec_path.write_text(spec_json, encoding='utf-8')
            proc = subprocess.run(
                [sys.executable, str(CLI), 'nest',
                 '--parts', str(parts_path),
                 '--spec', str(spec_path),
                 '--destination', str(destination)],
                capture_output=True, text=True)
        return proc

    def _assert_points_close(self, actual, expected, tol=1e-9):
        self.assertEqual(len(actual), len(expected))
        for (ax, ay), (ex, ey) in zip(actual, expected):
            self.assertTrue(math.isclose(ax, ex, rel_tol=0, abs_tol=tol),
                            f'{ax} != {ex}')
            self.assertTrue(math.isclose(ay, ey, rel_tol=0, abs_tol=tol),
                            f'{ay} != {ey}')

    def test_single_sheet_with_hole_roundtrip_svg_dxf_and_report(self):
        parts = {
            'schema_version': 1,
            'kind': 'sheet-nest-parts',
            'units': 'mm',
            'parts': [
                {
                    'id': 'plate-a',
                    'outer': rect(0, 0, 40, 30),
                    'holes': [rect(10, 10, 12, 8)],
                },
                {
                    'id': 'tab-b',
                    'outer': rect(0, 0, 20, 15),
                    'holes': [],
                },
            ],
        }
        spec = {
            'schema_version': 1,
            'kind': 'sheet-nest-spec',
            'width_mm': 100,
            'height_mm': 60,
            'kerf_mm': 0.4,
            'edge_margin_mm': 5,
            'rotations_deg': [0, 90],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'nested'
            proc = self._run_nest(parts, spec, out)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            cli_result = json.loads(proc.stdout)
            report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(cli_result, report)
            self.assertEqual(report['sheets_used'], 1)
            self.assertEqual(report['kind'], 'sheet-nest-report')
            self.assertEqual(report['units'], 'mm')
            self.assertIn('utilization_definition', report)

            nominal_solid = (40 * 30 - 12 * 8) + (20 * 15)
            expected_pct = nominal_solid / (100 * 60) * 100
            self.assertAlmostEqual(report['nominal_solid_area_mm2'], nominal_solid, places=9)
            self.assertAlmostEqual(report['total_sheet_area_mm2'], 6000.0, places=9)
            self.assertAlmostEqual(report['material_utilization_pct'], expected_pct, places=9)

            svg_root, svg_paths = parse_svg_paths(out / 'sheet-01.svg')
            self.assertEqual(svg_root.attrib['width'], '100mm')
            self.assertEqual(svg_root.attrib['height'], '60mm')
            self.assertEqual(svg_root.attrib['viewBox'], '0 0 100 60')

            dxf = parse_dxf_polylines(out / 'sheet-01.dxf')
            self.assertEqual(dxf['acadver'], 'AC1015')
            self.assertEqual(dxf['insunits'], 4)

            # Two outers + one hole = 3 closed paths in both SVG and DXF.
            self.assertEqual(len(svg_paths), 3)
            self.assertEqual(len(dxf['polylines']), 3)

            placements_by_id = {p['id']: p for p in report['placements']}
            self.assertEqual(set(placements_by_id), {'plate-a', 'tab-b'})

            # Verify margin respected and kerf applied to outer & hole.
            for p in report['placements']:
                for x, y in p['outer']:
                    self.assertGreaterEqual(x, 5.0 - 1e-12)
                    self.assertGreaterEqual(y, 5.0 - 1e-12)
                    self.assertLessEqual(x, 95.0 + 1e-12)
                    self.assertLessEqual(y, 55.0 + 1e-12)

            plate = placements_by_id['plate-a']
            self.assertAlmostEqual(ring_area(plate['outer']), 40.4 * 30.4, places=9)
            self.assertAlmostEqual(ring_area(plate['holes'][0]), 11.6 * 7.6, places=9)

            # Match every SVG path against report placement coordinates.
            for sp in svg_paths:
                self.assertTrue(sp['closed'])
                pl = placements_by_id[sp['part_id']]
                if sp['role'] == 'outer':
                    self._assert_points_close(sp['points'], pl['outer'])
                else:
                    self.assertEqual(sp['role'], 'hole')
                    self._assert_points_close(sp['points'], pl['holes'][sp['hole_index']])

            # Match every DXF polyline against report placement coordinates.
            for poly in dxf['polylines']:
                self.assertEqual(poly['flags'], 1)
                meta = xdata_meta(poly)
                pl = placements_by_id[meta['part_id']]
                if meta['role'] == 'outer':
                    self.assertEqual(poly['layer'], 'OUTER')
                    self._assert_points_close(poly['points'], pl['outer'])
                else:
                    self.assertEqual(meta['role'], 'hole')
                    self.assertEqual(poly['layer'], 'INNER')
                    self._assert_points_close(poly['points'], pl['holes'][int(meta['hole_index'])])

    def test_multi_sheet_and_deterministic_repeated_outputs(self):
        parts = {
            'schema_version': 1,
            'kind': 'sheet-nest-parts',
            'units': 'mm',
            'parts': [
                {'id': 'panel-1', 'outer': rect(0, 0, 50, 40), 'holes': [rect(10, 10, 10, 10)]},
                {'id': 'panel-2', 'outer': rect(0, 0, 50, 40), 'holes': []},
                {'id': 'panel-3', 'outer': rect(0, 0, 30, 20), 'holes': []},
            ],
        }
        spec = {
            'schema_version': 1,
            'kind': 'sheet-nest-spec',
            'width_mm': 65,
            'height_mm': 55,
            'kerf_mm': 0.5,
            'edge_margin_mm': 2,
            'rotations_deg': [0, 90, 180, 270],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_a = Path(tmp) / 'run-a'
            out_b = Path(tmp) / 'run-b'
            proc_a = self._run_nest(parts, spec, out_a)
            proc_b = self._run_nest(parts, spec, out_b)
            self.assertEqual(proc_a.returncode, 0, proc_a.stderr)
            self.assertEqual(proc_b.returncode, 0, proc_b.stderr)

            files_a = sorted(p.name for p in out_a.iterdir())
            files_b = sorted(p.name for p in out_b.iterdir())
            self.assertEqual(files_a, files_b)

            for name in files_a:
                self.assertEqual((out_a / name).read_bytes(), (out_b / name).read_bytes(),
                                 f'Non-deterministic output in {name}')

            report = json.loads((out_a / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['sheets_used'], 3)
            self.assertEqual(files_a, [
                'report.json',
                'sheet-01.dxf', 'sheet-01.svg',
                'sheet-02.dxf', 'sheet-02.svg',
                'sheet-03.dxf', 'sheet-03.svg',
            ])

            # Check each sheet file only contains the parts assigned to it.
            by_sheet = {s['sheet']: s for s in report['sheets']}
            self.assertEqual(len(by_sheet), 3)
            for sheet_idx, info in by_sheet.items():
                _, svg_paths = parse_svg_paths(out_a / info['svg'])
                dxf = parse_dxf_polylines(out_a / info['dxf'])
                svg_ids = {p['part_id'] for p in svg_paths}
                dxf_ids = {xdata_meta(poly)['part_id'] for poly in dxf['polylines']}
                self.assertEqual(svg_ids, set(info['part_ids']))
                self.assertEqual(dxf_ids, set(info['part_ids']))

    def test_rotation_step_accepted_and_excessive_step_rejected(self):
        parts = {
            'schema_version': 1,
            'kind': 'sheet-nest-parts',
            'units': 'mm',
            'parts': [{'id': 'bar', 'outer': rect(0, 0, 30, 10), 'holes': []}],
        }
        good_spec = {
            'schema_version': 1,
            'kind': 'sheet-nest-spec',
            'width_mm': 50,
            'height_mm': 50,
            'kerf_mm': 0,
            'edge_margin_mm': 1,
            'rotation_step_deg': 45,
        }
        with tempfile.TemporaryDirectory() as tmp:
            good_out = Path(tmp) / 'good'
            proc = self._run_nest(parts, good_spec, good_out)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads((good_out / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['rotations_deg'], [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])

            limit_out = Path(tmp) / 'limit'
            proc = self._run_nest(parts, dict(good_spec, rotation_step_deg=11.25), limit_out)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(len(json.loads(proc.stdout)['rotations_deg']), 32)

            template = json.dumps(dict(good_spec, rotation_step_deg='STEP'))
            for step in ('10', '11.24999999999999999', '1e-5000'):
                with self.subTest(step=step):
                    bad_out = Path(tmp) / step
                    spec_json = template.replace('"STEP"', step)
                    bad_proc = self._run_nest_json(json.dumps(parts), spec_json, bad_out)
                    self.assertEqual(bad_proc.returncode, 2)
                    self.assertFalse(bad_out.exists())
                    err = json.loads(bad_proc.stderr)
                    self.assertFalse(err['ok'])
                    self.assertEqual(err['error']['code'], 'CAD_CAM_ROTATIONS')

    def test_rejects_unrepresentable_coordinates_without_output(self):
        spec = {
            'schema_version': 1, 'kind': 'sheet-nest-spec',
            'width_mm': 50, 'height_mm': 50, 'kerf_mm': 0,
            'edge_margin_mm': 0, 'rotations_deg': [0],
        }
        part = {'id': 'plate', 'outer': rect(0, 0, 10, 10), 'holes': [rect(2, 2, 2, 2)]}
        parts = {
            'schema_version': 1, 'kind': 'sheet-nest-parts', 'units': 'mm',
            'parts': [part],
        }
        template = json.dumps(parts)
        huge = 10**399
        cases = [
            ('[0, 0]', f'[{huge}, 0]', '/parts/0/outer/0'),
            ('[4, 4]', f'[4, -{huge}]', '/parts/0/holes/0/2'),
            ('[0, 0]', '[0, 1e-999]', '/parts/0/outer/0'),
            ('[10, 0]', '[10.0000000000000001, 0]', '/parts/0/outer/1'),
            ('"schema_version": 1', '"schema_version": 1.00000000000000001', '/schema_version'),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for index, (old, new, asset) in enumerate(cases):
                with self.subTest(case=index):
                    out = Path(tmp) / str(index)
                    proc = self._run_nest_json(template.replace(old, new), json.dumps(spec), out)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertEqual(proc.stdout, '')
                    error = json.loads(proc.stderr)['error']
                    self.assertEqual(error['code'], 'CAD_CAM_PARTS')
                    self.assertEqual(error['asset'], asset)
                    self.assertFalse(out.exists())

    def test_large_integer_coordinates_must_preserve_dimensions(self):
        spec = {
            'schema_version': 1, 'kind': 'sheet-nest-spec',
            'width_mm': 50, 'height_mm': 50, 'kerf_mm': 0,
            'edge_margin_mm': 0, 'rotations_deg': [0],
        }
        parts = {
            'schema_version': 1, 'kind': 'sheet-nest-parts', 'units': 'mm',
            'parts': [{'id': 'plate', 'outer': rect(2**53 + 3, 0, 3, 1)}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            # Rounding the left edge to 2**53 + 4 would shrink this part by 1 mm.
            out = Path(tmp) / 'lossy'
            proc = self._run_nest(parts, spec, out)
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertEqual(json.loads(proc.stderr)['error']['code'], 'CAD_CAM_PARTS')
            self.assertFalse(out.exists())

            parts['parts'][0]['outer'] = rect(2**53 + 4, 0, 2, 1)
            proc = self._run_nest(parts, spec, Path(tmp) / 'exact')
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)['nominal_solid_area_mm2'], 2)

    def test_rejects_malformed_parts_without_output(self):
        valid_spec = {
            'schema_version': 1,
            'kind': 'sheet-nest-spec',
            'width_mm': 100,
            'height_mm': 100,
            'kerf_mm': 0.4,
            'edge_margin_mm': 2,
            'rotations_deg': [0],
        }
        bad_cases = [
            {'schema_version': 2, 'kind': 'sheet-nest-parts', 'units': 'mm', 'parts': []},
            {'schema_version': 1, 'kind': 'wrong', 'units': 'mm', 'parts': [{'id': 'a', 'outer': rect(0, 0, 5, 5)}]},
            {'schema_version': 1, 'kind': 'sheet-nest-parts', 'units': 'in', 'parts': [{'id': 'a', 'outer': rect(0, 0, 5, 5)}]},
            {'schema_version': 1, 'kind': 'sheet-nest-parts', 'units': 'mm', 'parts': []},
            {'schema_version': 1, 'kind': 'sheet-nest-parts', 'units': 'mm', 'parts': [
                {'id': 'dup', 'outer': rect(0, 0, 5, 5)},
                {'id': 'dup', 'outer': rect(0, 0, 5, 5)},
            ]},
            {'schema_version': 1, 'kind': 'sheet-nest-parts', 'units': 'mm', 'parts': [
                {'id': 'bad-hole', 'outer': rect(0, 0, 10, 10), 'holes': [rect(8, 8, 5, 5)]},
            ]},
            {'schema_version': 1, 'kind': 'sheet-nest-parts', 'units': 'mm', 'parts': [
                {'id': 'extra', 'outer': rect(0, 0, 10, 10), 'unexpected': 1},
            ]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, parts in enumerate(bad_cases):
                with self.subTest(case=idx):
                    out = Path(tmp) / f'bad-{idx}'
                    proc = self._run_nest(parts, valid_spec, out)
                    self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
                    self.assertFalse(out.exists())
                    self.assertFalse(json.loads(proc.stderr)['ok'])

    def test_part_ids_must_be_xml_10_characters(self):
        spec = {
            'schema_version': 1, 'kind': 'sheet-nest-spec',
            'width_mm': 50, 'height_mm': 50, 'kerf_mm': 0,
            'edge_margin_mm': 1, 'rotations_deg': [0],
        }
        part = {'outer': rect(0, 0, 10, 10), 'holes': [rect(2, 2, 2, 2)]}
        parts = {
            'schema_version': 1, 'kind': 'sheet-nest-parts', 'units': 'mm',
            'parts': [part],
        }
        with tempfile.TemporaryDirectory() as tmp:
            for code in (0, 1, 8, 11, 12, 14, 31, 0xD800, 0xDFFF, 0xFFFE, 0xFFFF):
                with self.subTest(code=code):
                    part['id'] = 'plate' + chr(code)
                    out = Path(tmp) / f'bad-{code}'
                    proc = self._run_nest(parts, spec, out)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    error = json.loads(proc.stderr)['error']
                    self.assertEqual(error['code'], 'CAD_CAM_PARTS')
                    self.assertEqual(error['asset'], '/parts/0/id')
                    self.assertFalse(out.exists())

            ident = 'plate\t\n\r <&>"\ud7ff\ue000\ufffd\U00010000\U0010ffff'
            part['id'] = ident
            out = Path(tmp) / 'valid'
            proc = self._run_nest(parts, spec, out)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            root, paths = parse_svg_paths(out / 'sheet-01.svg')
            self.assertEqual(root.find('{*}g[@data-part-id]').get('data-part-id'), ident)
            self.assertEqual([path['part_id'] for path in paths], [ident, ident])
            polylines = parse_dxf_polylines(out / 'sheet-01.dxf')['polylines']
            self.assertEqual([json.loads(xdata_meta(p)['part_id_json']) for p in polylines],
                             [ident, ident])

    def test_dxf_part_id_field_length_limit(self):
        spec = {
            'schema_version': 1, 'kind': 'sheet-nest-spec',
            'width_mm': 50, 'height_mm': 50, 'kerf_mm': 0,
            'edge_margin_mm': 1, 'rotations_deg': [0],
        }
        with tempfile.TemporaryDirectory() as tmp:
            for index, (ident, accepted) in enumerate([
                ('a' * 247, True), ('a' * 248, False),
                ('ü' * 40, True), ('ü' * 45, False),
            ]):
                with self.subTest(ident=ident):
                    parts = {
                        'schema_version': 1, 'kind': 'sheet-nest-parts', 'units': 'mm',
                        'parts': [{'id': ident, 'outer': rect(0, 0, 10, 10),
                                   'holes': [rect(2, 2, 2, 2)]}],
                    }
                    out = Path(tmp) / str(index)
                    proc = self._run_nest(parts, spec, out)
                    if not accepted:
                        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
                        self.assertEqual(json.loads(proc.stderr)['error']['code'], 'CAD_CAM_PARTS')
                        self.assertFalse(out.exists())
                        continue
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    lines = (out / 'sheet-01.dxf').read_bytes().splitlines()
                    values = [lines[i + 1] for i in range(0, len(lines), 2)
                              if lines[i].strip() == b'1000']
                    self.assertTrue(values)
                    self.assertTrue(all(len(value) <= 255 for value in values))
                    self.assertEqual(max(map(len, values)), 255)
                    for poly in parse_dxf_polylines(out / 'sheet-01.dxf')['polylines']:
                        meta = xdata_meta(poly)
                        self.assertEqual(meta.get('part_id') if ident.isascii()
                                         else json.loads(meta['part_id_json']), ident)

    def test_rejects_impossible_margin_without_output(self):
        parts = {
            'schema_version': 1,
            'kind': 'sheet-nest-parts',
            'units': 'mm',
            'parts': [{'id': 'a', 'outer': rect(0, 0, 5, 5)}],
        }
        spec = {
            'schema_version': 1,
            'kind': 'sheet-nest-spec',
            'width_mm': 20,
            'height_mm': 20,
            'kerf_mm': 0,
            'edge_margin_mm': 10,
            'rotations_deg': [0],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'impossible'
            proc = self._run_nest(parts, spec, out)
            self.assertEqual(proc.returncode, 2)
            self.assertFalse(out.exists())
            err = json.loads(proc.stderr)
            self.assertEqual(err['error']['code'], 'CAD_CAM_SHEET_AREA')

    def test_rejects_occupied_destination_without_partial_output(self):
        parts = {
            'schema_version': 1,
            'kind': 'sheet-nest-parts',
            'units': 'mm',
            'parts': [{'id': 'a', 'outer': rect(0, 0, 10, 10)}],
        }
        spec = {
            'schema_version': 1,
            'kind': 'sheet-nest-spec',
            'width_mm': 50,
            'height_mm': 50,
            'kerf_mm': 0.2,
            'edge_margin_mm': 1,
            'rotations_deg': [0],
        }
        with tempfile.TemporaryDirectory() as tmp:
            existing_dir = Path(tmp) / 'occupied-dir'
            existing_dir.mkdir()
            sentinel = existing_dir / 'keep.txt'
            sentinel.write_text('original', encoding='utf-8')
            proc = self._run_nest(parts, spec, existing_dir)
            self.assertEqual(proc.returncode, 2)
            self.assertEqual([p.name for p in existing_dir.iterdir()], ['keep.txt'])
            self.assertEqual(sentinel.read_text(encoding='utf-8'), 'original')

            existing_file = Path(tmp) / 'occupied-file'
            existing_file.write_text('file-data', encoding='utf-8')
            proc = self._run_nest(parts, spec, existing_file)
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(existing_file.read_text(encoding='utf-8'), 'file-data')


if __name__ == '__main__':
    unittest.main()
