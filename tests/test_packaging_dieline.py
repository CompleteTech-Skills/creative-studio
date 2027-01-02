"""Unit tests for the parametric FEFCO 0201 slotted carton dieline generator."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from packaging_planar import validate_layout
import packaging_dieline


SVG_NS = '{http://www.w3.org/2000/svg}'


def _parse_svg(svg_text):
    root = ET.fromstring(svg_text)
    groups = {}
    for child in root:
        if child.tag == f'{SVG_NS}g':
            groups[child.attrib['id']] = child
    return root, groups


def _normalized_line_key(elem):
    p1 = (round(float(elem.attrib['x1']), 6), round(float(elem.attrib['y1']), 6))
    p2 = (round(float(elem.attrib['x2']), 6), round(float(elem.attrib['y2']), 6))
    return tuple(sorted((p1, p2)))


def _segment_length(segment):
    (x1, y1), (x2, y2) = segment
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5


class PackagingDielineTests(unittest.TestCase):
    def test_square_carton_panel_sizes_and_planar_validation(self):
        spec = packaging_dieline.build_fefco_0201_spec(
            length_m=0.100,
            width_m=0.100,
            height_m=0.100,
            caliper_m=0.003,
        )
        self.assertEqual(spec['schema'], 'packaging-dieline-spec')
        self.assertEqual(spec['preset'], 'fefco_0201')
        self.assertEqual(spec['unit'], 'm')
        self.assertTrue(spec['validation']['ok'])
        self.assertEqual(spec['validation']['diagnostics'], [])

        # Re-check directly with packaging_planar.validate_layout
        diagnostics = validate_layout(
            spec['panels'],
            spec['segments']['cut'],
            spec['segments']['crease'],
        )
        self.assertEqual(diagnostics, [])

        # Score-to-score panel dimensions with explicit caliper allowances
        sizes = spec['panel_sizes_m']
        self.assertAlmostEqual(sizes['length_panel_width_m'], 0.103, places=9)
        self.assertAlmostEqual(sizes['width_panel_width_m'], 0.103, places=9)
        self.assertAlmostEqual(sizes['body_height_m'], 0.106, places=9)
        self.assertAlmostEqual(sizes['flap_length_m'], 0.0515, places=9)
        self.assertAlmostEqual(sizes['slot_width_m'], 0.006, places=9)
        self.assertAlmostEqual(sizes['length_flap_width_m'], 0.097, places=9)
        self.assertAlmostEqual(sizes['width_flap_width_m'], 0.097, places=9)
        self.assertAlmostEqual(spec['allowances_m']['inner_flap_tip_clearance_m'], 0.0, places=9)

        # Verify wall panel strip geometry matches measured sizes
        front = spec['panels']['front']
        self.assertAlmostEqual(front[1][0] - front[0][0], 0.103, places=9)
        self.assertAlmostEqual(front[2][1] - front[1][1], 0.106, places=9)
        self.assertEqual(len(spec['panels']), 13)  # 4 walls + glue tab + 8 flaps

        # Verify paired crease lengths match flap widths and body height
        creases = spec['segments']['crease']
        self.assertAlmostEqual(_segment_length(creases['crease_tab_front']), 0.106, places=9)
        self.assertAlmostEqual(_segment_length(creases['crease_front_right']), 0.106, places=9)
        self.assertAlmostEqual(_segment_length(creases['crease_front_top']), 0.097, places=9)
        self.assertAlmostEqual(_segment_length(creases['crease_right_top']), 0.097, places=9)

    def test_rectangular_carton_folds_and_flap_allowance(self):
        spec = packaging_dieline.build_fefco_0201_spec(
            length_m=0.300,
            width_m=0.200,
            height_m=0.150,
            caliper_m=0.004,
        )
        self.assertEqual(spec['validation']['diagnostics'], [])
        sizes = spec['panel_sizes_m']
        self.assertAlmostEqual(sizes['length_panel_width_m'], 0.304, places=9)
        self.assertAlmostEqual(sizes['width_panel_width_m'], 0.204, places=9)
        self.assertAlmostEqual(sizes['body_height_m'], 0.158, places=9)
        self.assertAlmostEqual(sizes['flap_length_m'], 0.102, places=9)
        self.assertAlmostEqual(spec['allowances_m']['inner_flap_tip_clearance_m'], 0.100, places=9)

        # Total flat blank width = glue_tab + 2*(length_panel + width_panel)
        expected_w = sizes['glue_tab_width_m'] + 2.0 * (0.304 + 0.204)
        expected_h = 0.158 + 2.0 * 0.102
        self.assertAlmostEqual(spec['bounds_m']['width'], expected_w, places=9)
        self.assertAlmostEqual(spec['bounds_m']['height'], expected_h, places=9)

        # Check all 4 vertical fold creases and 8 flap fold creases exist
        creases = spec['segments']['crease']
        self.assertEqual(len(creases), 12)
        for name in ('front', 'right', 'back', 'left'):
            top_flap = spec['panels'][f'{name}_top_flap']
            bottom_flap = spec['panels'][f'{name}_bottom_flap']
            self.assertAlmostEqual(top_flap[2][1] - top_flap[1][1], 0.102, places=9)
            self.assertAlmostEqual(bottom_flap[2][1] - bottom_flap[1][1], 0.102, places=9)
            self.assertIn(f'crease_{name}_top', creases)
            self.assertIn(f'crease_{name}_bottom', creases)

    def test_caliper_changes_panel_and_flap_dimensions(self):
        thin = packaging_dieline.build_fefco_0201_spec(0.200, 0.120, 0.100, 0.0015)
        thick = packaging_dieline.build_fefco_0201_spec(0.200, 0.120, 0.100, 0.006)
        self.assertEqual(thin['validation']['diagnostics'], [])
        self.assertEqual(thick['validation']['diagnostics'], [])

        self.assertGreater(
            thick['panel_sizes_m']['length_panel_width_m'],
            thin['panel_sizes_m']['length_panel_width_m'],
        )
        self.assertGreater(
            thick['panel_sizes_m']['width_panel_width_m'],
            thin['panel_sizes_m']['width_panel_width_m'],
        )
        self.assertGreater(
            thick['panel_sizes_m']['body_height_m'],
            thin['panel_sizes_m']['body_height_m'],
        )
        self.assertGreater(
            thick['panel_sizes_m']['flap_length_m'],
            thin['panel_sizes_m']['flap_length_m'],
        )
        self.assertGreater(
            thick['panel_sizes_m']['slot_width_m'],
            thin['panel_sizes_m']['slot_width_m'],
        )
        self.assertGreater(thick['bounds_m']['width'], thin['bounds_m']['width'])
        self.assertGreater(thick['bounds_m']['height'], thin['bounds_m']['height'])

    def test_svg_groups_units_determinism_and_no_duplicate_strokes(self):
        spec = packaging_dieline.build_fefco_0201_spec(
            length_m=0.200,
            width_m=0.100,
            height_m=0.080,
            caliper_m=0.003,
            bleed_m=0.005,
        )
        svg_mm_1 = packaging_dieline.render_svg(spec, unit='mm')
        svg_mm_2 = packaging_dieline.render_svg(spec, unit='mm')
        self.assertEqual(svg_mm_1, svg_mm_2)

        root, groups = _parse_svg(svg_mm_1)
        self.assertEqual(list(groups.keys()), ['BLEED', 'CREASE', 'PERF', 'CUT'])

        expected_w_mm = spec['bleed_bounds_m']['width'] * 1000.0
        expected_h_mm = spec['bleed_bounds_m']['height'] * 1000.0
        self.assertTrue(root.attrib['width'].endswith('mm'))
        self.assertTrue(root.attrib['height'].endswith('mm'))
        self.assertAlmostEqual(float(root.attrib['width'][:-2]), expected_w_mm, places=3)
        self.assertAlmostEqual(float(root.attrib['height'][:-2]), expected_h_mm, places=3)

        # Check group styles: CUT solid, CREASE dashed
        self.assertNotIn('stroke-dasharray', groups['CUT'].attrib)
        self.assertIn('stroke-dasharray', groups['CREASE'].attrib)
        self.assertEqual(len(list(groups['PERF'])), 0)
        self.assertEqual(len(list(groups['BLEED'])), 1)

        # Check no duplicate strokes within or across CUT and CREASE
        cut_keys = [_normalized_line_key(elem) for elem in groups['CUT']]
        crease_keys = [_normalized_line_key(elem) for elem in groups['CREASE']]
        self.assertEqual(len(cut_keys), len(set(cut_keys)))
        self.assertEqual(len(crease_keys), len(set(crease_keys)))
        self.assertEqual(set(cut_keys).intersection(set(crease_keys)), set())

        # Check inches unit scaling
        svg_in = packaging_dieline.render_svg(spec, unit='in')
        root_in, _ = _parse_svg(svg_in)
        self.assertTrue(root_in.attrib['width'].endswith('in'))
        self.assertAlmostEqual(
            float(root_in.attrib['width'][:-2]) * 25.4,
            expected_w_mm,
            places=2,
        )

    def test_refuses_impossible_dimensions_and_invalid_inputs(self):
        cases = [
            # Non-positive or invalid core dimensions
            dict(length_m=0.0, width_m=0.1, height_m=0.1, caliper_m=0.002),
            dict(length_m=0.1, width_m=-0.1, height_m=0.1, caliper_m=0.002),
            dict(length_m=0.1, width_m=0.1, height_m=0.0, caliper_m=0.002),
            dict(length_m=0.1, width_m=0.1, height_m=0.1, caliper_m=0.0),
            dict(length_m=True, width_m=0.1, height_m=0.1, caliper_m=0.002),
            dict(length_m=float('nan'), width_m=0.1, height_m=0.1, caliper_m=0.002),
            dict(length_m=float('inf'), width_m=0.1, height_m=0.1, caliper_m=0.002),
            # Caliper leaves no usable flap width (width_panel <= slot_width)
            dict(length_m=0.100, width_m=0.005, height_m=0.050, caliper_m=0.005),
            dict(length_m=0.100, width_m=0.010, height_m=0.050, caliper_m=0.012),
            # Width > length leaves negative inner flap clearance
            dict(length_m=0.100, width_m=0.120, height_m=0.080, caliper_m=0.003),
            # Explicit slot width consumes entire panel width
            dict(length_m=0.100, width_m=0.050, height_m=0.080, caliper_m=0.002, slot_width_m=0.052),
            # Negative bleed
            dict(length_m=0.100, width_m=0.080, height_m=0.080, caliper_m=0.002, bleed_m=-0.001),
            # Taper consumes entire body height
            dict(length_m=0.100, width_m=0.080, height_m=0.010, caliper_m=0.002, glue_tab_taper_m=0.007),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    packaging_dieline.build_fefco_0201_spec(**kwargs)

    def test_unsupported_svg_unit_rejected(self):
        spec = packaging_dieline.build_fefco_0201_spec(0.1, 0.1, 0.1, 0.003)
        with self.assertRaises(ValueError):
            packaging_dieline.render_svg(spec, unit='pt')

    def test_cli_writes_spec_and_svg(self):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'packaging_dieline.py'
        with tempfile.TemporaryDirectory() as tmp:
            svg_path = Path(tmp) / 'box.svg'
            spec_path = Path(tmp) / 'box.json'
            proc = subprocess.run(
                [
                    sys.executable, str(script),
                    '--length-m', '0.2',
                    '--width-m', '0.1',
                    '--height-m', '0.08',
                    '--caliper-m', '0.003',
                    '--unit', 'mm',
                    '--svg', str(svg_path),
                    '--spec', str(spec_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(svg_path.is_file())
            self.assertTrue(spec_path.is_file())
            loaded = json.loads(spec_path.read_text(encoding='utf-8'))
            self.assertEqual(loaded['preset'], 'fefco_0201')
            self.assertTrue(loaded['validation']['ok'])
            _, groups = _parse_svg(svg_path.read_text(encoding='utf-8'))
            self.assertEqual(list(groups.keys()), ['BLEED', 'CREASE', 'PERF', 'CUT'])


if __name__ == '__main__':
    unittest.main()
