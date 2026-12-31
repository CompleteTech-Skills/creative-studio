"""SVG group binding, explicit bone poses and the rest-pose CLI handoff."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig_errors import RigError
from vector_rig2d_bind import bind_svg, evaluate_outlines
from vector_rig2d_contracts import LIMITS, validate_contract
from vector_multidpi_bake import bake_multidpi
import vector_svg as svg


def artwork(content, canvas='viewBox="0 0 32 24"'):
    return f'<svg xmlns="http://www.w3.org/2000/svg" {canvas}>{content}</svg>'.encode()


class BindingTests(unittest.TestCase):
    def test_hierarchy_paint_order_style_and_source(self):
        data = artwork('<g id="base" fill="#123" fill-opacity="0.8" stroke="#102030" stroke-width="2">'
                       '<rect id="back" width="6" height="5"/>'
                       '<g id="inset" style="stroke-linejoin:bevel;stroke-linecap:round;stroke-opacity:0.4">'
                       '<path id="mark" d="M1 2 L3 4" fill-rule="evenodd"/></g>'
                       '<path id="front" d="M0 0 L1 2 L0 3 Z" stroke="none"/>'
                       '</g><rect display="none" width="5" height="6"/>')
        rig = bind_svg(data, source_path='art/bars.svg', rig_id='bars')
        self.assertEqual(validate_contract(json.loads(json.dumps(rig))), rig)
        self.assertEqual(rig['source'], dict(path='art/bars.svg', sha256=hashlib.sha256(data).hexdigest(),
                                             bytes=len(data)))
        root, child = rig['bones']
        self.assertEqual((root['svg_id'], child['svg_id']), ('base', 'inset'))
        self.assertEqual((root['parent'], child['parent']), (None, root['id']))
        self.assertEqual([p['svg_id'] for p in rig['paths']], ['back', 'mark', 'front'])
        self.assertEqual([p['bone'] for p in rig['paths']], [root['id'], child['id'], root['id']])
        mark = rig['paths'][1]
        self.assertEqual(mark['fill'], dict(color='#112233', opacity=.8, rule='evenodd'))
        self.assertEqual(mark['stroke'], dict(color='#102030', opacity=.4, width=2, width_mode='transform',
                                              cap='round', join='bevel', miter_limit=4))
        self.assertIsNone(rig['paths'][2]['stroke'])

    def test_hidden_clipped_layer_does_not_block_visible_artwork(self):
        data = artwork('<defs><clipPath id="clip"><rect width="4" height="4"/></clipPath></defs>'
                       '<g id="hidden" display="none"><rect clip-path="url(#clip)" width="8" height="8"/></g>'
                       '<rect id="visible" width="6" height="4"/>')
        rig = bind_svg(data)
        self.assertEqual([path['svg_id'] for path in rig['paths']], ['visible'])

    def test_child_rotation_and_scale_at_ten_times_zoom(self):
        data = artwork('<g id="base" transform="matrix(2 0 0 3 10 11)">'
                       '<g id="arm" transform="translate(5 7)" transform-origin="2 3">'
                       '<path d="M2 3 C3.125 4.75 5.5 7.25 9 5"/></g></g>')
        with patch.object(svg, 'flatten', side_effect=AssertionError('no sampling')), \
                patch.object(svg, 'rasterize', side_effect=AssertionError('no drawing')):
            rig = bind_svg(data)
            root, arm = rig['bones']
            self.assertEqual((arm['pivot_source'], arm['pivot']), ('svg-attribute', [2, 3]))
            rig['bones'].reverse()  # Contract order need not be parent first.
            before = json.dumps(rig)
            poses = {root['id']: dict(translation=[1, -1]),
                     arm['id']: dict(rotation=90, scale=[2, .5], translation=[-1, 4])}
            outlines = evaluate_outlines(rig, poses)
            self.assertEqual(json.dumps(rig), before)
        a, b = outlines[rig['paths'][0]['id']][0]['vertices']
        controls = a['point'], a['handle_out'], b['handle_in'], b['point']
        for (x, y), point in zip([(2, 3), (3.125, 4.75), (5.5, 7.25), (9, 5)], controls):
            # Scale about (2,3), then a clockwise quarter turn in Y-down space.
            u, v = 2 - (y - 3) / 2 - 1, 3 + 2 * (x - 2) + 4
            self.assertAlmostEqual(point[0] * 10, 10 * (10 + 2 * (1 + 5 + u)), places=10)
            self.assertAlmostEqual(point[1] * 10, 10 * (11 + 3 * (-1 + 7 + v)), places=10)
        self.assertEqual((a['handle_in'], b['handle_out']), (a['point'], b['point']))

    def test_quadratic_arc_closing_cubic_and_open_line(self):
        data = artwork('<path d="M0 0 Q3 6 6 0 A2 2 0 0 1 8 2 C8 5 0 5 0 0 Z M0 2 L2 3"/>')
        closed, line = bind_svg(data)['paths'][0]['outline']
        self.assertTrue(closed['closed'])
        a, b, midpoint, c = closed['vertices']
        self.assertEqual((a['handle_out'], b['handle_in']), ([2, 4], [4, 4]))
        # The reader uses two 45-degree cubics for this quarter circle.
        self.assertAlmostEqual(midpoint['point'][0], 6 + math.sqrt(2))
        self.assertAlmostEqual(midpoint['point'][1], 2 - math.sqrt(2))
        offset = 8 / 3 * math.tan(math.pi / 16)
        self.assertAlmostEqual(b['handle_out'][0], 6 + offset)
        self.assertAlmostEqual(c['handle_in'][1], 2 - offset)
        self.assertEqual((c['handle_out'], a['handle_in']), ([8, 5], [0, 5]))
        self.assertFalse(line['closed'])
        for v in line['vertices']:
            self.assertEqual((v['handle_in'], v['handle_out']), (v['point'], v['point']))

    def test_closed_point_binds_and_bakes_like_a_zero_length_line(self):
        data = artwork('<path d="M8 8Z" fill="none" stroke="red" stroke-width="4" stroke-linecap="round"/>')
        expected = svg.rasterize(svg.parse_svg(data), width=32, height=24)
        self.assertEqual(expected.getbbox(), (6, 6, 10, 10))
        rig = bind_svg(data)
        self.assertEqual(rig['bones'][0]['pivot'], [8, 8])
        self.assertEqual(rig, bind_svg(data.replace(b'M8 8Z', b'M8 8L8 8Z')))
        with tempfile.TemporaryDirectory() as folder:
            manifest = bake_multidpi(rig, [1], folder)
            with Image.open(Path(folder) / manifest['sheets']['1']['file']) as sheet:
                self.assertEqual(sheet.tobytes(), expected.tobytes())

    def test_closed_point_contributes_to_bounds_and_vertex_budget(self):
        data = artwork('<path d="M8 8Z M14 8L18 8" stroke="red" stroke-linecap="round"/>')
        rig = bind_svg(data)
        self.assertEqual(rig['bones'][0]['pivot'], [13, 8])
        dot, line = rig['paths'][0]['outline']
        self.assertEqual((len(dot['vertices']), len(line['vertices'])), (2, 2))
        with patch.dict(LIMITS, vertices=3), self.assertRaises(RigError) as error:
            bind_svg(data)
        self.assertEqual(error.exception.report['code'], 'VECTOR_BIND')

    def test_skip_geometry_free_branches_but_keep_explicit_pivots_and_visible_children(self):
        data = artwork('<g/><g visibility="hidden"><rect width="8" height="8"/></g>'
                       '<g id="origin" transform-origin="1 2"/><g id="anchor"/>'
                       '<g id="base" visibility="hidden"><g><g/></g>'
                       '<rect id="tile" visibility="visible" width="6" height="4"/></g>')
        rig = bind_svg(data, decomposition_pivots={'anchor': [3, 4]})
        self.assertEqual([(b['svg_id'], b['pivot']) for b in rig['bones']],
                         [('origin', [1, 2]), ('anchor', [3, 4]), ('base', [3, 2])])
        self.assertEqual([p['svg_id'] for p in rig['paths']], ['tile'])

    def test_empty_parent_of_an_anchor_needs_its_own_pivot(self):
        frame = ('<g id="frame" transform="translate(2 4)">'
                 '<g id="joint" transform-origin="3 4"/></g>')
        tile = '<rect id="tile" width="6" height="4"/>'
        for content in (tile + frame, f'<g>{tile}<g>{frame}</g></g>'):
            with self.subTest(content=content):
                with self.assertRaisesRegex(RigError, 'explicit pivot') as error:
                    bind_svg(artwork(content))
                self.assertEqual(error.exception.report['code'], 'VECTOR_BIND')

        rig = bind_svg(artwork(tile + frame), decomposition_pivots={'frame': [7, 10]})
        _, parent, child = rig['bones']
        self.assertEqual((parent['svg_id'], parent['matrix']), ('frame', [1, 0, 0, 1, 2, 4]))
        self.assertEqual((parent['pivot_source'], parent['pivot']), ('decomposition', [5, 6]))
        self.assertEqual((child['svg_id'], child['parent'], child['pivot']), ('joint', parent['id'], [3, 4]))

    def test_move_only_layer_keeps_and_validates_supplied_pivot_without_a_path(self):
        data = artwork('<rect id="tile" width="6" height="4"/><path id="dot" d="M1 2"/>')
        self.assertEqual([b['svg_id'] for b in bind_svg(data)['bones']], ['tile'])
        with self.assertRaisesRegex(RigError, 'source image'):
            bind_svg(data, decomposition_pivots={'dot': [33, 2]})
        rig = bind_svg(data, decomposition_pivots={'dot': [5, 6]})
        _, dot = rig['bones']
        self.assertEqual((dot['svg_id'], dot['pivot_source'], dot['pivot']), ('dot', 'decomposition', [5, 6]))
        self.assertEqual([p['svg_id'] for p in rig['paths']], ['tile'])

    def test_nested_move_only_origin_keeps_transforms_without_affecting_bounds(self):
        data = artwork('<g id="root"><rect width="6" height="4"/>'
                       '<g transform-origin="0 0" transform="translate(2 4)">'
                       '<path d="M1 2" transform-origin="10 12" transform="scale(2)"/></g></g>')
        root, frame, dot = bind_svg(data)['bones']
        self.assertEqual(root['pivot'], [3, 2])
        self.assertEqual((frame['parent'], frame['matrix']), (root['id'], [1, 0, 0, 1, 2, 4]))
        self.assertEqual((dot['parent'], dot['matrix']), (frame['id'], [2, 0, 0, 2, -10, -12]))
        self.assertEqual((dot['pivot_source'], dot['pivot']), ('svg-attribute', [10, 12]))

    def test_local_bounds_use_curve_extrema_and_descendant_transform(self):
        rig = bind_svg(artwork('<g transform="translate(2 3)"><g transform="translate(10 1) rotate(90)">'
                               '<path d="M0 0 C0 8 8 8 8 0"/></g></g>'))
        parent, child = rig['bones']
        self.assertEqual((child['pivot_source'], child['pivot']), ('bounds-center', [4, 3]))
        self.assertEqual(parent['pivot'], [7, 5])

    def test_explicit_origin_in_rest_transform_is_not_applied_twice(self):
        data = artwork('<g transform="rotate(90)" transform-origin="4 3">'
                       '<path d="M4 3 L8 3"/></g>')
        rig = bind_svg(data)
        bone = rig['bones'][0]
        path = rig['paths'][0]['id']
        self.assertEqual(bone['matrix'], [0, 1, -1, 0, 7, -1])
        rest = evaluate_outlines(rig)[path][0]['vertices']
        self.assertEqual([v['point'] for v in rest], [[4, 3], [4, 7]])
        posed = evaluate_outlines(rig, {bone['id']: {'scale': [2, 1]}})[path][0]['vertices']
        self.assertEqual([v['point'] for v in posed], [[4, 3], [4, 11]])

    def test_decomposition_pixels_back_to_bone_space_and_zero_origin(self):
        data = artwork('<g id="tile" transform="translate(1 2)" transform-origin="0 0">'
                       '<rect x="11" y="21" width="4" height="3"/></g>', 'viewBox="10 20 20 10"')
        bone = bind_svg(data)['bones'][0]
        self.assertEqual((bone['pivot_source'], bone['pivot']), ('svg-attribute', [0, 0]))
        # 2x scale with a 10-pixel top inset, then remove the layer translation.
        rig = bind_svg(data, decomposition_pivots={'tile': [8, 18]}, width=40, height=40)
        bone = rig['bones'][0]
        self.assertEqual((bone['pivot_source'], bone['pivot']), ('decomposition', [13, 22]))
        with self.assertRaises(RigError):
            bind_svg(data, decomposition_pivots={'other': [8, 18]})

    def test_reader_admission_errors_propagate_unchanged(self):
        # The reader's own admission tests cover the actual refused documents.
        data = artwork('<rect width="2" height="2"/>')
        for code in ('SVG_DOCTYPE', 'SVG_SCRIPT', 'SVG_EXTERNAL_REFERENCE'):
            refusal = RigError(code, 'Rejected by the SVG reader.', stage='vector-svg')
            with patch.object(svg, 'parse_svg', side_effect=refusal) as read, self.assertRaises(RigError) as error:
                bind_svg(data)
            read.assert_called_once_with(data)
            self.assertIs(error.exception, refusal)

    def test_clipped_shapes_and_groups_are_refused(self):
        cases = (
            '<defs><clipPath id="frame"><rect width="4" height="8"/></clipPath></defs>'
            '<path d="M0 0 H8 V8 H0 Z" clip-path="url(#frame)"/>',
            '<defs><clipPath id="frame"><rect width="4" height="8"/></clipPath></defs>'
            '<g clip-path="url(#frame)"><rect width="8" height="8"/></g>',
        )
        for content in cases:
            with self.subTest(content=content), self.assertRaises(RigError) as error:
                bind_svg(artwork(content))
            self.assertEqual(error.exception.report['code'], 'SVG_UNSUPPORTED')

    def test_no_silent_omissions_or_compositing_changes(self):
        for attributes in ('opacity=".6"', 'stroke="red" stroke-dasharray="1 2"'):
            with self.subTest(attributes=attributes), self.assertRaises(RigError):
                bind_svg(artwork(f'<g {attributes}><rect width="8" height="8"/></g>'))
        with self.assertRaises(RigError):
            bind_svg(artwork('<rect opacity=".6" stroke="red" width="8" height="8"/>'))

    def test_reject_unknown_or_out_of_contract_pose(self):
        rig = bind_svg(artwork('<rect width="4" height="6"/>'))
        bone = rig['bones'][0]['id']
        for pose in ({'other': {}}, {bone: {'scale': [1001, 1]}}, {bone: {'weight': 1}}):
            with self.subTest(pose=pose), self.assertRaises(RigError):
                evaluate_outlines(rig, pose)

    def test_rest_pose_cli_bakes_original_transformed_stroke(self):
        data = artwork('<g transform="translate(3 2)" fill="#479ab2" stroke="#013246">'
                       '<path transform="scale(2 1)" d="M2 2 Q8 0 12 8 L5 15 Z"/></g>')
        rig = bind_svg(data, rig_id='panel')
        self.assertEqual(rig['bones'][1]['parent'], rig['bones'][0]['id'])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            manifest = out / 'rig.json'
            manifest.write_text(json.dumps(rig), encoding='utf-8')
            result = subprocess.run([sys.executable, ROOT / 'scripts/vector_rig2d.py', 'bake-multidpi',
                                     '--rig', manifest, '--scales', '1,2', '--destination', out],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            baked = json.loads((out / 'multidpi-manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(json.loads(result.stdout)['manifest'], baked)
            self.assertEqual(baked['rig_id'], 'panel')
            for scale in (1, 2):
                expected = svg.rasterize(svg.parse_svg(data), width=32*scale, height=24*scale)
                with Image.open(out / baked['sheets'][str(scale)]['file']) as sheet:
                    self.assertIsNotNone(sheet.getbbox())
                    self.assertEqual(sheet.tobytes(), expected.tobytes())


if __name__ == '__main__':
    unittest.main()
