"""Matched cubic shape-key interpolation in SVG user coordinates."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig_errors import RigError
from vector_rig2d_bind import bind_svg, evaluate_outlines
from vector_rig2d_contracts import LIMITS, validate_contract
from vector_rig2d_morph import interpolate_shape_key


def rig_with_key():
    rig = bind_svg(b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 30">'
                   b'<g id="arm" transform="translate(4 3) rotate(12)">'
                   b'<path id="curve" fill="#336699" d="M2 4 C5 1 9 1 12 4 C15 7 19 7 22 4"/>'
                   b'</g><path id="keep" fill="#cc8844" d="M25 20 L30 20 L30 25 Z"/></svg>')
    source = deepcopy(rig['paths'][0]['outline'])
    source[0]['vertices'][1]['mode'] = 'smooth'
    rig['paths'][0]['outline'] = deepcopy(source)
    target = deepcopy(source)
    vertices = target[0]['vertices']
    # Preserve the endpoints and move both cubic segments, including their controls.
    vertices[0]['handle_out'] = [5, 0]
    vertices[1]['point'] = [12, 6]
    vertices[1]['handle_in'] = [9, 4]
    vertices[1]['handle_out'] = [15, 8]
    vertices[2]['handle_in'] = [19, 9]
    rig['shape_keys'] = [dict(id='smile', targets=[dict(path=rig['paths'][0]['id'], outline=target)])]
    validate_contract(rig)
    return rig, source


class ShapeKeyInterpolationTests(unittest.TestCase):
    def test_endpoints_and_linear_midpoint_interpolate_points_and_both_handles(self):
        rig, source = rig_with_key()
        target = rig['shape_keys'][0]['targets'][0]['outline']
        at_zero = interpolate_shape_key(rig, 'smile', 0.0)
        at_one = interpolate_shape_key(rig, 'smile', 1.0)
        at_half = interpolate_shape_key(rig, 'smile', 0.5)
        path_id = rig['paths'][0]['id']
        self.assertEqual(at_zero['paths'][0]['outline'], source)
        self.assertEqual(at_one['paths'][0]['outline'], target)
        for actual, left, right in zip(at_half['paths'][0]['outline'][0]['vertices'],
                                       source[0]['vertices'], target[0]['vertices']):
            for field in ('point', 'handle_in', 'handle_out'):
                self.assertEqual(actual[field], [(a + b) / 2 for a, b in zip(left[field], right[field])])
        # Returned objects and nested geometry are independent of the input and each other.
        at_half['paths'][0]['outline'][0]['vertices'][0]['point'][0] = -100
        self.assertEqual(rig['paths'][0]['outline'], source)
        self.assertEqual(at_zero['paths'][0]['outline'], source)
        self.assertNotEqual(at_half['paths'][0]['outline'], at_zero['paths'][0]['outline'])
        self.assertEqual(path_id, at_zero['paths'][0]['id'])

    def test_cubic_easing_and_transformed_bone_evaluation(self):
        rig, source = rig_with_key()
        target = rig['shape_keys'][0]['targets'][0]['outline']
        # The built-in cubic smoothstep easing is nonlinear away from its midpoint.
        eased = interpolate_shape_key(rig, 'smile', 0.25, easing='cubic')
        linear = interpolate_shape_key(rig, 'smile', 0.25)
        self.assertNotEqual(eased['paths'][0]['outline'], linear['paths'][0]['outline'])
        # Applying the existing bone pose after morphing keeps both the curve and its handles.
        bone = rig['paths'][0]['bone']
        pose = {bone: {'rotation': 31, 'translation': [2, -1], 'scale': [1.5, .75]}}
        morphed = interpolate_shape_key(rig, 'smile', .4)
        output = evaluate_outlines(morphed, pose)[rig['paths'][0]['id']][0]['vertices']
        self.assertTrue(all(math.isfinite(component) for vertex in output
                            for field in ('point', 'handle_in', 'handle_out') for component in vertex[field]))
        self.assertNotEqual(output, evaluate_outlines(rig, pose)[rig['paths'][0]['id']][0]['vertices'])

    def test_handle_defined_cubic_bezier_easing_is_rejected(self):
        rig, _ = rig_with_key()
        with self.assertRaisesRegex(RigError, "Easing must be 'linear' or 'cubic'"):
            interpolate_shape_key(rig, 'smile', .25, easing='cubic-bezier')

    def test_smooth_vertex_keeps_opposite_collinear_tangents(self):
        rig, _ = rig_with_key()
        result = interpolate_shape_key(rig, 'smile', .5)
        vertex = result['paths'][0]['outline'][0]['vertices'][1]
        point, handle_in, handle_out = vertex['point'], vertex['handle_in'], vertex['handle_out']
        before = (point[0] - handle_in[0], point[1] - handle_in[1])
        after = (handle_out[0] - point[0], handle_out[1] - point[1])
        self.assertEqual(vertex['mode'], 'smooth')
        self.assertAlmostEqual(before[0] * after[1] - before[1] * after[0], 0, places=10)
        self.assertGreater(before[0] * after[0] + before[1] * after[1], 0)

    def test_unrelated_path_paint_and_source_rig_are_preserved(self):
        rig, _ = rig_with_key()
        before = json.dumps(rig, sort_keys=True)
        result = interpolate_shape_key(rig, 'smile', .3)
        self.assertEqual(json.dumps(rig, sort_keys=True), before)
        self.assertEqual(result['paths'][1], rig['paths'][1])
        self.assertEqual(result['paths'][0]['fill'], rig['paths'][0]['fill'])
        self.assertEqual(result['paths'][0]['stroke'], rig['paths'][0]['stroke'])
        self.assertEqual(result['bones'], rig['bones'])

    def test_nonfinite_weight_is_refused_with_diagnostic(self):
        rig, _ = rig_with_key()
        for weight in (float('nan'), float('inf'), float('-inf')):
            with self.subTest(weight=weight), self.assertRaisesRegex(RigError, 'finite'):
                interpolate_shape_key(rig, 'smile', weight)

    def test_unequal_vertex_counts_are_resampled_before_interpolation(self):
        rig, _ = rig_with_key()
        target = rig['shape_keys'][0]['targets'][0]['outline']
        target[0]['vertices'].pop(1)
        validate_contract(rig)  # Unequal vertex counts are structurally valid for the contracts.
        result = interpolate_shape_key(rig, 'smile', .5)
        self.assertEqual(len(result['paths'][0]['outline'][0]['vertices']),
                         len(rig['paths'][0]['outline'][0]['vertices']))
        self.assertEqual(len(result['paths'][0]['outline'][0]['vertices']),
                         len(target[0]['vertices']) + 1)

    def test_incompatible_subpath_count_is_refused(self):
        rig, _ = rig_with_key()
        rig['shape_keys'][0]['targets'][0]['outline'].append(deepcopy(rig['paths'][0]['outline'][0]))
        with self.assertRaisesRegex(RigError, 'subpaths|subpath'):
            interpolate_shape_key(rig, 'smile', .5)

    def test_closed_flag_mismatch_is_refused_with_diagnostic(self):
        rig, _ = rig_with_key()
        rig['shape_keys'][0]['targets'][0]['outline'][0]['closed'] = True
        with self.assertRaisesRegex(RigError, 'closed|topology'):
            interpolate_shape_key(rig, 'smile', .5)

    def test_resampling_cannot_exceed_the_rig_wide_vertex_budget(self):
        rig, _ = rig_with_key()
        rig['shape_keys'][0]['targets'][0]['outline'][0]['vertices'].pop(1)
        # The input uses five vertices total; merged breakpoints expand the path
        # while the original two-vertex target remains in the returned rig.
        validate_contract(rig)
        with patch.dict(LIMITS, vertices=5):
            with self.assertRaisesRegex(RigError, 'too many vertices'):
                interpolate_shape_key(rig, 'smile', .5)


if __name__ == '__main__':
    unittest.main()
