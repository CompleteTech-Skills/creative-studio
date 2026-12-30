"""Reviewed source-pixel pivots addressed to visible nested SVG groups."""
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig_errors import RigError
from vector_rig2d_bind import bind_svg, evaluate_outlines


def artwork(content):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="32" height="24" '
            f'viewBox="10 20 32 24">{content}</svg>').encode()


class NestedPivotTests(unittest.TestCase):
    def test_nested_pivot_inverts_viewport_and_complete_parent_child_chain(self):
        data = artwork(
            '<g id="outer" transform="translate(3 4)" transform-origin="0 0">'
            '<g id="shoulder" transform="matrix(2 0 0 3 5 7)">'
            '<g id="elbow" transform="translate(4 6) rotate(90) scale(2 .5)">'
            '<path id="arm" d="M1 2 C3 4 5 6 7 8"/></g></g></g>'
            '<rect id="sibling" x="11" y="21" width="2" height="2"/>')
        # 10x viewport gives source point (pixel 60, 150) -> viewBox (16, 35).
        rig = bind_svg(data, decomposition_pivots={'elbow': [60, 150]}, width=320, height=240)
        bones = {bone['svg_id']: bone for bone in rig['bones']}
        self.assertEqual(bones['elbow']['pivot_source'], 'decomposition')
        # Invert translate(3,4) * matrix(2,0,0,3,5,7) * translate(4,6) * rotate(90) * scale(2,.5).
        # Target world point after removing viewBox offset is (16,35). The complete inverse is [1, 0].
        self.assertAlmostEqual(bones['elbow']['pivot'][0], 1)
        self.assertAlmostEqual(bones['elbow']['pivot'][1], 0)
        self.assertEqual([path['svg_id'] for path in rig['paths']], ['arm', 'sibling'])
        # Binding the child pivot does not change the sibling's legacy layer binding or geometry.
        sibling = rig['paths'][1]
        self.assertEqual(sibling['bone'], next(b['id'] for b in rig['bones'] if b['svg_id'] == 'sibling'))
        self.assertEqual(evaluate_outlines(rig)[sibling['id']][0]['vertices'][0]['point'], [11, 21])

    def test_cubic_handles_follow_child_pose_at_tenfold_zoom(self):
        data = artwork('<g id="frame" transform="translate(2 3)" transform-origin="0 0">'
                       '<g id="wrist" transform="translate(4 5) rotate(90) scale(2 .5)">'
                       '<path d="M1 2 C3 4 5 6 7 8"/></g></g>')
        rig = bind_svg(data, decomposition_pivots={'wrist': [170, 190]}, width=320, height=240)
        wrist = next(b for b in rig['bones'] if b['svg_id'] == 'wrist')
        self.assertEqual(wrist['pivot_source'], 'decomposition')
        transformed = evaluate_outlines(rig)
        vertices = transformed[rig['paths'][0]['id']][0]['vertices']
        # The source controls are (1,2), (3,4), (5,6), (7,8). The independently
        # calculated rest map is quarter-turn + anisotropic scale + translation.
        # The requested 10x viewport is used to resolve the pivot above.
        expected_controls = [[6 - .5 * y, 8 + 2 * x] for x, y in ((1, 2), (3, 4), (5, 6), (7, 8))]
        actual = [vertices[0]['point'], vertices[0]['handle_out'], vertices[1]['handle_in'], vertices[1]['point']]
        for got, want in zip(actual, expected_controls):
            for g, w in zip(got, want):
                self.assertAlmostEqual(g, w, places=9)

    def test_top_level_binding_keeps_legacy_result(self):
        data = artwork('<g id="layer" transform="translate(1 2)"><rect x="11" y="21" width="4" height="3"/></g>')
        old = bind_svg(data)
        bound = bind_svg(data, decomposition_pivots={'layer': [50, 60]}, width=320, height=240)
        self.assertEqual(old['bones'][0]['matrix'], bound['bones'][0]['matrix'])
        self.assertEqual(old['paths'], bound['paths'])
        self.assertEqual(bound['bones'][0]['pivot_source'], 'decomposition')

    def test_rejects_missing_hidden_ambiguous_and_singular_nested_targets(self):
        cases = (
            ('<g id="parent" transform-origin="0 0"><g id="child"><rect width="2" height="2"/></g></g>', 'missing'),
            ('<g id="parent" transform-origin="0 0"><g id="child" display="none"><rect width="2" height="2"/></g></g>', 'child'),
            ('<g id="parent" transform-origin="0 0"><g id="dup"><rect width="2" height="2"/></g><g id="dup"><rect x="3" width="2" height="2"/></g></g>', 'dup'),
            ('<g id="parent" transform="scale(0 1)" transform-origin="0 0"><g id="child"><rect width="2" height="2"/></g></g>', 'child'),
        )
        for content, target in cases:
            with self.subTest(target=target, content=content):
                with self.assertRaises(RigError):
                    bind_svg(artwork(content), decomposition_pivots={target: [20, 20]}, width=320, height=240)


if __name__ == '__main__':
    unittest.main()
