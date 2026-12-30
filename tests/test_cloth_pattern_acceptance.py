"""Acceptance checks for a small two-panel sewing pattern mesh."""
from copy import deepcopy
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

from cloth_pattern_acceptance import check_mesh
from cloth_pattern_contracts import validate_contract
from cloth_pattern_mesh import mesh_pattern
from test_cloth_pattern_contracts import panel, pattern, seam


def two_panel_mesh():
    front = panel('front', [[0, 0], [0.04, 0], [0.04, 0.04], [0, 0.04]])
    back = panel('back', [[0, 0], [0.04, 0], [0.04, 0.04], [0, 0.04]])
    back['placement']['translation_m'] = [0.02, 0, 0]
    value = pattern(front, back, seams=[seam('side', 'front', 1, 'back', 3)])
    validate_contract(value)
    mesh = mesh_pattern(value)
    # Stitch correspondence is retained before welding. Give it an explicit
    # nonzero rest gap even though the sampler returns coincident pattern edges.
    mesh['stitch_pairs'] = [(a, b, 0.02) for a, b, _rest in mesh['stitch_pairs']]
    return mesh


class ClothPatternAcceptanceTests(unittest.TestCase):
    def test_mesh_checks_uvs_triangles_and_reports_missing_evaluated_samples(self):
        mesh = two_panel_mesh()

        result = check_mesh(mesh)

        self.assertEqual(result['status'], 'missing_samples')
        self.assertEqual(result['vertex_count'], len(mesh['positions']))
        self.assertIsNone(result['max_stitch_residual_m'])
        self.assertEqual(result['offending_vertices'], [])
        self.assertTrue(any('evaluated positions missing' in issue.lower() for issue in result['issues']))

    def test_matching_positions_and_exact_one_millimeter_residual(self):
        mesh = two_panel_mesh()
        self.assertTrue(mesh['stitch_pairs'])
        self.assertGreater(mesh['stitch_pairs'][0][2], 0)

        matching = [(x, y, 0.0) for x, y in mesh['pattern_coordinates']]
        # Place the back panel as an intact translated panel, independently of
        # mesh positions, so its corresponding edge stays 0.02 m from front.
        back = mesh['panels']['back']
        for index in range(back['offset'], back['offset'] + back['count']):
            x, y, z = matching[index]
            matching[index] = (x + 0.02, y, z)
        good = check_mesh(mesh, matching)
        self.assertEqual(good['status'], 'ok')
        self.assertAlmostEqual(good['max_stitch_residual_m'], 0.0, places=12)
        self.assertEqual(good['offending_vertices'], [])

        # Extend the separated panel's seam point by exactly the documented tolerance.
        at_limit = list(matching)
        a, b, rest = mesh['stitch_pairs'][0]
        at_limit[b] = (at_limit[b][0] + 0.001, at_limit[b][1], at_limit[b][2])
        boundary = check_mesh(mesh, at_limit)
        self.assertAlmostEqual(boundary['max_stitch_residual_m'], 0.001, places=12)
        self.assertEqual(boundary['offending_vertices'], [])

        beyond = list(matching)
        beyond[b] = (beyond[b][0] + 0.00101, beyond[b][1], beyond[b][2])
        exceeded = check_mesh(mesh, beyond)
        self.assertGreater(exceeded['max_stitch_residual_m'], 0.001)
        self.assertIn(('back', b - mesh['panels']['back']['offset']), exceeded['offending_vertices'])

    def test_rejects_malformed_indices_and_collapsed_uvs(self):
        mesh = two_panel_mesh()
        bad_index = deepcopy(mesh)
        bad_index['panels']['front']['triangles'][0] = (0, 1, len(mesh['positions']) + 5)
        with self.assertRaises(ValueError):
            check_mesh(bad_index, mesh['positions'])

        collapsed_uv = deepcopy(mesh)
        collapsed_uv['texcoord_0'] = [(0.0, 0.0)] * len(mesh['texcoord_0'])
        with self.assertRaises(ValueError):
            check_mesh(collapsed_uv, mesh['positions'])

    def test_rejects_nonfinite_evaluated_coordinates(self):
        mesh = two_panel_mesh()
        positions = list(mesh['positions'])
        positions[0] = (math.nan, 0.0, 0.0)
        with self.assertRaises(ValueError):
            check_mesh(mesh, positions)


if __name__ == '__main__':
    unittest.main()
