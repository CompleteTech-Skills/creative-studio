"""Bounded native triangle intersection diagnostics."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh
from model3d_intersections import analyze_self_intersections


def mesh(positions, triangles, name='fixture'):
    return Mesh(name, np.asarray(positions, dtype=float), np.asarray(triangles, dtype=np.int64))


class Model3DIntersectionTests(unittest.TestCase):
    def test_closed_box_is_clean_and_does_not_mutate(self):
        from model3d_primitives import primitive
        native = primitive('box', name='box', normal_mode='flat').geometry().meshes[0]
        positions, triangles = native.positions.copy(), native.triangles.copy()
        report = analyze_self_intersections(native)
        self.assertEqual(report['status'], 'clean')
        self.assertEqual(report['intersections'], [])
        np.testing.assert_array_equal(native.positions, positions)
        np.testing.assert_array_equal(native.triangles, triangles)

    def test_crossing_shells_report_stable_pairs_and_local_evidence(self):
        value = mesh([[-1, 0, 0], [1, 0, 0], [0, 1, 0],
                      [0, .25, -1], [0, .25, 1], [0, -.5, 0]], [[0, 1, 2], [3, 4, 5]])
        first, second = analyze_self_intersections(value), analyze_self_intersections(value)
        self.assertEqual(first, second)
        self.assertEqual(first['status'], 'intersections')
        hit = first['intersections'][0]
        self.assertEqual(hit['faces'], [0, 1])
        self.assertEqual(hit['evidence']['kind'], 'crossing')
        self.assertGreaterEqual(len(hit['evidence']['points']), 2)
        self.assertTrue(all(len(point) == 3 for point in hit['evidence']['points']))

    def test_adjacent_faces_sharing_edges_and_vertices_are_clean(self):
        value = mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]],
                     [[0, 1, 2], [1, 0, 3], [0, 1, 4]])
        self.assertEqual(analyze_self_intersections(value)['status'], 'clean')

    def test_overlapping_aabbs_without_triangle_crossing_are_narrow_phase_rejected(self):
        value = mesh([[0, 0, 0], [2, 0, 0], [0, 2, 0],
                      [1.5, 1.5, -1], [1.5, 2, 1], [2, 1.5, 1]], [[0, 1, 2], [3, 4, 5]])
        report = analyze_self_intersections(value)
        self.assertEqual(report['status'], 'clean')
        self.assertEqual(report['statistics']['candidate_pairs'], 1)
        self.assertEqual(report['statistics']['tested_pairs'], 1)

    def test_crossing_survives_scale_and_translation(self):
        points = np.array([[-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, .25, -1], [0, .25, 1], [0, -.5, 0]])
        base = analyze_self_intersections(mesh(points, [[0, 1, 2], [3, 4, 5]]))
        for scale, shift in ((1e-5, np.zeros(3)), (1e5, np.array([1e7, -2e7, 4e7]))):
            with self.subTest(scale=scale):
                report = analyze_self_intersections(mesh(points * scale + shift, [[0, 1, 2], [3, 4, 5]]))
                self.assertEqual(report['status'], 'intersections')
                self.assertEqual([h['faces'] for h in report['intersections']], [h['faces'] for h in base['intersections']])

    def test_exhausted_budget_and_coplanar_case_are_incomplete(self):
        value = mesh([[0, 0, 0], [2, 0, 0], [0, 2, 0],
                      [1.5, 1.5, -.5], [1.5, 2, .5], [2, 1.5, .5]], [[0, 1, 2], [3, 4, 5]])
        report = analyze_self_intersections(value, max_candidate_pairs=0)
        self.assertEqual(report['status'], 'incomplete')
        self.assertEqual(report['unresolved'][0]['reason'], 'budget_exhausted')
        self.assertTrue(report['statistics']['budget_exhausted'])
        coplanar = mesh([[0, 0, 0], [2, 0, 0], [0, 2, 0], [.2, .2, 0], [1, .2, 0], [.2, 1, 0]], [[0, 1, 2], [3, 4, 5]])
        report = analyze_self_intersections(coplanar)
        self.assertEqual(report['status'], 'incomplete')
        self.assertEqual(report['unresolved'][0]['reason'], 'coplanar_ambiguous')

    def test_degenerate_face_is_explicitly_unresolved(self):
        value = mesh([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]])
        report = analyze_self_intersections(value)
        self.assertEqual(report['status'], 'incomplete')
        self.assertEqual(report['unresolved'], [{'faces': [0], 'reason': 'degenerate_face'}])

    def test_bvh_pruning_matches_brute_force(self):
        points, triangles = [], []
        for i in range(12):
            x, offset = i * 4.0, len(points)
            points.extend([[x, 0, 0], [x + 1, 0, 0], [x, 1, 0]])
            triangles.append([offset, offset + 1, offset + 2])
        value = mesh(points, triangles)
        pruned = analyze_self_intersections(value)
        brute = analyze_self_intersections(value, max_candidate_pairs=100_000, use_aabb_pruning=False)
        self.assertEqual(pruned['intersections'], brute['intersections'])
        self.assertEqual(pruned['unresolved'], brute['unresolved'])
        self.assertLess(pruned['statistics']['tested_pairs'], brute['statistics']['tested_pairs'])


if __name__ == '__main__':
    unittest.main()
