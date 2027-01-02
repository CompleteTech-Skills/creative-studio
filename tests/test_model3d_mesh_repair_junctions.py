import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from rig_errors import RigError
from rig_models import Mesh
from model3d_topology import topology_report
from mesh_repair_manifold import split_t_junctions


def mesh(points, faces, *, attributes=None):
    return Mesh('junction-fixture', np.asarray(points, dtype=float),
                np.asarray(faces, dtype=np.int64), attributes=attributes or {})


class TJunctionRepairTests(unittest.TestCase):
    def assert_repaired(self, source, count, tolerance):
        original_positions = source.positions.copy()
        original_triangles = source.triangles.copy()
        result, report = split_t_junctions(source, tolerance=tolerance)
        self.assertIsNot(result, source)
        self.assertEqual(report['split_count'], count)
        self.assertLessEqual(report['max_displacement'], tolerance)
        topology = topology_report(result)
        self.assertEqual(topology['nonmanifold_edges'], [])
        self.assertEqual(topology['degenerate_faces'], [])
        np.testing.assert_array_equal(source.positions, original_positions)
        np.testing.assert_array_equal(source.triangles, original_triangles)
        return result, report

    def test_one_junction_splits_incident_face_and_keeps_winding(self):
        # P is an existing vertex lying on the unrelated A-B edge.
        source = mesh([[0, 0, 0], [2, 0, 0], [0, 2, 0],
                       [1, 0, 0], [1, -1, 0], [2, -1, 0]],
                      [[0, 1, 2], [3, 4, 5]])
        result, _ = self.assert_repaired(source, 1, 0.0)
        self.assertEqual(len(result.triangles), 3)
        # The two replacement triangles retain the original face's orientation.
        def signed_area(triangle):
            a, b, c = result.positions[triangle]
            return np.cross(b - a, c - a)[2]
        self.assertGreater(signed_area(result.triangles[0]), 0)
        self.assertGreater(signed_area(result.triangles[1]), 0)
        self.assertTrue(any(3 in triangle for triangle in result.triangles[:2]))

    def test_two_junctions_on_one_edge_are_processed_in_stable_order(self):
        source = mesh([[0, 0, 0], [3, 0, 0], [0, 2, 0],
                       [2, 0, 0], [1, 0, 0], [1, -1, 0], [2, -1, 0]],
                      [[0, 1, 2], [3, 5, 6], [4, 6, 5]])
        result, _ = self.assert_repaired(source, 2, 0.0)
        self.assertEqual(len(result.triangles), 5)
        # Edge points are ordered by their projection parameter, independent of
        # the order of source vertices (vertex 4 precedes vertex 3 on edge 0-1).
        fan = [tuple(int(v) for v in triangle) for triangle in result.triangles[:3]]
        self.assertEqual(fan, [(0, 4, 2), (4, 3, 2), (3, 1, 2)])

    def test_junctions_on_two_edges_of_one_face_are_both_retriangulated(self):
        source = mesh([[0, 0, 0], [2, 0, 0], [0, 2, 0],
                       [1, 0, 0], [1, 1, 0],
                       [1, -1, 0], [2, -1, 0], [2, 1, 0],
                       [0, 2, 0]],
                      [[0, 1, 2], [3, 5, 6], [4, 7, 8]])
        result, _ = self.assert_repaired(source, 2, 0.0)
        self.assertEqual(len(result.triangles), 5)
        for edge in ((0, 3), (3, 1), (1, 4), (4, 2)):
            self.assertTrue(any(set(edge).issubset(set(map(int, tri))) for tri in result.triangles[:3]))

    def test_exact_tolerance_is_inclusive_and_just_outside_is_untouched(self):
        exact = mesh([[0, 0, 0], [2, 0, 0], [0, 2, 0],
                      [1, 0.1, 0], [1, -1, 0], [2, -1, 0]],
                     [[0, 1, 2], [3, 4, 5]])
        result, report = self.assert_repaired(exact, 1, 0.1)
        self.assertAlmostEqual(report['max_displacement'], 0.1)
        outside = mesh([[0, 0, 0], [2, 0, 0], [0, 2, 0],
                        [1, 0.100001, 0], [1, -1, 0], [2, -1, 0]],
                       [[0, 1, 2], [3, 4, 5]])
        result, report = split_t_junctions(outside, tolerance=0.1)
        self.assertEqual(report['split_count'], 0)
        np.testing.assert_array_equal(result.triangles, outside.triangles)

    def test_uv_seam_that_disagrees_with_edge_interpolation_is_rejected(self):
        points = [[0, 0, 0], [2, 0, 0], [0, 2, 0],
                  [1, 0, 0], [1, -1, 0], [2, -1, 0]]
        uv = [[0, 0], [1, 0], [0, 1], [0.9, 0.5], [0, 0], [1, 1]]
        source = mesh(points, [[0, 1, 2], [3, 4, 5]],
                      attributes={'TEXCOORD_0': np.asarray(uv, dtype=float)})
        with self.assertRaises(RigError):
            split_t_junctions(source, tolerance=0.0)

    def test_two_geometric_edge_candidates_are_ambiguous(self):
        source = mesh([[0, 0, 0], [2, 0, 0], [0, 1, 0],
                       [0, 0.0002, 0], [2, 0.0002, 0], [2, 1, 0],
                       [1, 0.0001, 0], [1, -1, 0], [2, -1, 0]],
                      [[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        with self.assertRaises(RigError):
            split_t_junctions(source, tolerance=0.001)

    def test_candidate_budget_is_checked_before_output_selection(self):
        source = mesh([[0, 0, 0], [2, 0, 0], [0, 2, 0],
                       [1, 0, 0], [1, -1, 0], [2, -1, 0]],
                      [[0, 1, 2], [3, 4, 5]])
        positions, triangles = source.positions.copy(), source.triangles.copy()
        with self.assertRaises(RigError):
            split_t_junctions(source, tolerance=0.0, max_candidates=0)
        np.testing.assert_array_equal(source.positions, positions)
        np.testing.assert_array_equal(source.triangles, triangles)


if __name__ == '__main__':
    unittest.main()
