"""Automatic conservative caps on native indexed meshes."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from rig_models import Mesh
from model3d_topology import topology_report
from mesh_repair_holes import fill_holes


def box(two=False):
    p = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                  [0,0,1],[1,0,1],[1,1,1],[0,1,1]], float)
    t = np.array([[0,2,1],[0,3,2],[0,1,5],[0,5,4],[1,2,6],[1,6,5],
                  [2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    return Mesh('box', p, t[2:] if two else t,
                attributes={'TEXCOORD_0': np.arange(16, dtype=float).reshape(8, 2)})


class BoundaryCaps(unittest.TestCase):
    def test_cap_and_preserve_input(self):
        mesh = box(); original = copy.deepcopy(mesh)
        result, report = fill_holes(mesh)
        self.assertEqual(len(report['filled']), 1)
        self.assertEqual(report['skipped'], [])
        for key in ('boundary_edges', 'nonmanifold_edges', 'inconsistent_edges'):
            self.assertEqual(topology_report(result)[key], [])
        np.testing.assert_array_equal(result.triangles[:len(mesh.triangles)], original.triangles)
        np.testing.assert_array_equal(result.positions, original.positions)
        np.testing.assert_array_equal(result.attributes['TEXCOORD_0'], original.attributes['TEXCOORD_0'])
        np.testing.assert_array_equal(mesh.triangles, original.triangles)
        volume = sum(np.dot(result.positions[a], np.cross(result.positions[b], result.positions[c]))
                     for a, b, c in result.triangles) / 6
        self.assertAlmostEqual(volume, 1)

    def test_two_loops_are_separate_and_deterministic(self):
        mesh = box(two=True)
        result, report = fill_holes(mesh)
        self.assertEqual([x['boundary'] for x in report['filled']], [[0,1,2,3], [4,7,6,5]])
        self.assertEqual(topology_report(result)['boundary_edges'], [])
        self.assertEqual(topology_report(result)['inconsistent_edges'], [])
        self.assertEqual(report, fill_holes(mesh)[1])

    def test_budgets_leave_opening(self):
        for kwargs, reason in (({'max_loop_edges': 3}, 'edge_limit'),
                               ({'max_hole_area': .99}, 'area_limit')):
            with self.subTest(kwargs=kwargs):
                mesh = box(); result, report = fill_holes(mesh, **kwargs)
                self.assertEqual(report['skipped'][0]['reason'], reason)
                np.testing.assert_array_equal(result.triangles, mesh.triangles)
                self.assertEqual(len(topology_report(result)['boundary_edges']), 4)
        self.assertEqual(len(fill_holes(box(), max_hole_area=1)[1]['filled']), 1)

    def test_branch_and_nonplanar_are_skipped(self):
        mesh = box(); mesh.triangles = np.concatenate((mesh.triangles, [[4,1,2]]))
        result, report = fill_holes(mesh)
        self.assertTrue(report['skipped'])
        np.testing.assert_array_equal(result.triangles, mesh.triangles)
        mesh = box(); mesh.positions[6,2] = 1.2
        result, report = fill_holes(mesh)
        self.assertIn('planar', report['skipped'][0]['reason'].lower())
        np.testing.assert_array_equal(result.triangles, mesh.triangles)

    def test_attribute_restrictions_are_reported(self):
        mesh = box(); mesh.morphs = {'shape': {'POSITION': np.zeros((8,3))}}
        result, report = fill_holes(mesh)
        self.assertIn('morph', report['skipped'][0]['reason'].lower())
        np.testing.assert_array_equal(result.triangles, mesh.triangles)
