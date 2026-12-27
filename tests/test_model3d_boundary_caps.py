"""Automatic conservative caps on native indexed meshes."""
import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from rig_models import Mesh
from model3d_topology import topology_report
from mesh_repair_holes import fill_holes
from rig_errors import RigError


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

    def test_flat_rim_with_collinear_cap_start_is_skipped(self):
        mesh = box()
        mesh.positions = np.vstack((mesh.positions, [1, .5, 1]))
        mesh.attributes['TEXCOORD_0'] = np.vstack((mesh.attributes['TEXCOORD_0'], [11, 12]))
        mesh.triangles[5] = [1, 6, 8]
        mesh.triangles = np.vstack((mesh.triangles, [1, 8, 5]))
        original = mesh.triangles.copy()

        result, report = fill_holes(mesh)

        self.assertEqual(report['filled'], [])
        self.assertEqual(report['skipped'], [{
            'boundary': [4, 7, 6, 8, 5],
            'reason': 'Boundary has collinear starting vertices.',
        }])
        np.testing.assert_array_equal(result.triangles, original)
        np.testing.assert_array_equal(mesh.triangles, original)

    def test_attribute_restrictions_are_reported(self):
        mesh = box(); mesh.morphs = {'shape': {'POSITION': np.zeros((8,3))}}
        result, report = fill_holes(mesh)
        self.assertIn('morph', report['skipped'][0]['reason'].lower())
        np.testing.assert_array_equal(result.triangles, mesh.triangles)

    def test_area_limit_uses_exact_coordinates_and_area(self):
        cases = [(box().positions.astype(np.int64) * 100000001, 10000000200000000),
                 (box().positions * 1e-200, 0)]
        if np.finfo(np.longdouble).nmant > 53:
            positions = box().positions.astype(np.longdouble)
            positions[:, :2] += np.longdouble(2) ** 53
            cases.append((positions, 0))
        for positions, limit in cases:
            with self.subTest(dtype=positions.dtype, limit=limit):
                mesh = box(); mesh.positions = positions
                result, report = fill_holes(mesh, max_hole_area=limit)
                self.assertEqual(report['filled'], [])
                self.assertEqual(report['skipped'][0]['reason'], 'area_limit')
                np.testing.assert_array_equal(result.triangles, mesh.triangles)

    def test_normal_regeneration_failure_is_reported(self):
        mesh = box()
        mesh.positions = np.vstack((mesh.positions, [[.5, .5, .5]]))
        mesh.attributes['TEXCOORD_0'] = np.vstack((mesh.attributes['TEXCOORD_0'], [[0, 0]]))
        mesh.attributes['NORMAL'] = np.tile([0., 0., 1.], (9, 1))
        original = copy.deepcopy(mesh)
        result, report = fill_holes(mesh)
        self.assertEqual(report['filled'], [])
        self.assertIn('Normals are undefined', report['skipped'][0]['reason'])
        for candidate in (mesh, result):
            np.testing.assert_array_equal(candidate.positions, original.positions)
            np.testing.assert_array_equal(candidate.triangles, original.triangles)
            for key in original.attributes:
                np.testing.assert_array_equal(candidate.attributes[key], original.attributes[key])

    def test_warped_narrow_rim_cannot_exceed_area_limit(self):
        mesh = box()
        scale = 2 ** 34
        mesh.positions *= [1, scale, scale]
        mesh.positions[4, 2] += 1
        result, report = fill_holes(mesh, max_hole_area=1.15 * scale)
        self.assertEqual(report['filled'], [])
        self.assertTrue(report['skipped'])
        np.testing.assert_array_equal(result.triangles, mesh.triangles)

    def test_output_budget_skips_later_cap_but_rejects_invalid_input(self):
        mesh = box(two=True)
        with patch.dict('model3d_topology.DEFAULT_LIMITS', {'memory_bytes': 25000}):
            result, report = fill_holes(mesh)
        self.assertEqual([x['boundary'] for x in report['filled']], [[0, 1, 2, 3]])
        self.assertEqual(report['skipped'][0]['boundary'], [4, 7, 6, 5])
        self.assertIn('memory budget', report['skipped'][0]['reason'])
        self.assertEqual(len(result.triangles), len(mesh.triangles) + 2)
        np.testing.assert_array_equal(result.triangles[:len(mesh.triangles)], mesh.triangles)
        with patch.dict('model3d_topology.DEFAULT_LIMITS', {'memory_bytes': 1000}):
            with self.assertRaises(RigError) as exc:
                fill_holes(mesh)
        self.assertEqual(exc.exception.report['code'], 'MODEL3D_TOPOLOGY_LIMIT')

    def test_many_components_bound_mesh_scans_and_seed_search(self):
        from model3d_topology import _edges

        count = 128
        points = np.tile([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], (count, 1))
        points[:, 0] += np.repeat(2 * np.arange(count), 3)
        triangles = np.arange(3 * count).reshape(count, 3)
        mesh = Mesh('separate', points, triangles[::-1].copy())
        searched = 0

        def count_min(*args):
            nonlocal searched
            if len(args) == 1 and isinstance(args[0], set):
                searched += len(args[0])
            return min(*args)

        with patch('mesh_repair_holes.min', count_min, create=True), \
             patch('model3d_topology._edges', wraps=_edges) as scans, \
             patch('mesh_repair_holes._CAP_WORK_LIMIT', 3 * 4 * count, create=True):
            result, report = fill_holes(mesh)
        with self.subTest('seed search'):
            self.assertLessEqual(searched, len(points))
        with self.subTest('initial topology and three rejected caps'):
            self.assertEqual(scans.call_count, 4)
        np.testing.assert_array_equal(result.triangles, mesh.triangles)
        self.assertEqual(report['filled'], [])
        skipped = report['skipped']
        self.assertEqual([entry['boundary'] for entry in skipped], triangles.tolist())
        for entry in skipped[:3]:
            self.assertIn('occupy', entry['reason'])
        for entry in skipped[3:]:
            self.assertEqual(entry['reason'], 'cap_work_limit')

    def test_successful_caps_charge_updated_mesh_size(self):
        mesh = box(two=True)
        # First scan costs 16 rows. The new triangles raise the next cost to 18.
        with patch('mesh_repair_holes._CAP_WORK_LIMIT', 32, create=True):
            result, report = fill_holes(mesh)
        self.assertEqual(len(result.triangles), 10)
        self.assertEqual(report['filled'][0]['boundary'], [0, 1, 2, 3])
        self.assertEqual(report['skipped'][0]['boundary'], [4, 7, 6, 5])
        self.assertEqual(report['skipped'][0]['reason'], 'cap_work_limit')
