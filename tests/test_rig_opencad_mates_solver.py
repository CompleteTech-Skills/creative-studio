"""Numeric mate solver behavior and input preservation."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import opencad_mates_solver as solver


def fixture():
    parts = ('shaft', 'flange', 'bracket', 'spacer')
    sets = [dict(schema_version=1, kind='cad-datum-set', part_id=p, datums=[
        dict(id='axis', type='axis', point_m=[0, 0, 0], direction=[0, 0, 1]),
        dict(id='face', type='plane', point_m=[0, 0, 0], direction=[0, 0, 1])]) for p in parts]
    mates = []
    for i, part in enumerate(parts[1:], 1):
        mates.extend([dict(type='coaxial', part_a='shaft', datum_a='axis', part_b=part, datum_b='axis'),
                      dict(type='coplanar', part_a='shaft', datum_a='face', part_b=part, datum_b='face', offset_m=0.02*i)])
    graph = dict(schema_version=1, kind='cad-mate-graph', grounded_part_id='shaft', mates=mates)
    poses = {p: dict(translation=[0.03*i, -0.02*i, 0.04*i], quaternion=[0.15, -0.1, 0.2, 0.96]) for i, p in enumerate(parts)}
    poses['shaft'] = dict(translation=[0, 0, 0], quaternion=[0, 0, 0, 1])
    return sets, graph, poses


class MateSolverTest(unittest.TestCase):
    def test_assembly_and_order(self):
        sets, graph, poses = fixture()
        original = deepcopy((sets, graph, poses))
        result = solver.solve_mates(graph, sets, poses)
        self.assertEqual(result['diagnostic'], 'CONVERGED')
        self.assertEqual(result['transforms']['shaft'], poses['shaft'])
        for residual in result['residuals']:
            self.assertLessEqual(residual['position_m'], 1e-5)
            self.assertLessEqual(residual['angle_rad'], 1e-4)
        sets.reverse(); graph['mates'].reverse()
        shuffled = solver.solve_mates(graph, sets, poses)
        for part in poses:
            np.testing.assert_allclose(result['transforms'][part]['translation'], shuffled['transforms'][part]['translation'], atol=1e-9)
            np.testing.assert_allclose(result['transforms'][part]['quaternion'], shuffled['transforms'][part]['quaternion'], atol=1e-9)
        sets.reverse(); graph['mates'].reverse()
        self.assertEqual((sets, graph, poses), original)
        vector, details = solver.mate_residuals(graph, sets, result['transforms'])
        self.assertEqual(len(details), len(graph['mates']))
        self.assertLess(np.linalg.norm(vector), 1e-4)

    def test_conflict_and_limit(self):
        sets, graph, poses = fixture()
        graph['mates'].append(dict(graph['mates'][1], offset_m=0.2))
        result = solver.solve_mates(graph, sets, poses)
        self.assertEqual(result['diagnostic'], 'CONFLICTING_MATES')
        self.assertEqual(solver.solve_mates(graph, sets, poses, max_iterations=0)['diagnostic'], 'ITERATION_LIMIT')

    def test_antiparallel_start_and_free_axis(self):
        sets, graph, poses = fixture()
        graph['mates'] = graph['mates'][:2]
        poses['flange']['quaternion'] = [1, 0, 0, 0]
        untouched = deepcopy(poses['spacer'])
        result = solver.solve_mates(graph, sets, poses)
        self.assertEqual(result['diagnostic'], 'CONVERGED')
        np.testing.assert_allclose(result['transforms']['spacer']['translation'], untouched['translation'])
        self.assertTrue(all(r['angle_rad'] < 1e-4 for r in result['residuals']))

    def test_near_antiparallel_mates_converge(self):
        for mate_type in ('coplanar', 'coaxial', 'concentric'):
            for ground_b in (False, True):
                for gap in (7.5e-7, 1e-8):
                    with self.subTest(mate_type=mate_type, ground_b=ground_b, gap=gap):
                        sets, graph, poses = fixture()
                        mate = dict(graph['mates'][1 if mate_type == 'coplanar' else 0], type=mate_type)
                        mate.pop('offset_m', None)
                        graph['mates'] = [mate]
                        if ground_b:
                            graph['grounded_part_id'] = 'flange'
                        poses['shaft'] = dict(translation=[0, 0, 0], quaternion=[0, 0, 0, 1])
                        poses['flange'] = dict(translation=[0, 0, 0], quaternion=[math.cos(gap/2), 0, 0, math.sin(gap/2)])
                        result = solver.solve_mates(graph, sets, poses)
                        self.assertEqual(result['diagnostic'], 'CONVERGED')
                        self.assertLessEqual(result['residuals'][0]['angle_rad'], 1e-4)

    def test_small_plane_error_is_corrected(self):
        sets, graph, poses = fixture()
        graph['mates'] = [dict(graph['mates'][1], offset_m=0)]
        poses['flange'] = dict(translation=[0, 0, 5e-11], quaternion=[0, 0, 0, 1])
        result = solver.solve_mates(graph, sets, poses, position_tolerance=1e-12)
        self.assertEqual(result['diagnostic'], 'CONVERGED')
        self.assertLessEqual(result['residuals'][0]['position_m'], 1e-12)

    def test_nearly_parallel_planes_with_opposite_offsets(self):
        sets, graph, poses = fixture()
        poses['flange'] = deepcopy(poses['shaft'])
        graph['mates'] = []
        for name, sign in (('left', -1), ('right', 1)):
            normal = [sign * 1e-4, 0, math.sqrt(1 - 1e-8)]
            for part in sets[:2]:
                part['datums'].append(dict(id=name, type='plane', point_m=[0, 0, 0], direction=normal))
            graph['mates'].append(dict(type='coplanar', part_a='shaft', datum_a=name,
                                       part_b='flange', datum_b=name, offset_m=sign * 2e-8))

        result = solver.solve_mates(graph, sets, poses, position_tolerance=1e-8)
        self.assertEqual(result['diagnostic'], 'CONVERGED')
        self.assertTrue(all(r['position_m'] <= 1e-8 for r in result['residuals']))
        np.testing.assert_allclose(result['transforms']['flange']['translation'], [2e-4, 0, 0], atol=1e-12)

    def test_near_unit_axes_keep_axial_motion_free(self):
        sets, graph, poses = fixture()
        sets[0]['datums'].append(dict(id='point', type='point', point_m=[0, 0, 0]))
        for mate_type in ('coaxial', 'concentric'):
            with self.subTest(mate_type=mate_type):
                graph['mates'] = [dict(graph['mates'][0], type=mate_type)]
                sets[0]['datums'][0]['direction'] = [0, 0, 1.0000000005]
                poses['flange'] = dict(translation=[0, 0, 1], quaternion=[0, 0, 0, 1])
                vector, details = solver.mate_residuals(graph, sets, poses)
                self.assertLess(details[0]['position_m'], 1e-12)
                result = solver.solve_mates(graph, sets, poses, position_tolerance=1e-10)
                self.assertEqual(result['diagnostic'], 'CONVERGED')
                np.testing.assert_allclose(result['transforms']['flange']['translation'], [0, 0, 1], atol=1e-12)

    def test_flip_and_unsupported(self):
        sets, graph, poses = fixture()
        graph['mates'] = [dict(graph['mates'][1], flip_normal=True)]
        poses['flange']['quaternion'] = [1, 0, 0, 0]
        result = solver.solve_mates(graph, sets, poses)
        self.assertEqual(result['diagnostic'], 'CONVERGED')
        self.assertLess(result['residuals'][0]['angle_rad'], 1e-4)
        graph['mates'][0]['type'] = 'distance_offset'
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            solver.solve_mates(graph, sets, poses)


if __name__ == '__main__':
    unittest.main()
