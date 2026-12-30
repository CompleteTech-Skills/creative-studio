"""Solved-pose mobility diagnostics for rigid CAD mate graphs."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import opencad_mates_mobility as mobility


def fixture():
    parts = ('ground', 'shaft')
    sets = [dict(schema_version=1, kind='cad-datum-set', part_id=part, datums=[
        dict(id='axis', type='axis', point_m=[0, 0, 0], direction=[0, 0, 1]),
        dict(id='face', type='plane', point_m=[0, 0, 0], direction=[0, 0, 1]),
        dict(id='side', type='plane', point_m=[0, 0, 0], direction=[1, 0, 0]),
    ]) for part in parts]
    graph = dict(schema_version=1, kind='cad-mate-graph', grounded_part_id='ground', mates=[
        dict(type='coaxial', part_a='ground', datum_a='axis',
             part_b='shaft', datum_b='axis'),
        dict(type='coplanar', part_a='ground', datum_a='face',
             part_b='shaft', datum_b='face'),
    ])
    poses = {
        'ground': dict(translation=[0, 0, 0], quaternion=[0, 0, 0, 1]),
        'shaft': dict(translation=[0, 0, 0], quaternion=[0, 0, 0, 1]),
    }
    return sets, graph, poses


class MateMobilityTest(unittest.TestCase):
    def test_coaxial_shaft_keeps_one_rotation(self):
        sets, graph, poses = fixture()
        result = mobility.analyze_mobility(graph, sets, poses)
        self.assertEqual(result['numerical_rank'], 5)
        self.assertEqual(result['nullity'], 1)
        self.assertEqual(result['topological_mobility'], 1)
        self.assertGreater(len(result['singular_values']), 0)
        self.assertGreater(result['tolerance'], 0)

    def test_coplanar_lock_and_duplicate_mates(self):
        sets, graph, poses = fixture()
        graph['mates'].append(dict(type='coplanar', part_a='ground', datum_a='side',
                                   part_b='shaft', datum_b='side'))
        locked = mobility.analyze_mobility(graph, sets, poses)
        self.assertEqual(locked['nullity'], 0)
        self.assertEqual(locked['numerical_rank'], 6)

        # A repeated coaxial mate must not be mistaken for a new independent
        # constraint group, even though its vector residual rows are repeated.
        graph['mates'].append(deepcopy(graph['mates'][0]))
        duplicate = mobility.analyze_mobility(graph, sets, poses)
        self.assertEqual(duplicate['numerical_rank'], 6)
        self.assertEqual(duplicate['nullity'], 0)
        self.assertEqual(len(duplicate['redundant_mate_groups']), 1)

    def test_result_is_invariant_to_part_and_mate_order(self):
        sets, graph, poses = fixture()
        first = mobility.analyze_mobility(graph, sets, poses)
        sets.reverse()
        graph['mates'].reverse()
        second = mobility.analyze_mobility(graph, sets, poses)
        self.assertEqual(first['numerical_rank'], second['numerical_rank'])
        self.assertEqual(first['nullity'], second['nullity'])
        np.testing.assert_allclose(first['singular_values'], second['singular_values'],
                                   rtol=1e-10, atol=1e-12)

    def test_rejects_unsolved_pose(self):
        sets, graph, poses = fixture()
        poses['shaft']['translation'] = [0.1, 0, 0]
        with self.assertRaisesRegex(ValueError, 'solved|residual|converged'):
            mobility.analyze_mobility(graph, sets, poses)

    def test_bounds_jacobian_before_allocation(self):
        sets, graph, poses = fixture()
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            mobility.analyze_mobility(graph, sets, poses, max_jacobian_elements=1)


if __name__ == '__main__':
    unittest.main()
