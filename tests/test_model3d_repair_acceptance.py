"""Acceptance coverage for splitting a pinched vertex before capping holes."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from rig_models import Mesh
from model3d_topology import topology_report
from mesh_repair_manifold import split_pinched_vertices
from mesh_repair_holes import fill_holes


def fixture(large_hole=False):
    # The first tetrahedron lacks its area-0.5 base, opposite vertex 0.
    # The second closed tetrahedron touches it only at that same index.
    points = [[0, 0, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1],
              [-1, 0, -1], [0, -1, -1], [0, 0, -1]]
    faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2],
             [0, 5, 4], [0, 4, 6], [0, 6, 5], [4, 5, 6]]
    if large_hole:
        # A disconnected tetrahedron with a base of area 2.
        points += [[4, 0, -2], [6, 0, -2], [4, 2, -2], [4, 0, -1]]
        faces += [[7, 8, 10], [7, 10, 9], [8, 9, 10]]
    count = len(points)
    return Mesh('pinched', np.array(points, dtype=float), np.array(faces, dtype=np.int64),
                attributes={'TEXCOORD_0': np.arange(count * 2, dtype=float).reshape(count, 2)})


class RepairAcceptance(unittest.TestCase):
    def check_chain(self, large_hole):
        source = fixture(large_hole)
        original = copy.deepcopy(source)
        split, count = split_pinched_vertices(source)
        self.assertEqual(count, 1)
        duplicate = len(source.positions)
        self.assertTrue(all(0 in tri for tri in split.triangles[:3]))
        self.assertTrue(all(duplicate in tri for tri in split.triangles[3:6]))
        self.assertFalse(any(0 in tri for tri in split.triangles[3:]))
        np.testing.assert_array_equal(split.positions[split.triangles], source.positions[source.triangles])
        np.testing.assert_array_equal(split.attributes['TEXCOORD_0'][split.triangles],
                                      source.attributes['TEXCOORD_0'][source.triangles])
        np.testing.assert_array_equal(split.positions[duplicate], source.positions[0])
        np.testing.assert_array_equal(split.attributes['TEXCOORD_0'][duplicate], source.attributes['TEXCOORD_0'][0])

        capped, report = fill_holes(split, max_hole_area=0.5)
        self.assertEqual(len(report['filled']), 1)
        self.assertEqual(set(report['filled'][0]['boundary']), {1, 2, 3})
        self.assertEqual(report['filled'][0]['area'], 0.5)
        self.assertEqual(len(capped.triangles), len(split.triangles) + 1)
        np.testing.assert_array_equal(capped.triangles[:len(split.triangles)], split.triangles)
        self.assertEqual(set(capped.triangles[-1]), {1, 2, 3})
        np.testing.assert_array_equal(capped.positions, split.positions)
        np.testing.assert_array_equal(capped.attributes['TEXCOORD_0'], split.attributes['TEXCOORD_0'])
        topology = topology_report(capped)
        self.assertEqual(topology['nonmanifold_edges'], [])
        if large_hole:
            self.assertEqual(len(report['skipped']), 1)
            self.assertEqual(report['skipped'][0]['reason'], 'area_limit')
            self.assertEqual(report['skipped'][0]['area'], 2.0)
            self.assertEqual(set(report['skipped'][0]['boundary']), {7, 8, 9})
            self.assertEqual({tuple(edge) for edge in topology['boundary_edges']},
                             {(7, 8), (7, 9), (8, 9)})
        else:
            self.assertEqual(report['skipped'], [])
            self.assertEqual(topology['boundary_edges'], [])
        np.testing.assert_array_equal(source.positions, original.positions)
        np.testing.assert_array_equal(source.triangles, original.triangles)
        np.testing.assert_array_equal(source.attributes['TEXCOORD_0'], original.attributes['TEXCOORD_0'])
        split_again, count_again = split_pinched_vertices(source)
        capped_again, report_again = fill_holes(split_again, max_hole_area=0.5)
        self.assertEqual(count_again, count)
        self.assertEqual(report_again, report)
        np.testing.assert_array_equal(split_again.triangles, split.triangles)
        np.testing.assert_array_equal(capped_again.triangles, capped.triangles)

    def test_punctured_shell_and_closed_shell(self):
        self.check_chain(False)

    def test_larger_opening_stays_open(self):
        self.check_chain(True)


if __name__ == '__main__':
    unittest.main()
