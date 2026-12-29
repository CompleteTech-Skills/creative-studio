import sys
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from rig_errors import RigError
from rig_models import Mesh
from model3d_topology import topology_report
from mesh_repair_manifold import split_pinched_vertices


def mesh(points, faces):
    return Mesh('fixture', np.array(points, dtype=float), np.array(faces, dtype=np.int64))


def assert_connected_fans(test, result):
    edges = defaultdict(list)
    incidents = defaultdict(set)
    for face, tri in enumerate(result.triangles):
        for v in tri:
            incidents[int(v)].add(face)
        for i in range(3):
            edges[tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3]))))].append(face)
    for vertex, faces in incidents.items():
        seen = {next(iter(faces))}
        while True:
            expanded = set(seen)
            for edge, refs in edges.items():
                if vertex in edge and len(refs) == 2 and seen.intersection(refs):
                    expanded.update(refs)
            if expanded == seen:
                break
            seen = expanded
        test.assertEqual(seen, faces)


class PinchedVertexTests(unittest.TestCase):
    def verify(self, source, splits):
        result, count = split_pinched_vertices(source)
        self.assertEqual(count, splits)
        self.assertEqual(topology_report(result)['nonmanifold_edges'], [])
        self.assertEqual(topology_report(result)['degenerate_faces'], [])
        assert_connected_fans(self, result)
        np.testing.assert_array_equal(result.positions[result.triangles], source.positions[source.triangles])
        again, count = split_pinched_vertices(result)
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(again.triangles, result.triangles)
        return result

    def test_bowtie_and_stable_order(self):
        source = mesh([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]], [[0,1,2],[0,3,4]])
        result = self.verify(source, 1)
        np.testing.assert_array_equal(result.triangles, [[0,1,2],[5,3,4]])
        np.testing.assert_array_equal(source.triangles, [[0,1,2],[0,3,4]])

    def test_two_closed_shells_touching_at_one_index(self):
        source = mesh([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,-1]],
                      [[0,2,1],[0,1,3],[0,3,2],[1,2,3], [0,5,4],[0,4,6],[0,6,5],[4,5,6]])
        result = self.verify(source, 1)
        self.assertEqual(topology_report(result)['boundary_edges'], [])

    def test_open_fan(self):
        source = mesh([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]], [[0,1,2],[0,2,3],[0,3,4]])
        self.verify(source, 0)

    def test_attributes_and_morphs_are_copied(self):
        source = mesh([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]], [[0,1,2],[0,3,4]])
        source.material = 3
        source.attributes = {'TEXCOORD_0': np.arange(10, dtype=float).reshape(5,2), 'NORMAL': np.tile([0.,0.,1.], (5,1)), 'TANGENT': np.tile([1.,0.,0.,1.], (5,1))}
        source.morphs = {'smile': {'POSITION': np.arange(15, dtype=float).reshape(5,3), 'NORMAL': np.zeros((5,3)), 'TANGENT': np.zeros((5,3))}}
        source.morph_defaults = {'smile': .5}
        result = self.verify(source, 1)
        self.assertEqual(result.material, 3)
        self.assertEqual(result.morph_defaults, source.morph_defaults)
        for key in source.attributes:
            np.testing.assert_array_equal(result.attributes[key][result.triangles], source.attributes[key][source.triangles])
        for key in source.morphs['smile']:
            np.testing.assert_array_equal(result.morphs['smile'][key][result.triangles], source.morphs['smile'][key][source.triangles])
        result.morph_defaults['smile'] = 1
        self.assertEqual(source.morph_defaults['smile'], .5)

    def test_output_limit_checked_before_copy(self):
        source = mesh([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]], [[0,1,2],[0,3,4]])
        with mock.patch('mesh_repair_manifold._select') as select:
            with self.assertRaises(RigError) as error:
                split_pinched_vertices(source, limits={'vertices': 5})
            self.assertEqual(error.exception.report['code'], 'MODEL3D_TOPOLOGY_LIMIT')
            select.assert_not_called()


if __name__ == '__main__':
    unittest.main()
