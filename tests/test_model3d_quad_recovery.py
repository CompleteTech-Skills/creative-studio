"""Offline indexed-triangle cage recovery checks."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from rig_models import Mesh
from cad_feature_diag import extract_subd_quad_cage


def mesh(points, faces):
    return Mesh('fixture', np.array(points, dtype=float), np.array(faces, dtype=np.int64))


class QuadRecoveryTests(unittest.TestCase):
    def check_cage(self, obj, result):
        faces, creases = result
        self.assertEqual(sorted(i for _, ids in faces for i in ids), list(range(len(obj.triangles))))
        for loop, ids in faces:
            self.assertEqual(len(loop), len(ids) + 2)
            source_edges = {}
            for i in ids:
                tri = obj.triangles[i]
                for a, b in zip(tri, np.roll(tri, -1)):
                    edge = (int(a), int(b))
                    if edge[::-1] in source_edges:
                        del source_edges[edge[::-1]]
                    else:
                        source_edges[edge] = True
            self.assertEqual(set(zip(loop, loop[1:] + loop[:1])), set(source_edges))
        cage_edges = {tuple(sorted((a, b))) for loop, _ in faces for a, b in zip(loop, loop[1:] + loop[:1])}
        self.assertTrue(set(creases) <= cage_edges)
        self.assertEqual(creases, sorted(set(creases)))

    def test_box(self):
        p = [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)]
        quads = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
        obj = mesh(p, [t for a,b,c,d in quads for t in ((a,b,c),(a,c,d))])
        result = extract_subd_quad_cage(obj)
        self.check_cage(obj, result)
        self.assertEqual(len(result[0]), 6)
        self.assertTrue(all(len(loop) == 4 for loop, _ in result[0]))
        self.assertEqual(len(result[1]), 12)

    def test_noisy_patch_and_determinism(self):
        obj = mesh([(0,0,0),(1,0,0),(2,0,.001),(0,1,0),(1,1,0),(2,1,.001)],
                   [(0,1,4),(0,4,3),(1,2,5),(1,5,4)])
        result = extract_subd_quad_cage(obj)
        self.check_cage(obj, result)
        self.assertEqual(len(result[0]), 2)
        self.assertEqual(len(result[1]), 6)
        self.assertEqual(result, extract_subd_quad_cage(obj))

    def test_coplanarity_ranking_can_prefer_middle_pair(self):
        obj = mesh([(0,0,0),(1,0,.001),(2,0,0),(0,1,0),(1,1,-.001),(2,1,0)],
                   [(0,1,4),(0,4,3),(1,2,5),(1,5,4)])
        result = extract_subd_quad_cage(obj)
        self.check_cage(obj, result)
        self.assertEqual([ids for _, ids in result[0]], [(0,3), (1,), (2,)])

    def test_isolated_and_nonmanifold(self):
        obj = mesh([(0,0,0),(1,0,0),(0,1,0),(0,-1,0),(0,0,1),(4,0,0),(5,0,0),(4,1,0)],
                   [(0,1,2),(1,0,3),(0,1,4),(5,6,7)])
        result = extract_subd_quad_cage(obj)
        self.check_cage(obj, result)
        self.assertEqual(len(result[0]), 4)
        self.assertIn((0,1), result[1])

    def test_concave_and_inconsistent_winding_refused(self):
        for points, faces in [
            ([(0,0,0),(2,0,0),(.5,.2,0),(0,2,0)], [(0,1,2),(0,2,3)]),
            ([(0,0,0),(1,0,0),(1,1,0),(0,1,0)], [(0,1,2),(0,3,2)])]:
            obj = mesh(points, faces)
            result = extract_subd_quad_cage(obj)
            self.check_cage(obj, result)
            self.assertEqual(len(result[0]), 2)
            self.assertIn((0,2), result[1])

    def test_angle_limit_and_invalid_input(self):
        obj = mesh([(0,0,0),(1,0,0),(1,1,0),(0,1,.1)], [(0,1,2),(0,2,3)])
        self.assertEqual(len(extract_subd_quad_cage(obj, 1)[0]), 2)
        self.assertEqual(len(extract_subd_quad_cage(obj, 15)[0]), 1)
        for value in (-1, 91, float('nan'), True):
            with self.assertRaises((ValueError, TypeError)):
                extract_subd_quad_cage(obj, value)

    def test_distant_unused_vertex_does_not_change_local_geometry(self):
        for height, expected_faces in ((1, 2), (0, 1)):
            for distant in (False, True):
                with self.subTest(height=height, distant=distant):
                    points = [(0,0,0), (1,0,0), (1,1,height), (0,1,0)]
                    offset = int(distant)
                    if distant:
                        points.insert(0, (0, 0, 2**120))
                    obj = mesh(points, [(offset, offset+1, offset+2),
                                        (offset, offset+2, offset+3)])
                    result = extract_subd_quad_cage(obj)
                    self.check_cage(obj, result)
                    self.assertEqual(len(result[0]), expected_faces)
                    diagonal = (offset, offset+2)
                    self.assertEqual(diagonal in result[1], height == 1)


if __name__ == '__main__':
    unittest.main()
