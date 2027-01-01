import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_topology import split_normals_by_angle
from rig_models import Mesh
from rig_errors import RigError


def corners(mesh):
    return mesh.attributes['NORMAL'][mesh.triangles]


class SliverNormals(unittest.TestCase):
    def check_data(self, mesh, result):
        np.testing.assert_array_equal(result.positions[result.triangles], mesh.positions[mesh.triangles])
        np.testing.assert_array_equal(result.attributes['TEXCOORD_0'][result.triangles],
                                      mesh.attributes['TEXCOORD_0'][mesh.triangles])
        np.testing.assert_allclose(np.linalg.norm(result.attributes['NORMAL'], axis=1), 1)

    def walls(self, chain=False, angle=15):
        turn = np.radians(angle)
        ys = [0, 1, .7, .3] if chain else [0, 1, .5]
        points = [[0, y, 0] for y in ys] + [[1, 0, 0], [-np.cos(turn), 0, -np.sin(turn)]]
        a, b = len(ys), len(ys) + 1
        if chain:
            triangles = [[0, a, 1], [1, b, 2], [2, b, 3], [3, b, 0], [0, 1, 2], [0, 2, 3]]
        else:
            triangles = [[0, a, 1], [1, b, 2], [2, b, 0], [0, 1, 2]]
        p = np.array(points, float)
        return Mesh('walls', p, np.array(triangles), attributes={'TEXCOORD_0': p[:, :2].copy()})

    def test_five_points_and_chain(self):
        for chain in (False, True):
            with self.subTest(chain=chain):
                mesh = self.walls(chain)
                result = split_normals_by_angle(mesh, 30)
                self.check_data(mesh, result)
                n = corners(result)
                np.testing.assert_allclose(n[0, 0], n[3 if chain else 2, 2], atol=1e-12)
                np.testing.assert_allclose(n[0, 2], n[1, 0], atol=1e-12)

    def test_sharp_cap(self):
        mesh = self.walls(angle=90)
        result = split_normals_by_angle(mesh, 30)
        self.check_data(mesh, result)
        self.assertLess(np.dot(corners(result)[0, 0], corners(result)[2, 2]), .01)

    def test_split_cylinder_wall(self):
        count = 24
        p = [[np.cos(2*np.pi*i/count), y, np.sin(2*np.pi*i/count)]
             for i in range(count) for y in (0., 1.)]
        triangles = []
        for i in range(count):
            a, b = 2*i, 2*((i+1) % count)
            if i == 0:
                mid = len(p)
                p.append(((np.array(p[a]) + p[a+1])/2).tolist())
                triangles.extend([[a, b, mid], [mid, b, b+1], [mid, b+1, a+1], [a, a+1, mid]])
            else:
                triangles.extend([[a, b, b+1], [a, b+1, a+1]])
        p = np.array(p)
        mesh = Mesh('cylinder', p, np.array(triangles), attributes={'TEXCOORD_0': p[:, :2].copy()})
        result = split_normals_by_angle(mesh, 30)
        self.check_data(mesh, result)
        n = corners(result)
        np.testing.assert_allclose(n[0, 0], n[-2, 1], atol=1e-12)
        np.testing.assert_allclose(n[2, 2], n[-2, 2], atol=1e-12)

    def test_point_contact_and_coincident_shell_stay_separate(self):
        mesh = self.walls()
        # A separate copy of the right face has coincident positions but no
        # indexed connection to the sliver, and a different normal.
        extra = np.array([[0., 0, 0], [0., .5, 0], [-1., 0, .3]])
        mesh.positions = np.vstack((mesh.positions, extra))
        mesh.attributes['TEXCOORD_0'] = mesh.positions[:, :2].copy()
        mesh.triangles = np.vstack((mesh.triangles, [5, 7, 6]))
        result = split_normals_by_angle(mesh, 30)
        self.check_data(mesh, result)
        self.assertGreater(np.linalg.norm(corners(result)[0, 0] - corners(result)[4, 0]), .1)

        # Two sliver edges meet at a point only: no positive overlap.
        p = np.array([[0., 0, 0], [0, 1, 0], [0, 2, 0], [1, 0, 0], [-1, 0, -.2]])
        m = Mesh('point', p, np.array([[0, 3, 1], [1, 4, 2], [0, 1, 2]]),
                 attributes={'TEXCOORD_0': p[:, :2].copy()})
        out = split_normals_by_angle(m, 30)
        self.check_data(m, out)
        self.assertGreater(np.linalg.norm(corners(out)[0, 2] - corners(out)[1, 0]), .1)

    def test_sliver_work_is_bounded(self):
        mesh = self.walls()
        mesh.triangles = np.vstack((np.tile(mesh.triangles[:1], (100, 1)), mesh.triangles[3:]))
        with self.assertRaises(RigError) as error:
            split_normals_by_angle(mesh, 30)
        self.assertEqual(error.exception.report['code'], 'MODEL3D_TOPOLOGY_LIMIT')

    def test_clean_mesh_unchanged(self):
        mesh = self.walls()
        mesh.triangles = np.array([[0, 3, 1], [1, 4, 0]])
        result = split_normals_by_angle(mesh, 30)
        self.check_data(mesh, result)
        np.testing.assert_array_equal(result.triangles, mesh.triangles)
        expected = np.array([-np.sin(np.radians(15)), 0, 1 + np.cos(np.radians(15))])
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(corners(result)[0, 0], expected, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
