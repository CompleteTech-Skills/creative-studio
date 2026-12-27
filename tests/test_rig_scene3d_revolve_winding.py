import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_geometry import revolve


class RevolveWindingTests(unittest.TestCase):
    def signed_volume(self, mesh):
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)
        a, b, c = (vertices[faces[:, i]] for i in range(3))
        return np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6

    def check_radial_normals(self, mesh, radius, sign):
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)
        p = vertices[faces]
        radii = np.linalg.norm(p[:, :, [0, 2]], axis=2)
        sides = p[np.isclose(radii, radius, atol=1e-8).all(axis=1)]
        self.assertGreater(len(sides), 0)
        normals = np.cross(sides[:, 1] - sides[:, 0], sides[:, 2] - sides[:, 0])
        centers = sides.mean(axis=1)
        dots = normals[:, 0] * centers[:, 0] + normals[:, 2] * centers[:, 2]
        self.assertTrue((sign * dots > 0).all())

    def test_vase_and_pipe_both_orders(self):
        vase = [(0, 0), (.8, 0), (1, 1), (.5, 2), (0, 2)]
        pipe = [(1, -1), (1, 1), (.6, 1), (.6, -1), (1, -1)]
        for profile, volume in ((vase, 4.337807), (pipe, 3.975461)):
            for points in (profile, profile[::-1]):
                with self.subTest(points=points):
                    mesh = revolve(points, 24)
                    self.assertAlmostEqual(self.signed_volume(mesh), volume, places=6)
                    if profile is pipe:
                        self.check_radial_normals(mesh, 1, 1)
                        self.check_radial_normals(mesh, .6, -1)
                    else:
                        vertices = np.asarray(mesh.vertices)
                        triangles = vertices[np.asarray(mesh.triangles)]
                        normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
                        centers = triangles.mean(axis=1)
                        sides = np.abs(normals[:, 1]) < np.linalg.norm(normals[:, [0, 2]], axis=1) * 2
                        radial = (normals[:, 0]*centers[:, 0] + normals[:, 2]*centers[:, 2])
                        self.assertTrue((radial[sides] > 0).all())

    def test_tolerated_weld_and_explicit_open_seam(self):
        profile = [(1, 0), (1, 2), (2, 2), (2, 0), (1, 1e-13)]
        welded = revolve(profile, 24)
        opened = revolve(profile, 24, closed=False)
        self.assertEqual(len(welded.vertices), 96)
        self.assertEqual(len(opened.vertices), 120)
        self.assertGreater(self.signed_volume(welded), 0)
        self.assertEqual(welded.vertices, opened.vertices[:-24])
        expected = [[a, c, b] for a, b, c in opened.triangles]
        expected = [[i if i < 96 else i - 96 for i in face] for face in expected]
        self.assertEqual(welded.triangles, expected)
        self.assertLess(self.signed_volume(opened), 0)

    def test_open_sheet_and_rejected_weld_preserve_winding(self):
        profiles = [
            [(1, 0), (1, 2), (2, 2), (2, 0)],
            [(1, 0), (2, 0), (2, 100), (1, 5e-13), (1, 5e-11)],
        ]
        for profile in profiles:
            for points in (profile, profile[::-1]):
                with self.subTest(points=points):
                    mesh = revolve(points, 24)
                    self.assertEqual(mesh, revolve(points, 24, closed=False))
                    self.assertEqual(len(mesh.vertices), 24 * len(points))


if __name__ == '__main__':
    unittest.main()
