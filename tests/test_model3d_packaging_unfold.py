import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_geometry import Mesh, box
from packaging_unfold import unfold


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def intersection_area(subject, clip):
    # Independent convex polygon clipping oracle, with boundary contact allowed.
    polygon = list(subject)
    for a, b in zip(clip, clip[1:]+clip[:1]):
        if not polygon:
            return 0
        result = []
        for p, q in zip(polygon, polygon[1:]+polygon[:1]):
            dp, dq = cross(a, b, p), cross(a, b, q)
            if (dp >= 0) != (dq >= 0):
                t = dp / (dp-dq)
                result.append((p[0]+t*(q[0]-p[0]), p[1]+t*(q[1]-p[1])))
            if dq >= 0:
                result.append(q)
        polygon = result
    return abs(sum(p[0]*q[1]-p[1]*q[0] for p, q in zip(polygon, polygon[1:]+polygon[:1]))) / 2


class UnfoldTests(unittest.TestCase):
    def assert_net(self, mesh):
        islands = unfold(mesh)
        self.assertEqual(islands, unfold(mesh))
        faces = [face for island in islands for face in island.faces]
        self.assertEqual(sorted(f.face_index for f in faces), list(range(len(mesh.triangles))) )
        for face in faces:
            self.assertEqual(face.vertex_indices, tuple(mesh.triangles[face.face_index]))
            self.assertGreater(cross(*face.points), 0)
            for i in range(3):
                a, b = face.vertex_indices[i], face.vertex_indices[(i+1)%3]
                original = math.dist(mesh.vertices[a], mesh.vertices[b])
                planar = math.dist(face.points[i], face.points[(i+1)%3])
                self.assertAlmostEqual(original, planar, places=9)
        for island in islands:
            for i, f in enumerate(island.faces):
                for g in island.faces[i+1:]:
                    self.assertLess(intersection_area(list(f.points), list(g.points)), 1e-9)
            self.assertEqual(len(island.creases), len(island.faces)-1)
        return islands

    def test_tetrahedron_and_cube(self):
        tetra = Mesh([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],
                     [[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
        for mesh in (tetra, box()):
            islands = self.assert_net(mesh)
            angles = [c.angle for island in islands for c in island.creases]
            self.assertTrue(any(a > 0 for a in angles))
            self.assertTrue(all(a >= -1e-12 for a in angles))

    def test_concave_and_flat_fold_sign(self):
        for z, sign in ((1, -1), (-1, 1), (0, 0)):
            mesh = Mesh([[0,0,0],[1,0,0],[0,1,0],[0,-1,z]], [[0,1,2],[1,0,3]])
            islands = self.assert_net(mesh)
            self.assertEqual(len(islands), 1)
            angle = islands[0].creases[0].angle
            self.assertAlmostEqual(angle, sign * math.pi/4)

    def test_disconnected_overlap_split_and_budgets(self):
        # A closed fan whose last face would cover the first when unfolded.
        mesh = Mesh([[0,0,1],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],
                    [[0,1,2],[0,2,3],[0,3,4],[0,4,1]])
        self.assert_net(mesh)
        # Five right-angle fan sectors wrap past 360 degrees in the plane.
        wrapped = Mesh([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[1,0,0],[0,1,0]],
                       [[0,1,2],[0,2,3],[0,3,4],[0,4,5],[0,5,6]])
        self.assertGreater(len(self.assert_net(wrapped)), 1)
        disconnected = Mesh([[0,0,0],[1,0,0],[0,1,0],[3,0,0],[4,0,0],[3,1,0]], [[0,1,2],[3,4,5]])
        self.assertEqual(len(self.assert_net(disconnected)), 2)
        with self.assertRaises(ValueError): unfold(box(), max_faces=2)
        with self.assertRaises(ValueError): unfold(box(), max_checks=0)
        with self.assertRaisesRegex(ValueError, 'intersection-check budget'): unfold(box(), max_checks=1)
        with self.assertRaises(ValueError): unfold(Mesh([[0,0,0],[1,0,0],[0,1,0],[0,-1,0]], [[0,1,2],[0,1,3]]))
        with self.assertRaises(ValueError): unfold(Mesh([[0,0,0],[1,0,0],[0,1,0],[0,-1,0],[0,0,1]], [[0,1,2],[1,0,3],[0,1,4]]))


if __name__ == '__main__': unittest.main()
