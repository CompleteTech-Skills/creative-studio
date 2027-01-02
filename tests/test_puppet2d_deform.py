import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from puppet2d_ik import solve_two_link
import puppet2d_mesh as mesh


class DeformationTests(unittest.TestCase):
    def test_identity_and_translation_keep_mesh_topology(self):
        source = mesh.Mesh(((0, 0), (2, 0), (0, 1)), ((0, 1, 2),))
        influences = (((0, 1.0),),) * len(source.vertices)
        rest = (((0, 0), (2, 0)),)
        identity = mesh.deform_mesh(source, influences, rest, rest)
        self.assertEqual(identity.vertices, source.vertices)
        self.assertEqual(identity.triangles, source.triangles)

        posed = (((5, -3), (7, -3)),)
        translated = mesh.deform_mesh(source, influences, rest, posed)
        self.assertEqual(translated.vertices, ((5, -3), (7, -3), (5, -2)))
        self.assertEqual(translated.triangles, source.triangles)

    def test_hand_computed_weighted_point(self):
        source = mesh.Mesh(((1, 0),), ())
        rest = (((0, 0), (1, 0)), ((0, 0), (0, 1)))
        posed = (((0, 0), (0, 2)), ((10, 0), (10, 1)))
        weights = (((0, 0.25), (1, 0.75)),)
        result = mesh.deform_mesh(source, weights, rest, posed)
        # Bone 0 rotates (1,0) to (0,2); bone 1 leaves it at (11,0).
        self.assertAlmostEqual(result.vertices[0][0], 8.25)
        self.assertAlmostEqual(result.vertices[0][1], 0.5)

    def test_two_link_ik_pose_can_drive_deformation(self):
        rest = (((0, 0), (1, 0)), ((1, 0), (2, 0)))
        ik = solve_two_link(((0, 0), (1, 0), (2, 0)), (1, 1), bend_sign=1)
        posed = ((ik.joints[0], ik.joints[1]), (ik.joints[1], ik.joints[2]))
        source = mesh.Mesh(((0, 0), (1, 0), (2, 0)), ((0, 1, 2),))
        weights = (((0, 1.0),), ((0, 0.5), (1, 0.5)), ((1, 1.0),))
        result = mesh.deform_mesh(source, weights, rest, posed)
        self.assertEqual(result.vertices[0], ik.joints[0])
        self.assertEqual(result.vertices[2], ik.joints[2])
        self.assertTrue(all(math.isfinite(c) for p in result.vertices for c in p))
        self.assertEqual(result.triangles, source.triangles)

    def test_mixed_grid_preparation_is_conforming_and_bends_at_45_degrees(self):
        from PIL import Image
        image = Image.new('RGBA', (4, 2), (20, 30, 40, 255))
        image.putpixel((3, 0), (0, 0, 0, 0))  # partial right cell, full left cell
        coarse_fine = mesh.build_mesh(image, triangle_size_px=2)
        prepared = mesh.prepare_conforming_mesh(coarse_fine)
        self._is_conforming(prepared)
        self.assertTrue(set(coarse_fine.vertices).issubset(set(prepared.vertices)))
        self.assertIn((2, 1), coarse_fine.vertices)
        self.assertGreater(len(prepared.triangles), len(coarse_fine.triangles))

        rest = (((0, 0), (2, 0)),)
        angle = math.pi / 4
        posed = (((3, 4), (3 + 2 * math.cos(angle), 4 + 2 * math.sin(angle))),)
        influences = (((0, 1.0),),) * len(prepared.vertices)
        bent = mesh.deform_mesh(prepared, influences, rest, posed)
        self.assertEqual(bent.triangles, prepared.triangles)
        for before, after in zip(prepared.vertices, bent.vertices):
            x, y = before
            self.assertAlmostEqual(after[0], 3 + x * math.cos(angle) - y * math.sin(angle))
            self.assertAlmostEqual(after[1], 4 + x * math.sin(angle) + y * math.cos(angle))

    def _is_conforming(self, value):
        points = value.vertices
        edges = {tuple(sorted((tri[i], tri[(i + 1) % 3])))
                 for tri in value.triangles for i in range(3)}
        for a, b in edges:
            ax, ay = points[a]
            bx, by = points[b]
            for index, (x, y) in enumerate(points):
                if index in (a, b):
                    continue
                cross = (x - ax) * (by - ay) - (y - ay) * (bx - ax)
                if cross == 0 and min(ax, bx) <= x <= max(ax, bx) and min(ay, by) <= y <= max(ay, by):
                    self.fail('an edge skips a shared vertex')

    def test_invalid_influences_and_inconsistent_bones_are_rejected(self):
        source = mesh.Mesh(((0, 0),), ())
        rest = (((0, 0), (1, 0)),)
        posed = (((0, 0), (0, 1)),)
        for influences in ((((1, 1.0),),), (((0, 0.0),),), (((0, -1.0),),)):
            with self.subTest(influences=influences), self.assertRaises(ValueError):
                mesh.deform_mesh(source, influences, rest, posed)
        with self.assertRaises(ValueError):
            mesh.deform_mesh(source, (((0, 1.0),),), rest, ())
        with self.assertRaises(ValueError):
            mesh.deform_mesh(source, (((0, 1.0),),), rest, (((0, 0), (0, 0)),))

    def test_conforming_refinement_is_bounded(self):
        from PIL import Image
        image = Image.new('RGBA', (4, 2), (1, 2, 3, 255))
        image.putpixel((3, 0), (0, 0, 0, 0))
        coarse_fine = mesh.build_mesh(image, triangle_size_px=2)
        with self.assertRaises(ValueError):
            mesh.prepare_conforming_mesh(coarse_fine, max_vertices=len(coarse_fine.vertices))
        with self.assertRaises(ValueError):
            mesh.prepare_conforming_mesh(coarse_fine, max_triangles=len(coarse_fine.triangles))

    def test_inspection_reports_degenerate_and_flipped_faces(self):
        original = mesh.Mesh(((0, 0), (1, 0), (0, 1), (2, 0)), ((0, 1, 2), (1, 3, 2)))
        changed = mesh.Mesh(((0, 0), (0, 1), (1, 0), (2, 0)), ((0, 1, 2), (1, 3, 2)))
        degenerate = mesh.Mesh(((0, 0), (1, 0), (2, 0), (2, 0)), ((0, 1, 2), (1, 3, 2)))
        self.assertEqual(mesh.inspect_triangles(changed, reference_mesh=original), ((), (0, 1)))
        self.assertEqual(mesh.inspect_triangles(degenerate), ((0, 1), ()))


if __name__ == '__main__':
    unittest.main()
