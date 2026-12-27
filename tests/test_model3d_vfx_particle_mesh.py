"""Convex Voronoi fracture contracts, independent of rendering."""
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_geometry import box, cylinder
from rig_models import Mesh
from vfx_particle_mesh import fracture_convex


def volume(mesh):
    p = mesh.positions[mesh.triangles]
    return np.einsum('ij,ij->i', p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6


class FractureTests(unittest.TestCase):
    def check_pieces(self, mesh, seeds):
        pieces = fracture_convex(mesh, seeds, impulse=2.0)
        self.assertEqual(len(pieces), len(seeds))
        again = fracture_convex(mesh, seeds, impulse=2.0)
        for i, (piece, repeat) in enumerate(zip(pieces, again)):
            result = piece.mesh
            np.testing.assert_array_equal(result.positions, repeat.mesh.positions)
            np.testing.assert_array_equal(result.triangles, repeat.mesh.triangles)
            np.testing.assert_array_equal(piece.velocity, repeat.velocity)
            self.assertTrue(np.isfinite(piece.velocity).all())
            self.assertAlmostEqual(np.linalg.norm(piece.velocity), 2.0)
            self.assertGreater(volume(result), 0)
            edges = Counter()
            for tri in result.triangles:
                for a, b in zip(tri, np.roll(tri, -1)):
                    edges[(int(a), int(b))] += 1
            for (a, b), count in edges.items():
                self.assertEqual(count, 1)
                self.assertEqual(edges[(b, a)], 1)
            distances = ((result.positions[:, None, :] - np.asarray(seeds)[None, :, :])**2).sum(axis=2)
            self.assertTrue(np.all(distances[:, i, None] <= distances + 1e-8))
        self.assertAlmostEqual(sum(volume(p.mesh) for p in pieces), volume(mesh), delta=abs(volume(mesh))*0.01)
        return pieces

    def test_bisected_box(self):
        pieces = self.check_pieces(box(2, 2, 2), [[-.5, 0, 0], [.5, 0, 0]])
        for piece in pieces:
            self.assertAlmostEqual(volume(piece.mesh), 4.0)
        self.assertAlmostEqual(pieces[0].mesh.positions[:, 0].max(), 0.0)
        self.assertAlmostEqual(pieces[1].mesh.positions[:, 0].min(), 0.0)

    def test_multiple_seeds(self):
        self.check_pieces(cylinder(1, 2, segments=8), [[-.4, 0, 0], [.4, 0, 0], [0, .5, .2], [0, -.5, -.2]])

    def test_single_center_seed_has_zero_impulse(self):
        mesh = box(2, 2, 2)
        piece, = fracture_convex(mesh, [[0, 0, 0]])
        np.testing.assert_array_equal(piece.velocity, [0, 0, 0])
        self.assertAlmostEqual(volume(piece.mesh), volume(mesh))

    def test_reject_invalid_inputs(self):
        mesh = box(2, 2, 2)
        open_mesh = Mesh('open', mesh.positions, mesh.triangles[:-1])
        inward = Mesh('inward', mesh.positions, mesh.triangles[:, ::-1])
        dent = mesh.positions.copy(); dent[6] = [0, 0, 0]
        concave = Mesh('concave', dent, mesh.triangles)
        for bad in (open_mesh, inward, concave):
            with self.subTest(bad=bad.id), self.assertRaises(ValueError):
                fracture_convex(bad, [[0, 0, 0]])
        for seeds in ([], [[0, 0, 0], [0, 0, 0]], [[1, 0, 0]], [[2, 0, 0]], [[float('nan'), 0, 0]], [[i / 1000, 0, 0] for i in range(65)]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                fracture_convex(mesh, seeds)
        for impulse in (-1, float('inf'), True):
            with self.assertRaises(ValueError):
                fracture_convex(mesh, [[0, 0, 0]], impulse=impulse)


if __name__ == '__main__':
    unittest.main()
