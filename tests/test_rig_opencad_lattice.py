import collections
import unittest

import numpy as np

from scripts.opencad_lattice import gyroid_slab


class GyroidTests(unittest.TestCase):
    def mesh(self, **kwargs):
        return gyroid_slab((24, 18, 8), cell_size_mm=kwargs.pop('cell_size_mm', 12),
                           wall_thickness_mm=2, grid_res=12, **kwargs)

    def test_multicell_surface_is_closed_and_oriented(self):
        vertices, faces = self.mesh()
        self.assertGreater(len(faces), 0)
        self.assertTrue(np.isfinite(vertices).all())
        self.assertTrue((vertices >= 0).all())
        self.assertTrue((vertices <= (24, 18, 8)).all())
        edges = collections.defaultdict(list)
        for a, b, c in faces:
            for x, y in ((a, b), (b, c), (c, a)):
                edges[tuple(sorted((x, y)))].append((x, y))
        for directions in edges.values():
            self.assertEqual(len(directions), 2)
            self.assertEqual(directions[0], directions[1][::-1])
        tri = vertices[faces]
        self.assertTrue((np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0],
                                                tri[:, 2]-tri[:, 0]), axis=1) > 0).all())
        volume = np.einsum('ij,ij->', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6
        self.assertGreater(volume, 0)

    def test_determinism_and_cell_size(self):
        vertices, faces = self.mesh()
        again, again_faces = self.mesh()
        self.assertTrue(np.array_equal(vertices, again))
        self.assertTrue(np.array_equal(faces, again_faces))
        changed, changed_faces = self.mesh(cell_size_mm=9)
        self.assertFalse(np.array_equal(vertices, changed) and np.array_equal(faces, changed_faces))

    def test_limits_and_invalid_inputs(self):
        with self.assertRaises(ValueError):
            gyroid_slab((12, 12, 12), 12, 2, 11)
        with self.assertRaises(ValueError):
            gyroid_slab((10000, 10000, 10000), 12, 2, 12)
        with self.assertRaises(ValueError):
            self.mesh(max_triangles=10)
        for box, cell, wall, res in [((0, 1, 1), 12, 2, 12), ((1, 1, 1), 0, 2, 12),
                                     ((1, 1, 1), 12, float('nan'), 12),
                                     ((1, 1, 1), 12, 0, 12)]:
            with self.subTest(box=box, cell=cell, wall=wall), self.assertRaises(ValueError):
                gyroid_slab(box, cell, wall, res)
