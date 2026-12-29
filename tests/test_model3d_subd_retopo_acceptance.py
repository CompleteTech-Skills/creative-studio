"""Integration of editable Catmull-Clark output with the quad topology audit."""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_primitives import editable_mesh
from retopo_quad import audit_quad_quality
from subd_catmull_clark import subdivide


def audit(mesh):
    return audit_quad_quality(len(mesh.source_positions), mesh.faces)


def valences(mesh):
    edges = {tuple(sorted((a, b))) for face in mesh.faces
             for a, b in zip(face, face[1:] + face[:1])}
    return [sum(v in edge for edge in edges) for v in range(len(mesh.source_positions))]


class SubdRetopoAcceptanceTests(unittest.TestCase):
    def assert_manifold(self, result):
        self.assertEqual(result['isolated_vertices'], [])
        self.assertEqual(result['nonmanifold_edges'], [])
        self.assertEqual(result['nonmanifold_vertices'], [])
        self.assertEqual(result['nonmanifold_edge_count'], 0)
        self.assertEqual(result['nonmanifold_vertex_count'], 0)

    def test_closed_cube_creases_and_repeatability(self):
        positions = [[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                     [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]]
        faces = [(0,1,2,3), (4,7,6,5), (0,4,5,1),
                 (1,5,6,2), (2,6,7,3), (3,7,4,0)]
        cage = editable_mesh(positions, faces)
        original_positions = cage.source_positions.copy()
        original_faces = tuple(tuple(face) for face in cage.faces)
        creases = {(0, 1): 1.5, (1, 2): 1.5, (2, 3): 1.5, (0, 3): 1.5}
        original_creases = creases.copy()

        for level in (1, 2):
            with self.subTest(level=level):
                sharp = subdivide(cage, levels=level, creases=creases)
                smooth = subdivide(cage, levels=level)
                repeated = subdivide(cage, levels=level, creases=creases)
                result = audit(sharp)
                # Each parent quad produces four children; a closed quad sphere
                # has E=2F and V=F+2 by Euler's formula.
                quads = 6 * 4**level
                vertices = quads + 2
                self.assertEqual(len(sharp.source_positions), vertices)
                self.assertEqual((result['polygon_count'], result['quad_fraction']), (quads, 1.0))
                self.assertEqual(result['boundary_vertices'], [])
                self.assertEqual(result['singularity_poles'], list(range(8)))
                self.assertAlmostEqual(result['interior_valence_four_ratio'], (vertices - 8) / vertices)
                self.assertEqual(valences(sharp), [3] * 8 + [4] * (vertices - 8))
                self.assert_manifold(result)
                self.assertEqual(sharp.faces, smooth.faces)
                self.assertEqual(result, audit(smooth))
                self.assertFalse(np.allclose(sharp.source_positions, smooth.source_positions))
                self.assertEqual(sharp.faces, repeated.faces)
                np.testing.assert_array_equal(sharp.source_positions, repeated.source_positions)
                np.testing.assert_array_equal(cage.source_positions, original_positions)
                self.assertEqual(cage.faces, original_faces)
                self.assertEqual(creases, original_creases)

    def test_open_patch_retains_boundary(self):
        cage = editable_mesh([[0,0,0], [1,0,0], [1,1,0], [0,1,0]], [(0,1,2,3)])
        original_positions = cage.source_positions.copy()
        original_faces = tuple(cage.faces)
        for level in (1, 2):
            with self.subTest(level=level):
                mesh = subdivide(cage, levels=level)
                repeated = subdivide(cage, levels=level)
                result = audit(mesh)
                side = 2**level
                self.assertEqual(len(mesh.source_positions), (side + 1)**2)
                self.assertEqual((result['polygon_count'], result['quad_fraction']), (side**2, 1.0))
                self.assertEqual(len(result['boundary_vertices']), 4 * side)
                self.assertEqual(result['interior_valence_four_ratio'], 1.0)
                self.assertEqual(result['singularity_poles'], [])
                self.assert_manifold(result)
                self.assertEqual(mesh.faces, repeated.faces)
                np.testing.assert_array_equal(mesh.source_positions, repeated.source_positions)
                np.testing.assert_array_equal(cage.source_positions, original_positions)
                self.assertEqual(cage.faces, original_faces)


if __name__ == '__main__':
    unittest.main()
