import collections
from dataclasses import replace
from fractions import Fraction
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_primitives import editable_mesh, primitive
from rig_errors import RigError
from subd_catmull_clark import subdivide


class CatmullClarkTests(unittest.TestCase):
    def test_boundary_preserves_distant_plane_exactly(self):
        x = 14_000_000_000_000_006.0
        cage = editable_mesh([[x, 0, 0], [x, 1, 0], [x, 1, 1], [x, 0, 1]],
                             [(0, 1, 2, 3)])
        np.testing.assert_array_equal(subdivide(cage).source_positions[:, 0], x)

    def test_triangle_fan_preserves_distant_plane_exactly(self):
        x = 7_000_000_000_000_002.0
        cage = editable_mesh([[x, 0, 0], [x, 2, 0], [x, 0, 2], [x, -2, -2]],
                             [(0, 1, 2), (0, 2, 3), (0, 3, 1)])
        for creases in (None, {(0, 1): .8, (0, 2): .6, (0, 3): .2}):
            with self.subTest(creases=creases):
                result = subdivide(cage, creases=creases)
                np.testing.assert_array_equal(result.source_positions[:, 0], x)

    def test_integer_positions_match_float64_refinement(self):
        cage = editable_mesh([[32, 0, 0], [32, 8, 0], [32, 8, 8], [32, 0, 8]],
                             [(0, 1, 2, 3)])
        integer = replace(cage, source_positions=cage.source_positions.astype(np.int8))
        self.assertIs(subdivide(integer, levels=0), integer)
        np.testing.assert_array_equal(subdivide(integer).source_positions,
                                      subdivide(cage).source_positions)

    def test_invalid_source_positions_raise_topology_error(self):
        cage = primitive('plane')
        points = cage.source_positions
        invalid = (None, np.array(0), points.ravel(), points[:, :2],
                   np.column_stack((points, np.ones(len(points)))), points[:, :, None],
                   points.astype(bool), points.astype(complex), points.astype(object),
                   np.full_like(points, np.nan), np.full_like(points, np.inf),
                   np.full_like(points, -1e101))
        for positions in invalid:
            for levels in (0, 1):
                with self.subTest(positions=positions, levels=levels):
                    with self.assertRaises(RigError) as error:
                        subdivide(replace(cage, source_positions=positions), levels=levels)
                    self.assertEqual(error.exception.report['code'], 'MODEL3D_TOPOLOGY')

    def test_invalid_control_loops_raise_topology_error(self):
        plane = primitive('plane')
        invalid = (None, (), (0, 1), (0, 1, 2, 3, 1), (0, 1, 2, -1),
                   (0, 1, 2, 4), (0, True, 2, 3), (0, 1.0, 2, 3), (0, [], 2, 3))
        for faces in (None, (), *((face,) for face in invalid)):
            for levels in (0, 1):
                with self.subTest(faces=faces, levels=levels):
                    with self.assertRaises(RigError) as error:
                        subdivide(replace(plane, faces=faces), levels=levels)
                    self.assertEqual(error.exception.report['code'], 'MODEL3D_TOPOLOGY')

    def test_zero_level_uses_source_render_counts(self):
        plane = primitive('plane', normal_mode='flat')
        self.assertIs(subdivide(plane, levels=0, limits={'vertices': 4}), plane)
        octagon = editable_mesh([[np.cos(i*np.pi/4), np.sin(i*np.pi/4), 0]
                                 for i in range(8)], [tuple(range(8))], normal_mode='flat')
        with self.assertRaises(RigError) as error:
            subdivide(octagon, levels=0, limits={'vertices': 8, 'triangles': 2})
        self.assertEqual(error.exception.report['code'], 'MODEL3D_TOPOLOGY_LIMIT')

    def test_concave_planar_fold_is_rejected(self):
        points = [[0,0,0], [3,0,0], [3,1,0], [1,1,0], [1,3,0], [0,3,0]]
        for face in (tuple(range(6)), tuple(reversed(range(6)))):
            with self.subTest(face=face):
                cage = editable_mesh(points, [face])
                with self.assertRaises(RigError) as error:
                    subdivide(cage)
                self.assertEqual(error.exception.report['code'], 'MODEL3D_TOPOLOGY')

    def test_nearly_planar_concave_fold_is_rejected(self):
        points = [[0,0,0], [3,0,0], [3,1,0], [1,1,1e-6], [1,3,0], [0,3,0]]
        for face in (tuple(range(6)), tuple(reversed(range(6)))):
            with self.subTest(face=face):
                cage = editable_mesh(points, [face], normal_mode='flat')
                with self.assertRaises(RigError) as error:
                    subdivide(cage)
                self.assertEqual(error.exception.report['code'], 'MODEL3D_TOPOLOGY')

    def test_thin_rectangle_has_valid_child_triangles(self):
        cage = editable_mesh([[0,0,0], [1,0,0], [1,4e-12,0], [0,4e-12,0]],
                             [(0,1,2,3)], normal_mode='flat')
        result = subdivide(cage)
        self.assertEqual(len(result.faces), 4)
        self.assertEqual(len(result.mesh.triangles), 8)

    def test_invalid_crease_sharpness_is_parameter_error(self):
        for value in (10**400, Fraction(-1, 10**400),
                      np.timedelta64(1, 'D'), np.timedelta64(1, 'ns')):
            with self.subTest(value=value):
                with self.assertRaises(RigError) as error:
                    subdivide(primitive('box'), creases={(0, 1): value})
                self.assertEqual(error.exception.report['code'], 'MODEL3D_PARAMETER')

    def test_cube_two_levels_is_closed_and_deterministic(self):
        cage = primitive('box', normal_mode='flat')
        result = subdivide(cage, levels=2)
        self.assertEqual((len(result.source_positions), len(result.faces)), (98, 96))
        edges = collections.Counter(tuple(sorted((a, b))) for f in result.faces
                                    for a, b in zip(f, f[1:] + f[:1]))
        self.assertTrue(all(n == 2 for n in edges.values()))
        self.assertTrue(all(len(f) == 4 for f in result.faces))
        self.assertLess(np.max(np.abs(result.source_positions)), .5)
        again = subdivide(cage, levels=2)
        np.testing.assert_array_equal(result.source_positions, again.source_positions)
        self.assertEqual(result.faces, again.faces)

    def test_open_quad_boundary_rule(self):
        patch = editable_mesh([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], [(0,1,2,3)])
        result = subdivide(patch)
        self.assertEqual((len(result.source_positions), len(result.faces)), (9, 4))
        np.testing.assert_allclose(result.source_positions[0], [.125,.125,0])
        self.assertTrue(any(np.allclose(p, [.5,0,0]) for p in result.source_positions))

    def test_mixed_polygons_ignore_triangulation_diagonals(self):
        cage = editable_mesh([[0,0,0],[1,0,0],[2,0,0],[2,1,0],[1,1,0],[0,1,0]],
                             [(0,1,4,5),(1,2,3),(1,3,4)])
        result = subdivide(cage)
        self.assertEqual((len(result.source_positions), len(result.faces)), (17, 10))

    def test_creases_and_decay(self):
        cage = primitive('box')
        edges = {tuple(sorted((a,b))): 2.0 for f in cage.faces for a,b in zip(f, f[1:]+f[:1])}
        hard = subdivide(cage, levels=2, creases=edges)
        smooth = subdivide(cage, levels=2)
        np.testing.assert_allclose(hard.source_positions[:8], cage.source_positions)
        self.assertLess(np.linalg.norm(smooth.source_positions[0]), np.linalg.norm(hard.source_positions[0]))
        half = subdivide(cage, creases={e: .5 for e in edges})
        one = subdivide(cage, creases={e: 1. for e in edges})
        np.testing.assert_allclose(half.source_positions[0], (subdivide(cage).source_positions[0]+one.source_positions[0])/2)

    def test_warped_child_quads_and_explicit_edge_blend(self):
        cage = editable_mesh([[0,0,0],[2,0,0],[0,2,0],[0,0,1]],
                             [(0,2,1),(0,1,3),(1,2,3),(2,0,3)])
        smooth = subdivide(cage)
        hard = subdivide(cage, creases={(0,1): 1})
        half = subdivide(cage, creases={(0,1): .5})
        # Edge points follow vertices in lexicographic edge order.
        np.testing.assert_allclose(hard.source_positions[4], [1,0,0])
        np.testing.assert_allclose(half.source_positions[4],
                                   (hard.source_positions[4]+smooth.source_positions[4])/2)
        self.assertEqual(len(subdivide(cage, levels=2).faces), 48)

    def test_rejects_limits_and_nonmanifold(self):
        cage = primitive('box')
        with self.assertRaises(RigError) as e:
            subdivide(cage, levels=20)
        self.assertEqual(e.exception.report['code'], 'MODEL3D_TOPOLOGY_LIMIT')
        with self.assertRaises(RigError) as e:
            subdivide(cage, limits={'memory_bytes': 1000})
        self.assertEqual(e.exception.report['code'], 'MODEL3D_TOPOLOGY_LIMIT')
        bow = editable_mesh([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]], [(0,1,2),(0,3,4)])
        with self.assertRaises(RigError):
            subdivide(bow)


if __name__ == '__main__':
    unittest.main()
