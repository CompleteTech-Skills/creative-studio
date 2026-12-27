"""Analytic tests for transfer from body-space triangles to fitted vertices."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from wardrobe_weights import transfer_weights
from rig_models import Mesh, SkinWeights
from rig_skinning import deform_mesh, validate_skin
from test_rig_skinning import bound_fixture


class WardrobeWeightsTests(unittest.TestCase):
    def setUp(self):
        self.body = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        self.faces = np.array([[0, 1, 2]])
        self.indices = np.array([[0, 0], [1, 0], [1, 0]])
        self.weights = np.array([[1., 0], [1, 0], [.5, .5]])

    def transfer(self, points, **kwargs):
        return transfer_weights(np.array(points, dtype=float), self.body, self.faces,
                                self.indices, self.weights, **kwargs)

    def test_integer_midpoint_with_float_body(self):
        n = 2**53
        body = np.array([[n, 0, 0], [n+2, 0, 0], [n, 2, 0]], dtype=float)
        point = np.array([[n+1, 0, 0]], dtype=np.int64)
        indices, weights = transfer_weights(point, body, self.faces, self.indices, self.weights)
        np.testing.assert_array_equal(indices[0, :2], [0, 1])
        np.testing.assert_array_equal(weights[0], [.5, .5, 0, 0])

    def test_face_collapsed_by_float64_screening(self):
        n = 2**54
        for dtype in (np.int64, np.uint64, np.longdouble):
            if dtype == np.longdouble and np.finfo(dtype).nmant < 54:
                continue
            with self.subTest(dtype=dtype):
                body = np.array([[n, 0, 0], [n+2, 0, 0], [n, 2, 0]], dtype=dtype)
                point = np.array([[n+1, 0, 0]], dtype=dtype)
                _, weights = transfer_weights(point, body, [[0, 0, 0], [0, 1, 2]],
                                              self.indices, self.weights, chunk_size=1)
                np.testing.assert_array_equal(weights[0], [.5, .5, 0, 0])

    def test_integer_nearest_vertex_before_rounding(self):
        n = 2**53
        body = np.array([[n, 0, 0], [n+1, 0, 0], [n, 2, 0]], dtype=np.int64)
        indices, _ = transfer_weights(body[1:2], body, [], self.indices, self.weights, chunk_size=1)
        self.assertEqual(indices[0, 0], 1)

    def test_complex_inputs_are_rejected_before_conversion(self):
        for name in ('joint_weights', 'garment_positions', 'body_positions'):
            inputs = dict(garment_positions=self.body[:1], body_positions=self.body,
                          triangles=self.faces, joint_indices=self.indices, joint_weights=self.weights)
            inputs[name] = inputs[name].astype(complex)
            inputs[name].imag[:] = np.nan
            with self.subTest(name=name), self.assertRaises(ValueError):
                transfer_weights(**inputs)

    def test_vertex_edge_interior_and_outside_projection(self):
        indices, weights = self.transfer([[0, 0, 1], [.5, 0, 0], [.25, .25, 1], [2, 0, 0]], chunk_size=1)
        dense = np.zeros((4, 2))
        for row in range(4):
            np.add.at(dense[row], indices[row], weights[row])
        np.testing.assert_allclose(dense, [[1, 0], [.5, .5], [.625, .375], [0, 1]], atol=1e-12)
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-15)

    def test_merge_before_prune_and_joint_ties(self):
        indices = np.array([[3, 2, 1, 0], [4, 3, 2, 1], [4, 3, 2, 1]])
        weights = np.array([[.25]*4]*3)
        out_i, out_w = transfer_weights([[.25, .25, 0]], self.body, self.faces, indices, weights)
        np.testing.assert_array_equal(out_i[0], [1, 2, 3, 0])
        np.testing.assert_allclose(out_w[0], [2/7, 2/7, 2/7, 1/7])

    @unittest.skipUnless(np.finfo(np.longdouble).nmant > np.finfo(float).nmant,
                         'longdouble has no extra precision')
    def test_longdouble_weights_rank_before_rounding(self):
        indices = [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 3]]
        weights = np.full((3, 4), .25, dtype=np.longdouble)
        delta = np.longdouble(2) ** -60
        weights[1, 0] -= delta
        weights[1, 3] += delta

        # At the midpoint joint 4 outweighs joint 3 by just half the delta.
        i, w = transfer_weights([[.5, 0, 0]], self.body, self.faces, indices, weights)
        np.testing.assert_array_equal(i[0], [1, 2, 0, 4])
        np.testing.assert_allclose(w[0], [2/7, 2/7, 2/7, 1/7])

        i, _ = transfer_weights([[1, 0, 0]], self.body, [], indices, weights)
        np.testing.assert_array_equal(i[0], [4, 1, 2, 0])

    def test_equal_distance_faces_and_degenerate_fallback(self):
        body = np.vstack([self.body, self.body + [0, 0, 2]])
        faces = [[0, 1, 2], [3, 4, 5]]
        indices = np.array([[0]]*3 + [[1]]*3)
        weights = np.ones((6, 1))
        i, w = transfer_weights([[.2, .2, 1]], body, faces, indices, weights, chunk_size=1)
        self.assertEqual(i[0, 0], 0)
        self.assertEqual(w[0, 0], 1)
        mixed_i, mixed_w = transfer_weights([[.2, .2, 1]], body, [[0, 1, 1], *faces], indices, weights, chunk_size=1)
        np.testing.assert_array_equal(mixed_i, i)
        np.testing.assert_allclose(mixed_w, w)
        large_i, large_w = transfer_weights([[.2, .2, 1]], body, faces, indices, weights, chunk_size=100)
        np.testing.assert_array_equal(large_i, i)
        np.testing.assert_allclose(large_w, w)
        distinct = np.arange(len(body)).reshape(-1, 1)
        i, w = transfer_weights([[.5, 0, 0]], body, [[0, 1, 1]], distinct, weights, chunk_size=1)
        self.assertEqual(i[0, 0], 0)  # equal distance: lowest body vertex index
        self.assertEqual(w[0, 0], 1)

    def test_area_cutoff_is_exact_and_independent_of_garment_batch(self):
        # At z=0 the height is exactly one ten-millionth of the base.
        # At z=1 it is just above the cutoff, even though float64 rounds
        # the squared area below the threshold for this larger triangle.
        for height, z, projected in ((1215, 0, False), (200_000_000, 1, True)):
            base = height * 10**7
            body = np.array([[0, 0, 0], [base, 0, 0], [base//2, height, z]], dtype=np.int64)
            points = np.array([[base//4, 0, 0], [2**53+1, 0, 0]], dtype=np.int64)
            for count in (1, 2):
                with self.subTest(height=height, count=count):
                    i, w = transfer_weights(points[:count], body, self.faces,
                                            np.arange(3)[:, None], np.ones((3, 1)))
                    np.testing.assert_array_equal(i[0], [0, int(projected), 0, 0])
                    np.testing.assert_array_equal(w[0], [.75, .25, 0, 0] if projected else [1, 0, 0, 0])

    def test_thin_triangle_is_consistent_for_all_corner_orders(self):
        body = np.array([[0., 0, 0], [1, 0, 0], [1, 1e-8, 0]])
        for face in ([0, 1, 2], [1, 2, 0], [2, 0, 1],
                     [0, 2, 1], [2, 1, 0], [1, 0, 2]):
            with self.subTest(face=face):
                i, w = transfer_weights([[.25, 0, 0]], body, [face],
                                        np.arange(3).reshape(-1, 1), np.ones((3, 1)))
                self.assertEqual(i[0, 0], 0)
                self.assertEqual(w[0, 0], 1)

    def test_fallback_exact_distances_and_ties_across_chunks(self):
        t = 3 * 2**-28
        cases = [([[1, 2**-28, 0], [1, 0, 0]], 1),
                 ([[1, t, t], [t, t, 1]], 0)]
        for body, expected in cases:
            for size in (1, 2):
                with self.subTest(body=body, size=size):
                    i, w = transfer_weights([[0, 0, 0]], body, [], [[0], [1]],
                                            [[1], [1]], chunk_size=size)
                    self.assertEqual(i[0, 0], expected)
                    self.assertEqual(w[0, 0], 1)

    def test_overlapping_faces_use_first_for_exact_ties(self):
        body = np.array([[0., 0, 0], [22, 0, 0], [0, 22, 0],
                         [0, 0, 0], [32, 0, 0], [0, 32, 0]])
        indices = np.array([[0]]*3 + [[1]]*3)
        for size in (1, 2):
            for z in (0., 1.):
                with self.subTest(size=size, z=z):
                    i, w = transfer_weights([[15, 1, z]], body, [[0, 1, 2], [3, 4, 5]],
                                            indices, np.ones((6, 1)), chunk_size=size)
                    self.assertEqual(i[0, 0], 0)
                    self.assertEqual(w[0, 0], 1)
        body[3:, 2] = 1e-8
        i, _ = transfer_weights([[15, 1, 1]], body, [[0, 1, 2], [3, 4, 5]],
                                indices, np.ones((6, 1)), chunk_size=1)
        self.assertEqual(i[0, 0], 1)

    def test_thin_face_cannot_screen_out_earlier_coplanar_face(self):
        body = [[0, 0, 0], [1, 0, 1.2], [0, 2, 0],
                [0, 0, 0], [1, 1, 1.2], [1, 1.000001, 1.2]]
        for size in (1, 2):
            with self.subTest(size=size):
                i, w = transfer_weights([[.62, .50000025, .5]], body,
                                        [[0, 1, 2], [3, 4, 5]], [[0]]*3 + [[1]]*3,
                                        np.ones((6, 1)), chunk_size=size)
                self.assertEqual(i[0, 0], 0)
                self.assertEqual(w[0, 0], 1)

    def test_input_order_breaks_tie_even_when_second_box_is_closer(self):
        # Both planes x=1 and 3x+4y=5 are one unit from the origin.
        body = [[1, 0, 0], [1, 1, 0], [1, 0, 1],
                [-1, 2, 0], [3, -1, 0], [-1, 2, 1]]
        i, _ = transfer_weights([[0, 0, 0]], body, [[0, 1, 2], [3, 4, 5]],
                                [[0]]*3 + [[1]]*3, np.ones((6, 1)))
        self.assertEqual(i[0, 0], 0)

    def test_edge_difference_beyond_float_range(self):
        body = [[-1e308, 0, 0], [1e308, 0, 0], [0, 1e308, 0]]
        i, w = transfer_weights([[0, 0, 0]], body, self.faces, self.indices, self.weights)
        np.testing.assert_array_equal(i[0], [0, 1, 0, 0])
        np.testing.assert_array_equal(w[0], [.5, .5, 0, 0])

    def test_squared_distance_beyond_float_range(self):
        i, w = self.transfer([[.25, .25, 1e155]])
        np.testing.assert_array_equal(i[0], [0, 1, 0, 0])
        np.testing.assert_array_equal(w[0], [.625, .375, 0, 0])

    def test_extreme_body_scales_keep_interior_projection(self):
        for scale in (1e-155, 1e155):
            with self.subTest(scale=scale):
                i, w = transfer_weights([[scale/4, scale/4, 0]], self.body * scale,
                                        self.faces, self.indices, self.weights)
                np.testing.assert_array_equal(i[0], [0, 1, 0, 0])
                np.testing.assert_array_equal(w[0], [.625, .375, 0, 0])

    def test_centroid_pruning_ties_for_cyclic_faces(self):
        body = np.array([[0., 0, 0], [3, 0, 0], [0, 3, 0]])
        indices = np.array([[3, 4], [0, 1], [2, 2]])
        weights = np.array([[.5, .5], [.5, .5], [1., 0.]])
        for face in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
            with self.subTest(face=face):
                i, w = transfer_weights([[1, 1, 0]], body, [face], indices, weights)
                np.testing.assert_array_equal(i[0], [2, 0, 1, 3])
                np.testing.assert_allclose(w[0], [0.4, 0.2, 0.2, 0.2])

    def test_narrow_integer_chunk_size_for_both_searches(self):
        body = np.zeros((129, 3))
        body[:, 0] = np.arange(129)
        indices = np.arange(129).reshape(-1, 1)
        weights = np.ones((129, 1))
        i, _ = transfer_weights([[128, 0, 0]], body, [], indices, weights,
                                chunk_size=np.uint8(128))
        self.assertEqual(i[0, 0], 128)
        triangle = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        body = np.vstack((triangle, triangle + [0, 0, 10]))
        faces = [[3, 4, 5]] * 128 + [[0, 1, 2]]
        indices = np.array([[0]]*3 + [[1]]*3)
        i, _ = transfer_weights([[.2, .2, 0]], body, faces, indices, np.ones((6, 1)),
                                chunk_size=np.uint8(128))
        self.assertEqual(i[0, 0], 0)

    def test_transfer_normalizes_rows_accepted_by_validate_skin(self):
        rig = bound_fixture()
        mesh = rig.geometry.meshes[0]
        skin = rig.weights[mesh.id]
        skin.weights[0, 0] = .99995
        skin.weights[2, 0] = 1.00005
        validate_skin(skin, mesh, rig.skeleton)
        for faces in (mesh.triangles, []):
            with self.subTest(faces=faces):
                indices, weights = transfer_weights(mesh.positions[[0, 2]], mesh.positions,
                                                    faces, skin.indices, skin.weights)
                np.testing.assert_array_equal(indices[:, 0], [0, 1])
                np.testing.assert_array_equal(weights, [[1, 0, 0, 0], [1, 0, 0, 0]])

    def test_transfer_checks_row_sums_in_skin_precision(self):
        rig = bound_fixture()
        mesh = rig.geometry.meshes[0]
        skin = rig.weights[mesh.id]
        skin.weights = skin.weights.astype(np.float16)
        skin.indices[0, 1] = 1
        # The half-precision sum rounds to one, but the promoted sum does not.
        skin.weights[0, :2] = [.5, .499755859375]
        validate_skin(skin, mesh, rig.skeleton)
        indices, weights = transfer_weights(mesh.positions[:1], mesh.positions, mesh.triangles,
                                            skin.indices, skin.weights)
        np.testing.assert_array_equal(indices[0, :2], [0, 1])
        np.testing.assert_allclose(weights[0], [2048/4095, 2047/4095, 0, 0])

    def test_invalid_inputs(self):
        for weights in (np.zeros((3, 2)), np.full((3, 2), np.nan), np.array([[1., -1], [1, 0], [1, 0]]), np.full((3, 2), .2)):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                transfer_weights([[0, 0, 0]], self.body, self.faces, self.indices, weights)
        with self.assertRaises(ValueError):
            transfer_weights([[0, 0, 0]], self.body, [[0, 1, 3]], self.indices, self.weights)
        with self.assertRaises(ValueError):
            self.transfer([[0, 0, 0]], chunk_size=0)

    def test_two_joint_bend(self):
        point = np.array([[.25, .25, 0.]])
        indices, weights = self.transfer(point)
        skin = SkinWeights('garment', ['a', 'b'], indices, weights, np.array([np.eye(4), np.eye(4)]))
        rotation = np.array([[0., -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        actual = deform_mesh(Mesh('garment', point, np.empty((0, 3), dtype=int)), skin, {'a': np.eye(4), 'b': rotation})
        # .625*(.25,.25,0) + .375*(-.25,.25,0)
        np.testing.assert_allclose(actual[0], [.0625, .25, 0], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
