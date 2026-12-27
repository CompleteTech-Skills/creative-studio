"""Sparse voxel processing of native PLY point clouds."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from model3d_ply import parse_ply, serialize_ply
from rig_models import Mesh
from pointcloud_normals import voxel_downsample


def cloud(points, **attributes):
    return Mesh('scan', np.asarray(points, dtype=float), np.empty((0, 3), dtype=np.int64),
                attributes={k: np.asarray(v, dtype=float) for k, v in attributes.items()}, name='scan')


class VoxelTests(unittest.TestCase):
    def test_cells_attributes_and_ply_roundtrip(self):
        source = cloud([[-.1, 0, 0], [.1, 0, 0], [-.9, 0, 0], [.1, 0, 0], [1, 0, 0]],
                       COLOR_0=[[1, 0, 0, 1], [0, 1, 0, .5], [0, 0, 1, 0],
                                [1, 1, 0, 1], [1, 1, 1, 1]],
                       NORMAL=[[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]])
        out = voxel_downsample(source, 1.0)
        np.testing.assert_allclose(out.positions, [[-.5, 0, 0], [.1, 0, 0], [1, 0, 0]])
        np.testing.assert_allclose(out.attributes['COLOR_0'], [[.5, 0, .5, .5], [.5, 1, 0, .75], [1, 1, 1, 1]])
        np.testing.assert_allclose(out.attributes['NORMAL'], [[2**-.5, 2**-.5, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(out.triangles.shape, (0, 3))
        for encoding in ('ascii', 'binary_little_endian'):
            result = parse_ply(serialize_ply(out, encoding=encoding, color_encoding='linear'), color_encoding='linear')
            self.assertTrue(result.is_point_cloud)
            np.testing.assert_allclose(result.mesh.positions, out.positions)
            np.testing.assert_allclose(result.mesh.attributes['NORMAL'], out.attributes['NORMAL'])
            np.testing.assert_allclose(result.mesh.attributes['COLOR_0'], out.attributes['COLOR_0'], atol=1/255)

    def test_sparse_and_order(self):
        data = [[1e12, 0, 0], [-1e12, 0, 0], [0, 0, 0], [1e12, 0, 0]]
        a = voxel_downsample(cloud(data), .5)
        b = voxel_downsample(cloud(list(reversed(data))), .5)
        np.testing.assert_array_equal(a.positions, [[-1e12, 0, 0], [0, 0, 0], [1e12, 0, 0]])
        np.testing.assert_array_equal(a.positions, b.positions)

    def test_voxel_size_rejects_duration(self):
        source = cloud([[0, 0, 0], [1, 0, 0]])
        with self.assertRaisesRegex(ValueError, 'voxel_size_m'):
            voxel_downsample(source, np.timedelta64(2, 'ns'))

    def test_invalid_input_and_budget(self):
        for size in (0, -1, float('nan'), float('inf')):
            with self.subTest(size=size), self.assertRaises(ValueError):
                voxel_downsample(cloud([[0, 0, 0]]), size)
        for coord in (float('nan'), float('inf'), 1e30):
            with self.subTest(coord=coord), self.assertRaises(ValueError):
                voxel_downsample(cloud([[coord, 0, 0]]), 1.)
        with self.assertRaises(ValueError):
            voxel_downsample(cloud([[0, 0, 0]]), 1, max_scratch_bytes=1)
        with self.assertRaises(ValueError):
            voxel_downsample(cloud([[0, 0, 0]], TEXCOORD_0=[[0, 0]]), 1)
        mesh = cloud([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        mesh.triangles = np.array([[0, 1, 2]])
        with self.assertRaises(ValueError):
            voxel_downsample(mesh, 1)

    def test_index_limits_and_negative_boundary(self):
        result = voxel_downsample(cloud([[-1, 0, 0], [-1.0000000000000002, 0, 0],
                                         [0, 0, 0], [1, 0, 0]]), 1)
        np.testing.assert_array_equal(result.positions[:, 0], [-1.0000000000000002, -1, 0, 1])
        voxel_downsample(cloud([[-float(2**63), 0, 0]]), 1)
        with self.assertRaises(ValueError):
            voxel_downsample(cloud([[float(2**63), 0, 0]]), 1)
        with self.assertRaises(ValueError):
            voxel_downsample(cloud([[1, 0, 0]]), 5e-324)

    def test_invalid_attributes_and_unchanged_input(self):
        source = cloud([[.1, 0, 0], [.2, 0, 0]], COLOR_0=[[1, 0, 0, 1], [0, 1, 0, 1]])
        before = source.positions.copy()
        voxel_downsample(source, 1)
        np.testing.assert_array_equal(source.positions, before)
        for normal in ([0, 0, 0], [float('nan'), 0, 0]):
            with self.subTest(normal=normal), self.assertRaises(ValueError):
                voxel_downsample(cloud([[0, 0, 0]], NORMAL=[normal]), 1)
        with self.assertRaises(ValueError):
            voxel_downsample(cloud([[0, 0, 0]], COLOR_0=[[1.1, 0, 0, 1]]), 1)

    def test_cancelling_normals_are_rejected(self):
        with self.assertRaises(ValueError):
            voxel_downsample(cloud([[0, 0, 0], [0, 0, 0]], NORMAL=[[1, 0, 0], [-1, 0, 0]]), 1)

    def test_fully_attributed_distinct_cells_respect_budget(self):
        count = 262144
        points = np.zeros((count, 3), dtype=np.int64)
        points[:, 0] = np.arange(count, dtype=np.int64) + 2**31
        points[:, 1:] = 2**31
        source = Mesh('scan', points, np.empty((0, 3), dtype=np.int64),
                      attributes={'NORMAL': np.tile([1., 0., 0.], (count, 1)),
                                  'COLOR_0': np.ones((count, 4))}, name='scan')
        with self.assertRaisesRegex(ValueError, 'budget'):
            voxel_downsample(source, 1)
        class OversizedPositions:
            def __len__(self):
                return count

            def __array__(self, *args, **kwargs):
                raise AssertionError('budget must be checked before conversion')

        source.positions = OversizedPositions()
        with self.assertRaisesRegex(ValueError, 'budget'):
            voxel_downsample(source, 1)

    def test_integer_cell_indices_and_output_representation(self):
        def int_cloud(xs):
            points = np.array([[x, 0, 0] for x in xs], dtype=np.int64)
            return Mesh('scan', points, np.empty((0, 3), dtype=np.int64), name='scan')

        # Adjacent exact integer cells must not silently collapse in float64.
        with self.assertRaisesRegex(ValueError, 'represented'):
            voxel_downsample(int_cloud([2**53, 2**53 + 1]), 1)
        with self.assertRaisesRegex(ValueError, 'represented'):
            voxel_downsample(int_cloud([2**63 - 1]), 1)
        result = voxel_downsample(int_cloud([0, 2**53]), 2**53 + 1)
        np.testing.assert_array_equal(result.positions[:, 0], [2**52])

    def test_mixed_list_preserves_adjacent_cells(self):
        base = 2**53
        points = [[base, 0.0, 0], [base + 1, 0.0, 0]]
        source = Mesh('scan', points, np.empty((0, 3), dtype=np.int64))
        with self.assertRaisesRegex(ValueError, 'represented'):
            voxel_downsample(source, 1)

    def test_mixed_rows_reject_invalid_scalars_before_indexing(self):
        for value in (True, np.timedelta64(1, 's'), 2**2048):
            source = Mesh('scan', [[value, 0.0, 0]], np.empty((0, 3), dtype=np.int64))
            with self.subTest(value=value), self.assertRaises(ValueError):
                voxel_downsample(source, 1)

    def test_centroid_rounds_only_after_summing(self):
        base = 2**53
        points = [[base + x, 0, 0] for x in (1, 1, 1, 5)]
        mixed = [(x, 0.0, 0) for x, _, _ in points]
        for positions in (np.array(points, dtype=np.int64), mixed,
                          [[float(base + 2), 0, 0], [base + 1, 0, 0]]):
            with self.subTest(positions=positions):
                source = Mesh('scan', positions, np.empty((0, 3), dtype=np.int64))
                result = voxel_downsample(source, 8)
                np.testing.assert_array_equal(result.positions, [[base + 2, 0, 0]])

    def test_repeated_boundary_points_are_stable_on_second_pass(self):
        source = cloud([[9.5, 0, 0]] + [[10, 0, 0]] * 11)
        first = voxel_downsample(source, 1)
        second = voxel_downsample(first, 1)
        np.testing.assert_array_equal(first.positions, [[9.5, 0, 0], [10, 0, 0]])
        np.testing.assert_array_equal(second.positions, first.positions)

    def test_centroid_large_offset_both_orders(self):
        low = 2**30
        high = low + 1/1024
        for xs in ([low] * 8192 + [high] * 8192,
                   [high] * 8192 + [low] * 8192):
            source = cloud([[x, 0, 0] for x in xs])
            result = voxel_downsample(source, 1/512)
            np.testing.assert_allclose(result.positions, [[low + 1/2048, 0, 0]],
                                       rtol=0, atol=0)

    def test_normal_cutoff_in_both_orders(self):
        for a in (1.99999e-12, 2e-12, 2.00001e-12):
            tilted = [(a, 1, 0), (a, -1, 0)]
            axial = [(-1, 0, 0), (1, 0, 0)]
            for normals in ([tilted[0], *axial, tilted[1]], axial + tilted):
                with self.subTest(normals=normals):
                    source = cloud([[0, 0, 0]] * 4, NORMAL=normals)
                    if a / 2 <= 1e-12:
                        with self.assertRaisesRegex(ValueError, 'cancel'):
                            voxel_downsample(source, 1)
                    else:
                        out = voxel_downsample(source, 1)
                        np.testing.assert_array_equal(out.attributes['NORMAL'], [[1, 0, 0]])

    def test_normal_cutoff_after_unit_vector_rounding(self):
        # Mean lengths from the binary inputs are about 9.99989105e-13
        # and 1.00000563e-12 respectively, before float64 normalization.
        for pair, cancels in (
            ([(1, .625, 0), (-1, -.6249999999972188, 0)], True),
            ([(1, 1, 0), (-1, -.999999999996, 0)], False),
        ):
            for normals in (pair, pair[::-1]):
                with self.subTest(normals=normals):
                    source = cloud([[0, 0, 0]] * 2, NORMAL=normals)
                    if cancels:
                        with self.assertRaisesRegex(ValueError, 'cancel'):
                            voxel_downsample(source, 1)
                    else:
                        out = voxel_downsample(source, 1)
                        np.testing.assert_allclose(out.attributes['NORMAL'],
                                                   [[-2**-.5, 2**-.5, 0]], rtol=2e-12)

    @unittest.skipUnless(np.finfo(np.longdouble).minexp < -1075, 'needs wider exponent range')
    def test_extended_opposite_normals_cancel(self):
        source = cloud([[0, 0, 0]] * 2)
        u = np.ldexp(np.longdouble(1), -1075)
        for scale in (u, 1 / u):
            normals = [[3 * scale, 4 * scale, 0], [-3, -4, 0]]
            for rows in (normals, np.array(normals, dtype=np.longdouble)):
                source.attributes['NORMAL'] = rows
                with self.subTest(scale=scale, container=type(rows)), self.assertRaisesRegex(ValueError, 'cancel'):
                    voxel_downsample(source, 1)

    def test_color_mean_in_both_orders(self):
        colors = [[1] * 4, [0] * 4, [0] * 4]
        for rows in (colors, colors[::-1]):
            out = voxel_downsample(cloud([[0, 0, 0]] * 3, COLOR_0=rows), 1)
            np.testing.assert_array_equal(out.attributes['COLOR_0'], [[1 / 3] * 4])

    @unittest.skipUnless(np.finfo(np.longdouble).nmant > 52, 'needs wider mantissa')
    def test_color_range_before_rounding(self):
        source = cloud([[0, 0, 0]])
        source.attributes['COLOR_0'] = [[np.nextafter(np.longdouble(1), np.longdouble(2)), 0, 0, 1]]
        with self.assertRaisesRegex(ValueError, 'linear colors'):
            voxel_downsample(source, 1)

    def test_subnormal_opposite_normals_cancel(self):
        source = cloud([[0, 0, 0], [0, 0, 0]],
                       NORMAL=[[5e-324, 5e-324, 0], [-1, -1, 0]])
        with self.assertRaisesRegex(ValueError, 'cancel'):
            voxel_downsample(source, 1)

    def test_validation_does_not_materialize_unbounded_inputs(self):
        class ManyAttributes(dict):
            def __iter__(self):
                raise AssertionError('must reject by length before iterating')

        source = cloud([[0, 0, 0]])
        source.attributes = ManyAttributes({str(i): source.positions for i in range(10000)})
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            voxel_downsample(source, 1, max_scratch_bytes=67072)

        class UnboundedArray:
            def __len__(self):
                return 1

            def __array__(self, *args, **kwargs):
                raise AssertionError('must reject before conversion')

        source.attributes = {}
        source.positions = UnboundedArray()
        with self.assertRaises(ValueError):
            voxel_downsample(source, 1, max_scratch_bytes=67072)
        source.positions = np.zeros((1, 3))
        source.attributes = {'NORMAL': UnboundedArray()}
        with self.assertRaises(ValueError):
            voxel_downsample(source, 1, max_scratch_bytes=67072)
        source.attributes = {'COLOR_0': [[0, 0, 0, UnboundedArray()]]}
        with self.assertRaises(ValueError):
            voxel_downsample(source, 1, max_scratch_bytes=67072)
