"""Contracts for the bounded static mesh voxel field stage."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mesh_voxel_field import voxelize_mesh
from rig_errors import RigError


def box(low, high):
    """Return an outward-oriented triangulated box with independent corners."""
    x0, y0, z0 = low
    x1, y1, z1 = high
    points = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                       [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], dtype=float)
    # The winding is outward on all six sides.
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                      [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], dtype=np.int64)
    return points, faces


def join_boxes(*bounds):
    positions, triangles = [], []
    for low, high in bounds:
        points, faces = box(low, high)
        triangles.append(faces + sum(len(p) for p in positions))
        positions.append(points)
    return np.concatenate(positions), np.concatenate(triangles)


class VoxelFieldTests(unittest.TestCase):
    def test_translated_cube_keeps_metric_origin_and_spacing(self):
        points, faces = box((10.25, -4.5, 2.0), (11.25, -3.5, 3.0))
        field = voxelize_mesh(points, faces, 0.2)
        np.testing.assert_allclose(field.spacing, (0.2, 0.2, 0.2))
        self.assertTrue(np.all(np.asarray(field.origin) <= points.min(axis=0)))
        self.assertTrue(field.contains((10.75, -4.0, 2.5)))
        self.assertFalse(field.contains((9.9, -4.0, 2.5)))
        self.assertFalse(field.contains((11.5, -4.0, 2.5)))

    def test_nested_shells_form_union_and_not_a_cavity(self):
        points, faces = join_boxes(((0, 0, 0), (2, 2, 2)), ((0.5, 0.5, 0.5), (1.5, 1.5, 1.5)))
        field = voxelize_mesh(points, faces, 0.1)
        self.assertTrue(field.contains((1, 1, 1)))
        self.assertTrue(field.contains((0.25, 1, 1)))
        self.assertFalse(field.contains((2.2, 1, 1)))
        # Conservative surface coverage expands the sampled boundary by at
        # most one pitch; verify a bounded union, not a cavity or shell sum.
        self.assertAlmostEqual(field.volume, 8.0, delta=3.0)

    def test_overlapping_boxes_are_unioned_and_volume_converges(self):
        points, faces = join_boxes(((0, 0, 0), (1.5, 1, 1)), ((1, 0, 0), (2.5, 1, 1)))
        coarse = voxelize_mesh(points, faces, 0.2)
        fine = voxelize_mesh(points, faces, 0.1)
        # Analytic union is a 2.5 by 1 by 1 box, not the sum of shell volumes.
        self.assertTrue(fine.contains((1.25, 0.5, 0.5)))
        self.assertFalse(fine.contains((2.7, 0.5, 0.5)))
        self.assertLess(abs(fine.volume - 2.5), abs(coarse.volume - 2.5) + 1e-12)
        self.assertAlmostEqual(fine.volume, 2.5, delta=0.75)

    def test_narrow_gap_remains_exterior(self):
        points, faces = join_boxes(((0, 0, 0), (1, 1, 1)), ((1.15, 0, 0), (2.15, 1, 1)))
        field = voxelize_mesh(points, faces, 0.05)
        self.assertTrue(field.contains((0.5, 0.5, 0.5)))
        self.assertTrue(field.contains((1.65, 0.5, 0.5)))
        self.assertFalse(field.contains((1.075, 0.5, 0.5)))

    def test_tiny_pitch_fails_before_grid_allocation(self):
        points, faces = box((0, 0, 0), (1, 1, 1))
        for pitch, limits in ((1e-9, None), (1e-320, None), (0.1, {'max_voxels': 100}),
                              (0.2, {'max_work_units': 1})):
            with self.subTest(pitch=pitch, limits=limits), self.assertRaises(RigError) as raised:
                voxelize_mesh(points, faces, pitch, limits=limits)
            self.assertEqual(raised.exception.report['code'], 'MODEL3D_TOPOLOGY_LIMIT')

    def test_open_geometry_policy_is_explicit(self):
        points, faces = box((0, 0, 0), (1, 1, 1))
        with self.assertRaises(RigError) as raised:
            voxelize_mesh(points, faces[:-2], 0.2, open_geometry='reject')
        self.assertEqual(raised.exception.report['code'], 'MODEL3D_TOPOLOGY')


if __name__ == '__main__':
    unittest.main()
