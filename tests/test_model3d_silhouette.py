"""Orthographic silhouette comparison contracts for native meshes."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Geometry, Mesh
from model3d_silhouette import compare_silhouettes


def mesh(positions, triangles, name='fixture'):
    p = np.asarray(positions, dtype=np.float64).reshape((-1, 3))
    t = np.asarray(triangles, dtype=np.int64).reshape((-1, 3))
    return Mesh(name, p, t, name=name)


def box_mesh(name='box', offset=(0., 0., 0.)):
    p = np.asarray([(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
                    (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)], dtype=float)
    p += np.asarray(offset)
    t = np.asarray([(0,1,2),(0,2,3),(4,7,5),(5,7,6),(0,4,5),(0,5,1),
                    (3,2,7),(2,6,7),(0,3,7),(0,7,4),(1,5,2),(5,6,2)])
    return mesh(p, t, name)


def view(result, direction):
    return next(item for item in result['views'] if item['direction'] == direction)


def box_with_x_protrusion():
    base = box_mesh()
    tip = np.asarray([(1.,-.3,-.3),(2.,0.,-.3),(1.,.3,-.3),
                      (1.,-.3,.3),(2.,0.,.3),(1.,.3,.3)])
    offset = len(base.positions)
    cap_and_sides = np.asarray([(0,1,2),(3,5,4),(0,3,4),(0,4,1),
                                (1,4,5),(1,5,2),(2,5,3),(2,3,0)]) + offset
    positions = np.vstack((base.positions, tip))
    triangles = np.vstack((base.triangles, cap_and_sides))
    return mesh(positions, triangles, 'box-with-protrusion')


class SilhouetteTests(unittest.TestCase):
    def test_identical_surface_with_different_triangulation_has_full_iou(self):
        source = box_mesh()
        # Flip each quad's diagonal while retaining the same planar faces.
        alternate = source.triangles.copy()
        for start in (0, 2, 4, 6, 8, 10):
            a, b, c = alternate[start]
            _, d = alternate[start + 1, 1:]
            alternate[start:start + 2] = ((a, b, d), (b, c, d))
        result = compare_silhouettes(source, mesh(source.positions.copy(), alternate), resolution=(32, 32))
        self.assertTrue(all(item['iou'] == 1.0 for item in result['views']))

    def test_translation_keeps_shared_frame_and_changes_coverage(self):
        result = compare_silhouettes(box_mesh(), box_mesh(offset=(0.5, 0., 0.)), resolution=(32, 32))
        z_view = view(result, 'z')
        self.assertLess(z_view['iou'], 1.0)
        self.assertGreater(z_view['lost_coverage'], 0.0)
        self.assertGreater(z_view['added_coverage'], 0.0)

    def test_reversed_winding_preserves_coverage(self):
        source = box_mesh()
        reversed_mesh = mesh(source.positions.copy(), source.triangles[:, ::-1].copy())
        result = compare_silhouettes(source, reversed_mesh, resolution=(24, 24))
        self.assertTrue(all(item['iou'] == 1.0 for item in result['views']))

    def test_removed_triangle_is_reported_as_lost_coverage(self):
        source = box_with_x_protrusion()
        reduced = box_mesh()
        result = compare_silhouettes(source, reduced, resolution=(32, 32), directions=('z',))
        z_view = view(result, 'z')
        self.assertGreater(z_view['lost_coverage'], 0.0)
        self.assertEqual(z_view['added_coverage'], 0.0)
        self.assertIn('difference', z_view)

    def test_resolution_and_hand_sized_mask_metrics(self):
        square = mesh([(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)], [(0,1,2),(0,2,3)])
        result = compare_silhouettes(square, square, resolution=(4, 4), directions=('z',))
        z_view = view(result, 'z')
        self.assertEqual(tuple(result['resolution']), (4, 4))
        self.assertEqual(np.asarray(z_view['source_mask']).shape, (4, 4))
        self.assertEqual(z_view['intersection'], z_view['union'])
        self.assertEqual(z_view['iou'], 1.0)
        self.assertEqual(z_view['lost_coverage'], 0.0)
        self.assertEqual(z_view['added_coverage'], 0.0)

    def test_hand_sized_disjoint_masks_have_exact_coverage(self):
        left = mesh([(-1,-1,0),(0,-1,0),(0,1,0),(-1,1,0)], [(0,1,2),(0,2,3)])
        right = mesh([(0,-1,0),(1,-1,0),(1,1,0),(0,1,0)], [(0,1,2),(0,2,3)])
        z_view = view(compare_silhouettes(left, right, resolution=(4,4), directions=('z',)), 'z')
        self.assertEqual((z_view['intersection'], z_view['union']), (0, 16))
        self.assertEqual((z_view['lost_coverage'], z_view['added_coverage']), (1.0, 1.0))
        self.assertEqual(z_view['iou'], 0.0)

    def test_native_geometry_inputs_union_multiple_meshes(self):
        left = Geometry([box_mesh('a'), box_mesh('b', offset=(5., 0., 0.))])
        right = Geometry([box_mesh('a'), box_mesh('b', offset=(5., 0., 0.))])
        result = compare_silhouettes(left, right, resolution=(12, 12), directions=('z',))
        self.assertEqual(view(result, 'z')['iou'], 1.0)

    def test_empty_and_edge_on_views_are_explicit(self):
        empty = mesh([], np.empty((0, 3), dtype=int), 'empty')
        result = compare_silhouettes(empty, empty, resolution=(8, 8), directions=('x',))
        self.assertEqual(view(result, 'x')['status'], 'empty')
        flat = mesh([(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)], [(0,1,2),(0,2,3)])
        edge = compare_silhouettes(flat, flat, resolution=(8, 8), directions=('x',))
        self.assertEqual(view(edge, 'x')['status'], 'edge_on')

    def test_inputs_are_not_mutated(self):
        source, candidate = box_mesh(), box_mesh(offset=(0.25, 0., 0.))
        before = [(source.positions.copy(), source.triangles.copy()),
                  (candidate.positions.copy(), candidate.triangles.copy())]
        compare_silhouettes(source, candidate, resolution=(16, 16))
        for item, (positions, triangles) in zip((source, candidate), before):
            np.testing.assert_array_equal(item.positions, positions)
            np.testing.assert_array_equal(item.triangles, triangles)

    def test_invalid_resolution_and_workload_are_rejected(self):
        box = box_mesh()
        for resolution in ((0, 8), (8, 0), (1.5, 8), (True, 8), (100000, 100000)):
            with self.subTest(resolution=resolution), self.assertRaises(ValueError):
                compare_silhouettes(box, box, resolution=resolution)
        with self.assertRaises(ValueError):
            compare_silhouettes(box, box, resolution=(8, 8), max_work=1)


if __name__ == '__main__':
    unittest.main()
