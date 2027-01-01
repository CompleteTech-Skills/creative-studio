"""Calibrated silhouette carving uses explicit evidence and camera conventions."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_visual_hull import carve_visual_hull
from rig_errors import RigError


class VisualHullTests(unittest.TestCase):
    def setUp(self):
        # Canonical Y-up, local -Z camera. For these orthographic fixtures, x
        # and y NDC span [-1, 1] and depth is deliberately not used for carving.
        self.projection = np.array([
            [1., 0, 0, 0], [0, 1., 0, 0],
            [0, 0, -1., 0], [0, 0, 0, 1.],
        ])
        self.identity = np.eye(4)
        # Camera local -Z points along world +X; its camera x axis is world +Z.
        self.from_x = np.array([
            [0., 0, -1., 0], [0, 1., 0, 0],
            [1., 0, 0, 0], [0, 0, 0, 1.],
        ])

    def view(self, identifier, mask, world=None, projection=None, coverage=None):
        result = dict(id=identifier, mask=np.asarray(mask, dtype=bool),
                      world_matrix=self.identity if world is None else world,
                      projection_matrix=self.projection if projection is None else projection)
        if coverage is not None:
            result['coverage'] = np.asarray(coverage, dtype=bool)
        return result

    def carve(self, views, **kwargs):
        return carve_visual_hull([[-1, -1, -1], [1, 1, 1]], [2, 2, 2], views, **kwargs)

    def test_orthogonal_masks_have_known_three_axis_intersection_and_inferred_label(self):
        # First raster selects -X,-Y in front of its -Z camera; the rotated
        # raster selects +Z,-Y while looking along world +X.
        raster = np.array([[False, False], [False, True]])
        result = self.carve([self.view('xy', raster),
                             self.view('zy', raster, world=self.from_x)])
        self.assertEqual(result['occupancy_label'], 'inferred')
        self.assertEqual(result['retained_count'], 1)
        self.assertEqual(result['retained_cells'], [(1, 0, 1)])

    def test_asymmetric_camera_projection_shift_changes_selected_voxel(self):
        mask = np.array([[True, False], [False, False]])
        shifted = self.projection.copy()
        shifted[0, 3] = -1.0
        base = self.carve([self.view('cam', mask)])
        moved = self.carve([self.view('cam', mask, projection=shifted)])
        self.assertNotEqual(base['retained_cells'], moved['retained_cells'])
        self.assertEqual(moved['retained_cells'], [(1, 1, 0)])

    def test_unknown_coverage_does_not_count_as_background_or_support(self):
        foreground = np.ones((2, 2), dtype=bool)
        no_coverage = np.zeros((2, 2), dtype=bool)
        result = self.carve([self.view('positive', foreground),
                             self.view('unknown', np.zeros((2, 2), dtype=bool), coverage=no_coverage)])
        self.assertEqual(result['retained_count'], 4)
        no_positive = self.carve([self.view('unknown', foreground, coverage=no_coverage)])
        self.assertEqual(no_positive['retained_count'], 0)

    def test_known_background_contradictions_include_source_view_ids(self):
        positive = self.view('silhouette', np.ones((2, 2), dtype=bool))
        negative = self.view('occluder-camera', np.zeros((2, 2), dtype=bool))
        result = self.carve([positive, negative])
        self.assertEqual(result['retained_count'], 0)
        contradictions = {entry['view_id']: entry['count'] for entry in result['contradictions']}
        self.assertGreater(contradictions['occluder-camera'], 0)

    def test_pixel_center_assignment_uses_camera3d_top_left_edge_coordinates(self):
        # The camera sees only z-negative centers. Their x/y projections use
        # edge coordinates and the lower-right pixel center at (1.5, 1.5).
        mask = np.array([[False, False], [False, True]])
        result = self.carve([self.view('pixel-centers', mask)])
        self.assertEqual(result['retained_cells'], [(1, 0, 0)])

    def test_positive_support_is_required(self):
        result = self.carve([self.view('all-unknown', np.ones((2, 2), dtype=bool),
                                       coverage=np.zeros((2, 2), dtype=bool))])
        self.assertEqual(result['retained_cells'], [])

    def test_missing_calibration_and_invalid_transform_are_rejected(self):
        view = self.view('uncalibrated', np.ones((2, 2), dtype=bool))
        del view['projection_matrix']
        with self.assertRaises(RigError):
            self.carve([view])
        scaled = self.identity.copy()
        scaled[0, 0] = 2
        with self.assertRaises(RigError):
            self.carve([self.view('scaled-camera', np.ones((2, 2), dtype=bool), world=scaled)])

    def test_cell_and_view_work_limits_are_checked(self):
        with self.assertRaises(RigError):
            carve_visual_hull([[-1, -1, -1], [1, 1, 1]], [100, 100, 100], [], max_cells=100)
        views = [self.view('a', np.ones((2, 2), dtype=bool)),
                 self.view('b', np.ones((2, 2), dtype=bool))]
        with self.assertRaises(RigError):
            self.carve(views, max_view_work=1)

    def test_chunking_preserves_results(self):
        views = [self.view('xy', np.array([[False, False], [False, True]])),
                 self.view('zy', np.array([[False, False], [False, True]]), world=self.from_x)]
        whole = self.carve(views, chunk_size=8)
        chunked = self.carve(views, chunk_size=1)
        self.assertEqual(whole['retained_cells'], chunked['retained_cells'])
        self.assertEqual(whole['contradictions'], chunked['contradictions'])


if __name__ == '__main__':
    unittest.main()
