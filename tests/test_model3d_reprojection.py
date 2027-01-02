"""Bounded mesh silhouette reprojection against explicit calibrated masks."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_primitives import primitive
from rig_errors import RigError
from model3d_reprojection import compare_silhouettes


def ortho_projection(scale=0.5):
    """Orthographic clip matrix with explicit +/-2 XY gate and valid depth."""
    return np.array([[scale, 0, 0, 0], [0, scale, 0, 0],
                     [0, 0, -0.1, 0], [0, 0, 0, 1]], dtype=float)


def camera(position=(0, 0, 3), rotation=None):
    world = np.eye(4)
    world[:3, 3] = position
    if rotation is not None:
        world[:3, :3] = rotation
    return world


def view(identifier, mask, *, world=None, projection=None, known=None):
    return dict(id=identifier, width=int(mask.shape[1]), height=int(mask.shape[0]),
                world_matrix=camera() if world is None else world,
                projection_matrix=ortho_projection() if projection is None else projection,
                mask=mask, **({} if known is None else {'known': known}))


class Model3DReprojectionTests(unittest.TestCase):
    def setUp(self):
        self.box = primitive('box').mesh
        self.front = np.zeros((4, 4), dtype=bool)
        self.front[1:3, 1:3] = True

    def test_box_matches_independently_computed_front_and_side_masks(self):
        # The unit box spans [-1,1] on each axis. With a +/-2 gate and a 4x4
        # raster, pixel centers at x/y = +/-0.5 are the four covered samples.
        side_rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float)
        side_world = camera((3, 0, 0), side_rotation)
        report = compare_silhouettes(self.box, [
            view('front', self.front), view('side', self.front.copy(), world=side_world)])
        self.assertEqual([item['id'] for item in report['views']], ['front', 'side'])
        for result in report['views']:
            with self.subTest(view=result['id']):
                self.assertEqual(result['intersection'], 4)
                self.assertEqual(result['union'], 4)
                self.assertEqual(result['missed_foreground'], 0)
                self.assertEqual(result['excess_coverage'], 0)
                np.testing.assert_array_equal(result['predicted_mask'], self.front)
                self.assertEqual(result['mask_id'], result['id'])
                self.assertEqual((result['width'], result['height']), (4, 4))

    def test_shifted_camera_changes_coverage_and_reports_discrepancies(self):
        shifted = camera((1, 0, 3))
        result = compare_silhouettes(self.box, [view('shifted', self.front, world=shifted)])['views'][0]
        self.assertLess(result['intersection'], 4)
        self.assertGreater(result['missed_foreground'], 0)
        self.assertGreater(result['excess_coverage'], 0)
        self.assertEqual(int(np.count_nonzero(result['discrepancy_mask'])),
                         result['missed_foreground'] + result['excess_coverage'])
        self.assertTrue(set(np.unique(result['discrepancy_mask'])) <= {0, 1, 2})

    def test_partial_clip_counts_only_in_frame_coverage(self):
        projection = ortho_projection()
        projection[0, 3] = 0.75  # clip the box at the right edge of the raster
        observed = np.zeros_like(self.front)
        observed[1:3, 3] = True
        result = compare_silhouettes(self.box, [view('clipped', observed, projection=projection)])['views'][0]
        self.assertEqual(result['intersection'], 2)
        self.assertEqual(result['predicted_mask'].sum(), 2)
        np.testing.assert_array_equal(result['predicted_mask'], observed)

    def test_hidden_back_triangles_do_not_double_count_coverage(self):
        report = compare_silhouettes(self.box, [view('front', self.front)])['views'][0]
        self.assertEqual(report['predicted_mask'].sum(), 4)
        self.assertEqual(report['union'], 4)

    def test_unknown_pixels_are_excluded_from_metrics_and_discrepancy(self):
        observed = self.front.copy()
        known = np.ones_like(observed)
        known[1, 1] = False
        observed[1, 1] = False
        result = compare_silhouettes(self.box, [view('partial', observed, known=known)])['views'][0]
        self.assertEqual(result['intersection'], 3)
        self.assertEqual(result['union'], 3)
        self.assertEqual(result['missed_foreground'], 0)
        self.assertEqual(result['excess_coverage'], 0)
        self.assertEqual(result['discrepancy_mask'][1, 1], 0)

    def test_contradictory_views_are_reported_independently(self):
        empty = np.zeros_like(self.front)
        results = compare_silhouettes(self.box, [view('front', self.front), view('contradiction', empty)])['views']
        self.assertEqual(results[0]['intersection'], 4)
        self.assertEqual(results[1]['intersection'], 0)
        self.assertEqual(results[1]['excess_coverage'], 4)

    def test_missing_calibration_inconsistent_masks_and_excessive_work_refuse(self):
        incomplete = view('uncalibrated', self.front)
        del incomplete['projection_matrix']
        with self.assertRaises(RigError):
            compare_silhouettes(self.box, [incomplete])
        bad_size = view('bad-size', self.front)
        bad_size['width'] = 3
        with self.assertRaises(RigError):
            compare_silhouettes(self.box, [bad_size])
        with self.assertRaises(RigError):
            compare_silhouettes(self.box, [view('too-much', self.front)], max_work=1)

    def test_inputs_are_not_mutated(self):
        observed = self.front.copy()
        known = np.ones_like(observed)
        original = (observed.copy(), known.copy())
        compare_silhouettes(self.box, [view('stable', observed, known=known)])
        np.testing.assert_array_equal(observed, original[0])
        np.testing.assert_array_equal(known, original[1])


if __name__ == '__main__':
    unittest.main()
