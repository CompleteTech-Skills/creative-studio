"""Dolly zoom solves physical focal length against the Camera3D gate."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from camera3d_dolly_zoom import solve_dolly_zoom
from camera3d_math import projection_matrix, project


class DollyZoomTests(unittest.TestCase):
    def setUp(self):
        self.optics = json.loads((ROOT / 'examples/camera3d/optics.json').read_text())
        self.render = json.loads((ROOT / 'examples/camera3d/render.json').read_text())
        self.render.update(width=800, height=600, max_pixels=480000)
        self.world = np.eye(4)
        self.optics['projection']['focal_length_mm'] = 50

    def solve(self, samples=(-2, 0, 2)):
        return solve_dolly_zoom(self.optics, self.render, self.world, 8.0, samples)

    def test_preserves_subject_plane_and_changes_depth_perspective(self):
        result = self.solve()
        self.assertTrue(result['accepted'], result['diagnostics'])
        self.assertEqual([sample['travel_m'] for sample in result['samples']], [-2, 0, 2])
        heights, foreground, background = [], [], []
        for sample in result['samples']:
            p = projection_matrix(sample['optics'], self.render)
            w = sample['world_matrix']
            subject = [project([0, y, -8], w, p, 800, 600)['pixel'][1] for y in (-1, 1)]
            near = [project([0, y, -3], w, p, 800, 600)['pixel'][1] for y in (-.5, .5)]
            far = [project([0, y, -16], w, p, 800, 600)['pixel'][1] for y in (-1, 1)]
            heights.append(abs(subject[1] - subject[0]))
            foreground.append(abs(near[1] - near[0]))
            background.append(abs(far[1] - far[0]))
        self.assertLess(max(heights) - min(heights), 1e-8)
        self.assertGreater(max(foreground) - min(foreground), 1)
        self.assertGreater(max(background) - min(background), 1)

    def test_landscape_portrait_shift_and_nonmutation(self):
        for width, height in ((800, 600), (600, 800)):
            with self.subTest(width=width, height=height):
                self.render.update(width=width, height=height, max_pixels=width * height)
                self.optics['projection'].update(shift_x=.13, shift_y=-.07)
                before = deepcopy((self.optics, self.render, self.world))
                result = self.solve((-1, 1))
                self.assertTrue(result['accepted'], result['diagnostics'])
                self.assertEqual((self.optics, self.render), before[:2])
                np.testing.assert_array_equal(self.world, before[2])
                for sample in result['samples']:
                    self.assertEqual(sample['optics']['projection']['shift_x'], .13)
                    self.assertEqual(sample['optics']['projection']['shift_y'], -.07)

    def test_translated_rotated_camera_and_reversed_sample_order(self):
        angle = np.pi / 4
        self.world[:3, :3] = [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                              [-np.sin(angle), 0, np.cos(angle)]]
        self.world[:3, 3] = [4, 2, -3]
        forward = self.solve((-1, 0, 1))['samples']
        reverse = self.solve((1, 0, -1))['samples']
        self.assertEqual([s['travel_m'] for s in reverse], [1, 0, -1])
        by_travel = {s['travel_m']: s for s in forward}
        for sample in reverse:
            expected = by_travel[sample['travel_m']]
            np.testing.assert_allclose(sample['world_matrix'], expected['world_matrix'])
            self.assertAlmostEqual(sample['focal_length_mm'], expected['focal_length_mm'])

    def test_clipping_and_lens_limits_have_diagnostics(self):
        clipped = solve_dolly_zoom(self.optics, self.render, self.world, 8, (7.95,))
        self.assertFalse(clipped['samples'][0]['accepted'])
        self.assertIn('near clipping', clipped['samples'][0]['diagnostics'][0])
        far_clipped = solve_dolly_zoom(self.optics, self.render, self.world, 8, (-93,))
        self.assertFalse(far_clipped['samples'][0]['accepted'])
        self.assertIn('far clipping', far_clipped['samples'][0]['diagnostics'][0])
        limited = solve_dolly_zoom(self.optics, self.render, self.world, 8, (-20,),
                                   lens_limits_mm=(10, 100))
        self.assertFalse(limited['samples'][0]['accepted'])
        self.assertTrue(limited['samples'][0]['diagnostics'])

    def test_rejects_orthographic_and_nonfinite_depths(self):
        self.optics['projection'] = dict(type='orthographic', orthographic_height_m=4,
                                         shift_x=0, shift_y=0, near_clip_m=.1, far_clip_m=100)
        with self.assertRaisesRegex(ValueError, 'perspective'):
            self.solve()
        self.optics['projection']['type'] = 'perspective'
        for depth in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                solve_dolly_zoom(self.optics, self.render, self.world, depth, (0,))
        for travel in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(travel=travel), self.assertRaises(ValueError):
                self.solve((travel,))


if __name__ == '__main__':
    unittest.main()
