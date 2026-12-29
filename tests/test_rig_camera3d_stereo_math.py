"""Numeric stereo geometry, independent of any render backend."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import camera3d_math as camera
from camera3d_stereo_math import compute_stereo_pair, check_stereo_comfort


class StereoMath(unittest.TestCase):
    def setUp(self):
        self.optics = json.loads((ROOT / 'examples/camera3d/optics.json').read_text())
        self.render = json.loads((ROOT / 'examples/camera3d/render.json').read_text())
        self.optics['projection'].update(shift_x=.13, shift_y=-.17, sensor_fit='vertical')
        self.render.update(overscan=1.5, pixel_aspect={'numerator': 2, 'denominator': 1}, max_pixels=200000)
        self.world = camera.world_transform(dict(translation=[3, -2, 5],
            rotation=camera.euler_xyz([.3, -.5, .2]).tolist(), scale=[1, 1, 1]))
        self.pair = compute_stereo_pair(self.optics, self.render, self.world, .064, 4)

    def point(self, x, y, depth):
        return camera.camera_to_world([x, y, -depth], self.world)

    def pixels(self, point):
        return [camera.project(point, self.pair[eye]['world'], self.pair[eye]['projection'],
                               self.render['width'], self.render['height'])['pixel']
                for eye in ('left', 'right')]

    def test_rotated_plane_and_disparity(self):
        for eye, offset in (('left', -.032), ('right', .032)):
            expected = self.world @ np.array([offset, 0, 0, 1])
            np.testing.assert_allclose(self.pair[eye]['world'][:3, 3], expected[:3])
            np.testing.assert_allclose(self.pair[eye]['world'][:3, :3], self.world[:3, :3])
        for x in (-2, 0, 2):
            for y in (-1, 0, 1):
                left, right = self.pixels(self.point(x, y, 4))
                np.testing.assert_allclose(left, right, atol=1e-6, rtol=0)
        disparities = []
        for depth in (1, 8):
            left, right = self.pixels(self.point(.7, .5, depth))
            self.assertAlmostEqual(left[1], right[1], places=10)
            disparities.append(left[0] - right[0])
        self.assertLess(disparities[0] * disparities[1], 0)

    def test_comfort_and_invalid_points(self):
        result = check_stereo_comfort([self.point(0, 0, 4), self.point(0, 0, .3)], self.pair, 1)
        self.assertTrue(result[0]['comfortable'])
        self.assertFalse(result[1]['comfortable'])
        self.assertGreater(result[1]['angular_disparity_deg'], 1)
        for depth in (0, -1):
            with self.assertRaisesRegex(ValueError, 'behind|eye'):
                check_stereo_comfort([self.point(0, 0, depth)], self.pair, 1)

    def test_inputs_and_preservation(self):
        original = deepcopy(self.optics)
        pair = compute_stereo_pair(self.optics, self.render, self.world, .064, 4)
        self.assertEqual(original, self.optics)
        central = camera.projection_matrix(self.optics, self.render)
        for eye in ('left', 'right'):
            projection = pair[eye]['projection']
            self.assertEqual(projection[1, 2], central[1, 2])
            self.assertEqual(projection[0, 0], central[0, 0])
        zero = compute_stereo_pair(self.optics, self.render, self.world, 0, 4)
        for eye in ('left', 'right'):
            np.testing.assert_allclose(zero[eye]['projection'], central, rtol=0, atol=0)
            np.testing.assert_allclose(zero[eye]['world'], self.world, rtol=0, atol=0)
        for spacing, convergence in ((-.1, 4), (.064, 0), (float('nan'), 4), (True, 4)):
            with self.assertRaises(ValueError):
                compute_stereo_pair(self.optics, self.render, self.world, spacing, convergence)
        ortho = deepcopy(self.optics)
        ortho['projection'] = dict(type='orthographic', orthographic_height_m=3,
            shift_x=0, shift_y=0, near_clip_m=.1, far_clip_m=100)
        with self.assertRaisesRegex(ValueError, 'perspective'):
            compute_stereo_pair(ortho, self.render, self.world, .064, 4)
        for threshold in (-1, float('nan'), True):
            with self.assertRaises(ValueError):
                check_stereo_comfort([], pair, threshold)


if __name__ == '__main__':
    unittest.main()
