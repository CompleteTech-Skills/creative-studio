"""Actual shifted orthographic screen-ray regression for Camera3D math."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import camera3d_math as camera


class ShiftedOrthographicScreenRays(unittest.TestCase):
    def setUp(self):
        self.optics = json.loads((ROOT / 'examples/camera3d/optics.json').read_text())
        self.render = json.loads((ROOT / 'examples/camera3d/render.json').read_text())
        self.optics['projection'] = dict(
            type='orthographic', orthographic_height_m=4.0,
            shift_x=0.15, shift_y=-0.10,
            near_clip_m=0.25, far_clip_m=8.0,
        )
        self.render.update(width=360, height=240, overscan=1.0,
                           pixel_aspect={'numerator': 1, 'denominator': 1},
                           max_pixels=86400)
        self.world = camera.world_transform(
            dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1]))
        self.projection = camera.projection_matrix(self.optics, self.render)

    def expected_near_origin(self, pixel):
        """Invert documented top-left raster and shifted orthographic gate formulas."""
        width, height = self.render['width'], self.render['height']
        orthographic_height = self.optics['projection']['orthographic_height_m']
        aspect = width / height  # square pixels
        ndc_x = 2 * pixel[0] / width - 1
        ndc_y = 1 - 2 * pixel[1] / height
        shift_x = self.optics['projection']['shift_x']
        shift_y = self.optics['projection']['shift_y']
        return np.array([
            (ndc_x / 2 - shift_x) * orthographic_height * aspect,
            (ndc_y / 2 - shift_y) * orthographic_height,
            -self.optics['projection']['near_clip_m'],
        ])

    def test_shifted_pixels_have_expected_parallel_rays_and_clip_endpoints(self):
        pixels = ([180, 120], [45, 60], [300, 210])
        expected_xy = ([-0.9, 0.4], [-3.15, 1.4], [1.1, -1.1])
        far = self.optics['projection']['far_clip_m']
        near = self.optics['projection']['near_clip_m']

        for pixel, xy in zip(pixels, expected_xy):
            with self.subTest(pixel=pixel):
                origin, direction = camera.screen_ray(
                    pixel, self.world, self.projection,
                    self.render['width'], self.render['height'])
                expected = self.expected_near_origin(pixel)
                np.testing.assert_allclose(expected[:2], xy, rtol=0, atol=1e-12)
                np.testing.assert_allclose(origin, expected, rtol=0, atol=1e-12)
                np.testing.assert_allclose(direction, [0, 0, -1], rtol=0, atol=1e-12)
                self.assertAlmostEqual(float(np.linalg.norm(direction)), 1.0, places=12)

                far_endpoint = origin + direction * (far - near)
                for point, depth_ndc in ((origin, -1), (far_endpoint, 1)):
                    projected = camera.project(
                        point, self.world, self.projection,
                        self.render['width'], self.render['height'])
                    np.testing.assert_allclose(projected['pixel'], pixel, rtol=0, atol=1e-10)
                    self.assertAlmostEqual(projected['ndc'][2], depth_ndc, places=12)
                    self.assertTrue(projected['inside'])

    def test_translation_offsets_near_origins_in_world_space(self):
        translated = camera.world_transform(
            dict(translation=[3.0, -2.0, 5.0], rotation=[0, 0, 0, 1], scale=[1, 1, 1]))
        offset = np.array([3.0, -2.0, 5.0])
        for pixel in ([180, 120], [45, 60], [300, 210]):
            with self.subTest(pixel=pixel):
                origin, direction = camera.screen_ray(
                    pixel, translated, self.projection,
                    self.render['width'], self.render['height'])
                np.testing.assert_allclose(origin, self.expected_near_origin(pixel) + offset,
                                           rtol=0, atol=1e-12)
                np.testing.assert_allclose(direction, [0, 0, -1], rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
