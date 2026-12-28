"""Offline lens and LUT acceptance on a straight-alpha color chart."""
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from camera3d_lens_fx import LensProfile, apply_lens_fx
import lookdev_cube_lut as cube


def make_chart():
    y, x = np.indices((43, 67))
    pixels = np.empty((43, 67, 4), dtype=np.uint8)
    pixels[..., 0] = x * 3
    pixels[..., 1] = y * 5
    pixels[..., 2] = (2 * x + 3 * y) % 256
    pixels[..., 3] = (3 * x + 5 * y) % 256
    pixels[8:18, 44:54, :3] = (245, 40, 80)
    pixels[23:32, 7:19, :3] = (30, 190, 120)
    return Image.fromarray(pixels, 'RGBA')


def reference_sample(pixels, x, y, profile):
    """Invert the forward model by fixed-point iteration, then sample by hand."""
    height, width = pixels.shape[:2]
    tx, ty = x / (width - 1), y / (height - 1)
    sx, sy = tx, ty
    for _ in range(100):
        dx, dy = sx - profile.cx, sy - profile.cy
        radius2 = dx * dx + dy * dy
        radial = 1 + profile.k1 * radius2 + profile.k2 * radius2 ** 2
        ox = dx * (radial - 1) + 2 * profile.p1 * dx * dy + profile.p2 * (radius2 + 2 * dx * dx)
        oy = dy * (radial - 1) + profile.p1 * (radius2 + 2 * dy * dy) + 2 * profile.p2 * dx * dy
        sx, sy = tx - ox, ty - oy
    sx = min(1, max(0, sx)) * (width - 1)
    sy = min(1, max(0, sy)) * (height - 1)
    x0, y0 = int(sx), int(sy)
    x1, y1 = min(x0 + 1, width - 1), min(y0 + 1, height - 1)
    fx, fy = sx - x0, sy - y0
    return sum(pixels[yy, xx].astype(float) * weight for xx, yy, weight in (
        (x0, y0, (1-fx)*(1-fy)), (x1, y0, fx*(1-fy)),
        (x0, y1, (1-fx)*fy), (x1, y1, fx*fy)))


class LensGradeAcceptance(unittest.TestCase):
    def test_chart_warp_and_serialized_agx_grade(self):
        chart = make_chart()
        pixels = np.asarray(chart)
        profile = LensProfile(cx=.43, cy=.56, k1=.22, k2=-.015, p1=.008, p2=-.006)
        identity = np.asarray(apply_lens_fx(chart, LensProfile()))
        np.testing.assert_array_equal(identity, pixels)
        warped = np.asarray(apply_lens_fx(chart, profile))
        # The red patch is off-center: its edge must move by more than rounding.
        self.assertGreater(np.max(np.abs(warped[8:18, 44:59, 0].astype(int)
                                         - pixels[8:18, 44:59, 0].astype(int))), 20)
        normalized = warped.astype(np.float64) / 255.0
        identity_lut = cube.parse_cube(cube.serialize_cube(cube.generate_cube('identity', size=17)))
        np.testing.assert_allclose(cube.apply_cube(identity_lut, normalized,
                                   pixel_encoding='srgb', lut_encoding='srgb'), normalized,
                                   rtol=0, atol=1e-12)
        data = cube.serialize_cube(cube.generate_cube('agx_punchy_curve', size=33))
        lut = cube.parse_cube(data)
        graded = cube.apply_cube(lut, normalized, pixel_encoding='srgb', lut_encoding='log2-srgb')
        np.testing.assert_array_equal(graded[..., 3], normalized[..., 3])
        # Independent inverse and bilinear reference, including a patch edge and ramps.
        for x, y in ((50, 11), (46, 15), (12, 27), (37, 30), (60, 38), (3, 3)):
            with self.subTest(x=x, y=y):
                sample = reference_sample(pixels, x, y, profile)
                # The warp rounds straight RGBA to uint8: at most half a code value.
                np.testing.assert_allclose(warped[y, x], sample, rtol=0, atol=.501)
                # Compute the analytic reference from the actual quantized sample;
                # the documented size-33 LUT maximum error is 0.09 in sRGB.
                srgb = warped[y, x, :3].astype(float) / 255
                linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
                np.testing.assert_allclose(graded[y, x, :3], cube.agx_punchy(linear), rtol=0, atol=.09)
        replay = np.asarray(apply_lens_fx(chart, profile)).astype(np.float64) / 255
        np.testing.assert_array_equal(replay, normalized)
        np.testing.assert_array_equal(cube.apply_cube(cube.parse_cube(data), replay,
                                      pixel_encoding='srgb', lut_encoding='log2-srgb'), graded)


if __name__ == '__main__':
    unittest.main()
