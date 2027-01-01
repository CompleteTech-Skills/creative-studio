"""Hand-computed reference checks for offline LookDev texture sampling."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import lookdev_sampling as sampling
from lookdev_textures import DecodedTexture
from rig_errors import RigError


def texture(pixels, role='base-color', encoding='linear-srgb'):
    return DecodedTexture(np.asarray(pixels, dtype=np.float32), 'fixture', '0' * 64,
                          role, encoding)


class LookdevSamplingTests(unittest.TestCase):
    def setUp(self):
        # Top-down rows; all channels intentionally asymmetric.
        self.image = texture([
            [[1., 0., 0., 1.], [0., 1., 0., 1.]],
            [[0., 0., 1., 1.], [1., 1., 1., 1.]],
        ])

    def test_texel_centers_and_v_points_to_top_row(self):
        np.testing.assert_allclose(sampling.sample_texture(self.image, (0.25, 0.75), filter='nearest'), [1., 0., 0., 1.])
        np.testing.assert_allclose(sampling.sample_texture(self.image, (0.75, 0.75), filter='nearest'), [0., 1., 0., 1.])
        np.testing.assert_allclose(sampling.sample_texture(self.image, (0.25, 0.25), filter='nearest'), [0., 0., 1., 1.])

    def test_bilinear_at_center_between_four_taps(self):
        actual = sampling.sample_texture(self.image, (0.5, 0.5), filter='bilinear', wrap='clamp')
        np.testing.assert_allclose(actual, [0.5, 0.5, 0.5, 1.], rtol=0, atol=1e-6)

    def test_rotation_is_applied_about_uv_center(self):
        actual = sampling.sample_texture(self.image, (0.25, 0.75), filter='nearest', rotation=np.pi / 2)
        np.testing.assert_allclose(actual, [0., 0., 1., 1.], rtol=0, atol=1e-6)

    def test_negative_uv_repeat_wraps_each_bilinear_tap(self):
        actual = sampling.sample_texture(self.image, (0., 0.75), filter='bilinear', wrap='repeat')
        np.testing.assert_allclose(actual, [0.5, 0.5, 0., 1.], rtol=0, atol=1e-6)
        negative = sampling.sample_texture(self.image, (-0.25, 0.75), filter='nearest', wrap='repeat')
        np.testing.assert_allclose(negative, [0., 1., 0., 1.], rtol=0, atol=1e-6)

    def test_mirror_wraps_each_tap_and_none_rejects_outside(self):
        mirrored = sampling.sample_texture(self.image, (0., 0.75), filter='bilinear', wrap='mirror')
        np.testing.assert_allclose(mirrored, [1., 0., 0., 1.], rtol=0, atol=1e-6)
        with self.assertRaises(RigError):
            sampling.sample_texture(self.image, (-0.1, 0.75), filter='nearest', wrap='none')

    def test_clamp_edges_duplicate_edge_taps(self):
        actual = sampling.sample_texture(self.image, (-3., 1.25), filter='bilinear', wrap='clamp')
        np.testing.assert_allclose(actual, [1., 0., 0., 1.], rtol=0, atol=1e-6)

    def test_half_lod_blends_adjacent_mip_levels(self):
        coarse = texture(np.full((1, 1, 4), [0.2, 0.4, 0.6, 0.8], dtype=np.float32))
        levels = [coarse.pixels]
        actual = sampling.sample_texture(self.image, (0.25, 0.75), lod=0.5, levels=levels, filter='bilinear', wrap='clamp')
        np.testing.assert_allclose(actual, [0.6, 0.2, 0.3, 0.9], rtol=0, atol=1e-6)

    def test_data_values_are_not_color_converted_and_one_pixel_axes_work(self):
        data = texture([[[0.125], [0.875]]], role='roughness', encoding='data')
        actual = sampling.sample_texture(data, (0.5, 0.5), filter='bilinear', wrap='clamp')
        np.testing.assert_allclose(actual, [0.5], rtol=0, atol=1e-6)
        vertical = texture([[[0.2]], [[0.8]]], role='roughness', encoding='data')
        actual = sampling.sample_texture(vertical, (0.5, 0.5), filter='bilinear', wrap='clamp')
        np.testing.assert_allclose(actual, [0.5], rtol=0, atol=1e-6)

    def test_rejects_invalid_dimensions_levels_and_nonfinite_uv(self):
        for pixels in (np.empty((0, 2, 4)), np.empty((2, 2, 0)), np.zeros((2, 2, 5))):
            with self.subTest(shape=pixels.shape), self.assertRaises((ValueError, RigError)):
                sampling.sample_texture(texture(pixels), (0.5, 0.5))
        for uv in ((float('nan'), 0.5), (0.5, float('inf'))):
            with self.subTest(uv=uv), self.assertRaises((ValueError, RigError)):
                sampling.sample_texture(self.image, uv)
        coarse = texture(np.zeros((1, 1, 4)))
        for lod in (-0.1, 2.0, float('nan')):
            with self.subTest(lod=lod), self.assertRaises((ValueError, RigError)):
                sampling.sample_texture(self.image, (0.5, 0.5), lod=lod, levels=[self.image, coarse])
        with self.assertRaises((ValueError, RigError)):
            sampling.sample_texture(self.image, (0.5, 0.5), levels=[self.image])

    def test_sample_work_is_bounded_by_level_count(self):
        with self.assertRaises((ValueError, RigError)):
            sampling.sample_texture(self.image, (0.5, 0.5), levels=[self.image] * 100, lod=0)
        with self.assertRaises(RigError):
            sampling.sample_texture(self.image, (0.5, 0.5), levels=(level for level in ()))


if __name__ == '__main__':
    unittest.main()
