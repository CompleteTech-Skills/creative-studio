"""Offline diffuse environment integration and bounds."""
import hashlib
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np

import lookdev_environment_filter as env_filter
import lookdev_hdri_gen as hdri
from lookdev_textures import decode_texture


class EnvironmentFilterTests(unittest.TestCase):
    def test_generated_hdr_decodes_and_filters_as_scene_linear_rgb(self):
        _, files = hdri.synthesize('physical_sky_day', width=128)
        decoded = decode_texture(files['hdr'].data, role='environment', encoding='linear-srgb')
        result = env_filter.prefilter(decoded.pixels, output_width=16, output_height=8, samples=128)
        self.assertEqual(result.shape, (8, 16, 3))
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(float(result.max()), 1.0)

    def test_uniform_radiance_integrates_to_pi_times_radiance(self):
        radiance = np.array((0.25, 1.5, 4.0))
        image = np.broadcast_to(radiance, (12, 24, 3)).copy()
        result = env_filter.prefilter(image, output_width=8, output_height=4, samples=192)
        expected = np.broadcast_to(np.pi * radiance, result.shape)
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

    def test_one_stop_doubles_radiance_without_clipping(self):
        image = np.full((8, 16, 3), (2.0, 8.0, 32.0))
        base = env_filter.prefilter(image, output_width=8, output_height=4, samples=96)
        raised = env_filter.prefilter(image, output_width=8, output_height=4,
                                      exposure_stops=1, samples=96)
        np.testing.assert_allclose(raised, base * 2.0, rtol=1e-12, atol=0)
        self.assertGreater(float(raised.max()), 32.0)

    def test_seam_patch_wraps_and_rotation_moves_it_right(self):
        image = np.zeros((32, 64, 3), dtype=float)
        image[15:17, 0:3] = (80.0, 30.0, 10.0)
        unrotated = env_filter.prefilter(image, samples=96)
        rotated = env_filter.prefilter(image, rotation_y_degrees=30, samples=96)
        self.assertGreater(float(unrotated[:, -1].sum()), 0.0)
        # A +30 degree yaw transports the bright patch rightward across the seam.
        unrotated_energy = unrotated.sum(axis=(0, 1))
        rotated_energy = rotated.sum(axis=(0, 1))
        np.testing.assert_allclose(rotated_energy, unrotated_energy, rtol=0.025, atol=1e-10)
        self.assertGreater(float(rotated[:, 3:20].sum()), float(unrotated[:, 3:20].sum()))

    def test_resolution_converges_for_a_smooth_asymmetric_environment(self):
        def source(width, height):
            lon = ((np.arange(width) + 0.5) / width - 0.5) * 2 * np.pi
            lat = (0.5 - (np.arange(height) + 0.5) / height) * np.pi
            longitude, latitude = np.meshgrid(lon, lat)
            lobe = np.exp(-((longitude - 0.7) ** 2 / 0.4 + (latitude - 0.3) ** 2 / 0.2))
            return np.stack((0.2 + 3 * lobe, 0.4 + lobe, 0.1 + 0.5 * lobe), axis=-1)

        coarse = env_filter.prefilter(source(64, 32), output_width=12, output_height=6, samples=192)
        fine = env_filter.prefilter(source(128, 64), output_width=12, output_height=6, samples=192)
        np.testing.assert_allclose(fine, coarse, rtol=0.04, atol=0.02)

    def test_input_is_not_mutated_and_invalid_values_are_rejected(self):
        image = np.ones((8, 16, 3), dtype=float)
        image[2, 3] = (2.0, 4.0, 8.0)
        before = image.copy()
        digest = hashlib.sha256(image.tobytes()).digest()
        env_filter.prefilter(image, output_width=8, output_height=4, samples=64)
        np.testing.assert_array_equal(image, before)
        self.assertEqual(hashlib.sha256(image.tobytes()).digest(), digest)
        for value in (np.nan, np.inf, -np.inf):
            broken = image.copy()
            broken[0, 0, 0] = value
            with self.assertRaises((ValueError, RuntimeError)):
                env_filter.prefilter(broken, output_width=4, output_height=2, samples=16)

    def test_dimensions_work_and_controls_are_bounded_before_processing(self):
        image = np.ones((4, 8, 3), dtype=float)
        for kwargs in (
            {'output_width': 0, 'output_height': 2},
            {'output_width': 8, 'output_height': 0},
            {'output_width': 16385, 'output_height': 2},
            {'output_width': 10000, 'output_height': 10000},
            {'samples': 0},
            {'samples': 10**9},
            {'rotation_y_degrees': np.nan},
            {'exposure_stops': np.inf},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, RuntimeError)):
                env_filter.prefilter(image, **kwargs)


if __name__ == '__main__':
    unittest.main()
