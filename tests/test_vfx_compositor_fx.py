"""In-memory linear compositing contracts; NumPy is an optional dependency."""
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class ImportTests(unittest.TestCase):
    def test_import_does_not_load_numpy(self):
        code = "import sys; import vfx_compositor_fx; assert 'numpy' not in sys.modules"
        subprocess.run([sys.executable, '-S', '-c', code], check=True,
                       env={**__import__('os').environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'scripts')})


try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'NumPy is optional')
class SpatialEffectsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import vfx_compositor_fx as fx
        cls.fx = fx

    def setUp(self):
        self.rgb = np.full((12, 16, 3), 0.25, dtype=np.float32)
        self.depth = np.full((12, 16), 3.0, dtype=np.float32)
        self.transform = np.eye(4, dtype=np.float64)

    def test_caustics_are_deterministic_world_anchored_and_non_mutating(self):
        source, depth, transform = self.rgb.copy(), self.depth.copy(), self.transform.copy()
        result = self.fx.apply_caustics_overlay(
            self.rgb, self.depth, self.transform, scale=0.7, intensity=0.8)
        again = self.fx.apply_caustics_overlay(
            self.rgb, self.depth, self.transform, scale=0.7, intensity=0.8)
        np.testing.assert_array_equal(result, again)
        self.assertTrue(np.isfinite(result).all())
        self.assertFalse(np.array_equal(result, self.rgb))
        np.testing.assert_array_equal(self.rgb, source)
        np.testing.assert_array_equal(self.depth, depth)
        np.testing.assert_array_equal(self.transform, transform)
        # Transform translation makes image B's first columns represent the
        # same world coordinates as image A's columns two onward.
        shifted = self.transform.copy()
        shifted[0, 3] = 2.0
        other = self.fx.apply_caustics_overlay(
            self.rgb, self.depth, shifted, scale=0.7, intensity=0.8)
        np.testing.assert_allclose(result[:, 2:], other[:, :-2], rtol=0, atol=1e-6)

    def test_caustics_scale_and_intensity_change_the_pattern(self):
        low = self.fx.apply_caustics_overlay(
            self.rgb, self.depth, self.transform, scale=0.25, intensity=0.35)
        high_intensity = self.fx.apply_caustics_overlay(
            self.rgb, self.depth, self.transform, scale=0.25, intensity=0.9)
        other_scale = self.fx.apply_caustics_overlay(
            self.rgb, self.depth, self.transform, scale=1.1, intensity=0.35)
        self.assertGreater(np.max(np.abs(high_intensity - self.rgb)),
                           np.max(np.abs(low - self.rgb)))
        self.assertGreater(np.max(np.abs(other_scale - low)), 1e-5)

    def test_caustics_zero_mask_is_bit_identical(self):
        result = self.fx.apply_caustics_overlay(
            self.rgb, self.depth, self.transform, scale=0.6, intensity=1,
            mask=np.zeros_like(self.depth))
        np.testing.assert_array_equal(result.view(np.uint32), self.rgb.view(np.uint32))

    def test_caustics_reject_invalid_projection(self):
        for matrix in (np.eye(3), np.full((4, 4), np.nan), np.zeros((4, 4))):
            with self.subTest(matrix=matrix.shape), self.assertRaises(ValueError):
                self.fx.apply_caustics_overlay(
                    self.rgb, self.depth, matrix, scale=0.5, intensity=0.5)

    def test_aerial_haze_height_falloff_reduces_extinction(self):
        height = np.broadcast_to(np.array([[1.0, 5.0]], dtype=np.float32), (12, 2))
        rgb = np.ones((12, 2, 3), dtype=np.float32)
        with_falloff = self.fx.apply_aerial_haze(
            rgb, np.ones((12, 2), dtype=np.float32), (0, 0, 0), density=0.4,
            height_falloff=0.5, height=height)
        self.assertTrue(np.all(with_falloff[:, 1] > with_falloff[:, 0]))
        self.assertTrue(np.isfinite(with_falloff).all())

    def test_aerial_haze_zero_mask_and_distance_only_default(self):
        result = self.fx.apply_aerial_haze(
            self.rgb, self.depth, (1, 1, 1), density=0.4,
            mask=np.zeros_like(self.depth), height_falloff=0.7,
            height=np.ones_like(self.depth))
        np.testing.assert_array_equal(result.view(np.uint32), self.rgb.view(np.uint32))
        default = self.fx.apply_aerial_haze(
            self.rgb, self.depth, (1, 1, 1), density=0.4)
        explicit = self.fx.apply_aerial_haze(
            self.rgb, self.depth, (1, 1, 1), density=0.4, height_falloff=0)
        np.testing.assert_array_equal(default, explicit)
