"""In-memory linear compositing contracts; NumPy is an optional dependency."""
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

try:
    import numpy as np
except ImportError:
    np = None


class ImportTests(unittest.TestCase):
    def test_import_does_not_load_numpy(self):
        code = "import sys; import vfx_compositor_fx; assert 'numpy' not in sys.modules"
        subprocess.run([sys.executable, '-c', code], check=True,
                       env={**__import__('os').environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'scripts')})


@unittest.skipIf(np is None, 'NumPy is optional')
class CompositorTests(unittest.TestCase):
    def setUp(self):
        import vfx_compositor_fx as fx
        self.fx = fx
        y, x = np.mgrid[:16, :24]
        self.rgb = np.stack((x / 8, y / 8, (x + y) / 8), axis=-1).astype(np.float32)
        self.depth = np.ones((16, 24), dtype=np.float32)
        self.mask = np.ones_like(self.depth)
        self.mask[:, :6] = 0

    def test_heat_mask_and_identity(self):
        result = self.fx.apply_heat_haze(self.rgb, self.depth, self.mask, 0.4, 2, 0.15)
        np.testing.assert_array_equal(result[:, :6].view(np.uint32), self.rgb[:, :6].view(np.uint32))
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(np.max(np.abs(result[:, 6:] - self.rgb[:, 6:])), 0.01)
        result = self.fx.apply_heat_haze(self.rgb, self.depth, self.mask, 0.4, 0, 0.15)
        np.testing.assert_array_equal(result.view(np.uint32), self.rgb.view(np.uint32))

    def test_heat_smooth_motion_and_boundary(self):
        a = self.fx.apply_heat_haze(self.rgb, self.depth, None, 0.4, 2, 0.15)
        b = self.fx.apply_heat_haze(self.rgb, self.depth, None, 0.401, 2, 0.15)
        self.assertGreater(np.max(np.abs(a - b)), 0)
        self.assertLess(np.max(np.abs(a - b)), 0.01)
        self.assertGreaterEqual(a.min(), self.rgb.min())
        self.assertLessEqual(a.max(), self.rgb.max())
        np.testing.assert_array_equal(a, self.fx.apply_heat_haze(self.rgb, self.depth, None, 0.4, 2, 0.15))

    def test_haze_monotonic_hdr_and_mask(self):
        depth = np.broadcast_to(np.arange(24, dtype=np.float32), (16, 24))
        rgb = np.full_like(self.rgb, 4)
        result = self.fx.apply_aerial_haze(rgb, depth, (2, 2, 2), 0.1)
        self.assertTrue(np.all(np.diff(result[0, :, 0]) < 0))
        np.testing.assert_allclose(result[0, :, 0], 2 + 2 * np.exp(-0.1 * depth[0]), rtol=1e-6)
        self.assertGreater(result.min(), 1)
        masked = self.fx.apply_aerial_haze(rgb, depth, (2, 2, 2), 0.1, self.mask)
        np.testing.assert_array_equal(masked[:, :6].view(np.uint32), rgb[:, :6].view(np.uint32))

    def test_reject_invalid_inputs(self):
        for depth in (self.depth[:, :-1], np.full_like(self.depth, np.nan), np.full_like(self.depth, -1)):
            with self.subTest(depth=depth.shape), self.assertRaises(ValueError):
                self.fx.apply_heat_haze(self.rgb, depth, self.mask, 0, 1, 1)
            with self.assertRaises(ValueError):
                self.fx.apply_aerial_haze(self.rgb, depth, (1, 1, 1), 0.1)
        for mask in (self.mask[:-1], np.full_like(self.mask, np.nan), np.full_like(self.mask, 1.1)):
            with self.assertRaises(ValueError):
                self.fx.apply_heat_haze(self.rgb, self.depth, mask, 0, 1, 1)
            with self.assertRaises(ValueError):
                self.fx.apply_aerial_haze(self.rgb, self.depth, (1, 1, 1), 0.1, mask)
        with self.assertRaises(ValueError):
            self.fx.apply_aerial_haze(self.rgb, self.depth, (1, 1, 1), -1)
