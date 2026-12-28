import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vfx_volume_fields import cumulus_density


class DensityTests(unittest.TestCase):
    def test_seed_bounds_and_padded_faces(self):
        kwargs = dict(dimensions=(19, 18, 17), seed=42, max_density=2.5,
                      frequency=3, octaves=3, persistence=0.6, slab_depth=4)
        a = cumulus_density(**kwargs)
        b = cumulus_density(**kwargs)
        c = cumulus_density(**{**kwargs, 'seed': 43})
        self.assertEqual(a.shape, kwargs['dimensions'])
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertFalse(np.array_equal(a, c))
        self.assertTrue(np.isfinite(a).all())
        self.assertGreater(a.max(), 0)
        self.assertGreaterEqual(a.min(), 0)
        self.assertLessEqual(a.max(), 2.5)
        for axis in range(3):
            for face in (0, -1):
                self.assertTrue((np.take(a, face, axis=axis) == 0).all())

    def test_slab_independence_and_noise_settings(self):
        args = dict(dimensions=(15, 14, 13), seed=7)
        a = cumulus_density(**args, slab_depth=1)
        b = cumulus_density(**args, slab_depth=5)
        c = cumulus_density(**args, frequency=5, octaves=1)
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertFalse(np.array_equal(a, c))
        self.assertTrue((cumulus_density(**args, max_density=0) == 0).all())


if __name__ == '__main__':
    unittest.main()
