import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from vfx_volume_fields import cumulus_density

NUMPY = importlib.util.find_spec('numpy') is not None


class ValidationTests(unittest.TestCase):
    def test_bad_requests_and_memory_limit_before_numpy(self):
        for kwargs in (
            {'dimensions': (100000, 100000, 100000)},
            {'dimensions': (10, 10, 10), 'memory_limit': 4000},
            {'dimensions': (2, 10, 10)},
            {'dimensions': (10, 10, 10), 'seed': -1},
            {'dimensions': (10, 10, 10), 'max_density': float('nan')},
            {'dimensions': (10, 10, 10), 'octaves': 0},
            {'dimensions': (10, 10, 10), 'frequency': float('inf')},
        ):
            with self.subTest(kwargs=kwargs), patch('vfx_volume_fields._numpy', side_effect=AssertionError('allocated')):
                with self.assertRaises(RigError):
                    cumulus_density(**kwargs)


@unittest.skipUnless(NUMPY, 'NumPy is optional')
class DensityTests(unittest.TestCase):
    def test_seed_bounds_and_padded_faces(self):
        import numpy as np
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
        import numpy as np
        args = dict(dimensions=(15, 14, 13), seed=7)
        a = cumulus_density(**args, slab_depth=1)
        b = cumulus_density(**args, slab_depth=5)
        c = cumulus_density(**args, frequency=5, octaves=1)
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertFalse(np.array_equal(a, c))
        self.assertTrue((cumulus_density(**args, max_density=0) == 0).all())


if __name__ == '__main__':
    unittest.main()
