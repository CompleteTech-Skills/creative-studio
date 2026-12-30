import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from vfx_volume_fields import cumulus_density, density_field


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
            {'dimensions': (10, 10)},
        ):
            with self.subTest(kwargs=kwargs), patch('vfx_volume_fields._numpy', side_effect=AssertionError('allocated')):
                with self.assertRaises(RigError):
                    cumulus_density(**kwargs)

    def test_unknown_preset_and_memory_rejection_precede_numpy(self):
        for kwargs in (
            {'dimensions': (9, 11, 13), 'preset': 'unknown'},
            {'dimensions': (9, 11, 13), 'memory_limit': 4000},
        ):
            with self.subTest(kwargs=kwargs), patch('vfx_volume_fields._numpy', side_effect=AssertionError('allocated')):
                with self.assertRaises(RigError):
                    density_field(**kwargs)


class PresetTests(unittest.TestCase):
    def test_cumulus_wrapper_retains_cumulus_preset(self):
        import numpy as np

        kwargs = {'seed': 31, 'max_density': 0.75, 'frequency': 2,
                  'octaves': 2, 'slab_depth': 2}
        self.assertTrue(np.array_equal(
            cumulus_density((9, 13, 17), **kwargs),
            density_field((9, 13, 17), preset='cumulus_density', **kwargs)))

    def test_presets_are_finite_bounded_float32_with_empty_outer_faces(self):
        import numpy as np

        dimensions = (13, 17, 21)  # noncubic (height, y, x)
        for preset in ('cumulus_density', 'stratiform_mist', 'nebula_plume', 'dust_cloud'):
            with self.subTest(preset=preset):
                field = density_field(dimensions, preset=preset, seed=37, max_density=2.5,
                                      slab_depth=3)
                self.assertEqual(field.shape, dimensions)
                self.assertEqual(field.dtype, np.float32)
                self.assertTrue(np.isfinite(field).all())
                self.assertGreaterEqual(float(field.min()), 0.0)
                self.assertLessEqual(float(field.max()), 2.5)
                self.assertTrue(np.all(field[0, :, :] == 0))
                self.assertTrue(np.all(field[-1, :, :] == 0))
                self.assertTrue(np.all(field[:, 0, :] == 0))
                self.assertTrue(np.all(field[:, -1, :] == 0))
                self.assertTrue(np.all(field[:, :, 0] == 0))
                self.assertTrue(np.all(field[:, :, -1] == 0))

    def test_seed_repeatability_is_independent_of_slab_size_and_changes_with_seed(self):
        import numpy as np

        for preset in ('cumulus_density', 'stratiform_mist', 'nebula_plume', 'dust_cloud'):
            with self.subTest(preset=preset):
                first = density_field((11, 15, 19), preset=preset, seed=101, slab_depth=1)
                same = density_field((11, 15, 19), preset=preset, seed=101, slab_depth=4)
                other = density_field((11, 15, 19), preset=preset, seed=102, slab_depth=2)
                self.assertTrue(np.array_equal(first, same))
                self.assertFalse(np.array_equal(first, other))

    def test_zero_density_is_empty_for_every_preset(self):
        import numpy as np

        for preset in ('cumulus_density', 'stratiform_mist', 'nebula_plume', 'dust_cloud'):
            with self.subTest(preset=preset):
                field = density_field((9, 13, 17), preset=preset, seed=4, max_density=0)
                self.assertTrue(np.all(field == 0))

    def test_envelopes_have_documented_directional_profiles(self):
        """Axis order is (height, y, x); profiles distinguish each envelope."""
        import numpy as np

        field = density_field((25, 25, 25), preset='stratiform_mist', seed=19,
                              frequency=2, octaves=2, slab_depth=4)
        height_profile = field[:, 1:-1, 1:-1].mean(axis=(1, 2))
        # Stratiform mist is concentrated in the lower half, unlike a centered plume.
        self.assertGreater(float(height_profile[1:9].mean()),
                           float(height_profile[15:23].mean()))

        plume = density_field((25, 25, 25), preset='nebula_plume', seed=19,
                              frequency=2, octaves=2, slab_depth=4)
        plume_height = plume[:, 1:-1, 1:-1].mean(axis=(1, 2))
        self.assertGreater(float(plume_height[10:15].mean()),
                           float(plume_height[1:5].mean()))
        plume_radial = plume[10:15, 1:-1, 1:-1].mean(axis=0)
        self.assertGreater(float(plume_radial[11:13, 11:13].mean()),
                           float(np.concatenate((plume_radial[:3].ravel(),
                                                 plume_radial[-3:].ravel())).mean()))

        dust = density_field((25, 25, 25), preset='dust_cloud', seed=19,
                             frequency=2, octaves=2, slab_depth=4)
        dust_height = dust[:, 1:-1, 1:-1].mean(axis=(1, 2))
        self.assertGreater(float(dust_height[1:7].mean()),
                           float(dust_height[17:23].mean()))


if __name__ == '__main__':
    unittest.main()
