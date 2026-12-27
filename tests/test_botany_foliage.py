"""Offline contracts for directly generated blade texture sets."""
import importlib.util
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import botany_foliage


@unittest.skipUnless(importlib.util.find_spec('PIL'), 'Pillow is optional')
class BladeTextureTests(unittest.TestCase):
    def make(self, shape='ovate', **kwargs):
        return botany_foliage.generate_blade_textures(
            shape=shape, size=96, length=0.85, width=0.65,
            vein_count=6, **kwargs)

    def test_symmetry_coverage_and_extents(self):
        from PIL import ImageOps
        ovate = self.make()
        lance = self.make('lanceolate')
        alpha = ovate['alpha']
        self.assertEqual(alpha.tobytes(), ImageOps.mirror(alpha).tobytes())
        self.assertGreater(sum(alpha.get_flattened_data()), sum(lance['alpha'].get_flattened_data()) * 1.1)
        box = alpha.getbbox()
        self.assertEqual(box, ovate['albedo'].getchannel('a').getbbox())
        self.assertEqual(box, ovate['normal'].getchannel('A').getbbox())
        self.assertEqual(box, ovate['subsurface'].getbbox())

    def test_ovate_is_wider_toward_the_base(self):
        alpha = self.make()['alpha']
        # The blade runs from y=0.075 to y=0.925; compare matching quarters.
        upper = sum(alpha.crop((0, 27, 96, 28)).get_flattened_data())
        lower = sum(alpha.crop((0, 68, 96, 69)).get_flattened_data())
        self.assertGreater(lower, upper)
        # The requested width remains the maximum, within raster resolution.
        self.assertGreaterEqual(alpha.getbbox()[2] - alpha.getbbox()[0], 62)

    def test_vein_width_limits_independently(self):
        base = dict(shape='ovate', size=16, length=0.85, width=0.65, vein_count=2)
        for name in ('midrib_width', 'secondary_width'):
            for value in (1e-200, math.nextafter(1e-6, 0.0)):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    botany_foliage.generate_blade_textures(**base, **{name: value})
            for value in (1e-6, 0.1):
                with self.subTest(name=name, value=value):
                    maps = botany_foliage.generate_blade_textures(**base, **{name: value})
                    self.assertIsNotNone(maps['alpha'].getbbox())

    def test_normals_and_premultiplied_edges(self):
        maps = self.make()
        self.assertEqual(maps['albedo'].mode, 'RGBa')
        partial = False
        for rgba, normal, alpha in zip(maps['albedo'].get_flattened_data(), maps['normal'].get_flattened_data(), maps['alpha'].get_flattened_data()):
            self.assertEqual(rgba[3], alpha)
            self.assertEqual(normal[3], alpha)
            self.assertTrue(all(c <= alpha for c in rgba[:3]))
            if alpha == 0:
                self.assertEqual(rgba[:3], (0, 0, 0))
                self.assertEqual(normal[:3], (0, 0, 0))
            else:
                n = [(c / 255 * 2 - 1) for c in normal[:3]]
                self.assertAlmostEqual(math.sqrt(sum(c*c for c in n)), 1, delta=0.012)
                partial |= alpha < 255
        self.assertTrue(partial)

    def test_deterministic_and_vein_parameters_matter(self):
        a, b = self.make(), self.make()
        self.assertEqual({k: v.tobytes() for k, v in a.items()},
                         {k: v.tobytes() for k, v in b.items()})
        c = self.make(midrib_width=0.04, secondary_width=0.02)
        self.assertNotEqual(a['albedo'].tobytes(), c['albedo'].tobytes())
        self.assertNotEqual(a['normal'].tobytes(), c['normal'].tobytes())
        self.assertEqual(a['alpha'].tobytes(), c['alpha'].tobytes())

    def test_invalid_inputs(self):
        base = dict(shape='ovate', size=64, length=0.8, width=0.5, vein_count=4)
        for change in ({'shape': 'fern'}, {'size': 0}, {'size': 513},
                       {'size': 2.5}, {'length': float('nan')}, {'width': 1.2},
                       {'vein_count': 0}, {'vein_count': 33}, {'midrib_width': 0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                botany_foliage.generate_blade_textures(**(base | change))


if __name__ == '__main__':
    unittest.main()
