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

    def test_odd_size_normal_directions_are_symmetric(self):
        maps = botany_foliage.generate_blade_textures(
            shape='ovate', size=101, length=1, width=0.05,
            vein_count=32, secondary_width=0.012)
        normal = maps['normal']
        self.assertIn(normal.getpixel((50, 50))[0], (127, 128))
        for y in range(101):
            center = normal.getpixel((50, y))
            if center[3]:
                self.assertIn(center[0], (127, 128))
            for x in range(50):
                left, right = normal.getpixel((x, y)), normal.getpixel((100 - x, y))
                self.assertEqual(left[3], right[3])
                if left[3]:
                    self.assertLessEqual(abs(left[0] + right[0] - 255), 1)
                    self.assertEqual(left[1:], right[1:])

    def test_unsampled_blades_are_rejected(self):
        base = dict(size=16, length=1, width=1, vein_count=2)
        for shape in ('ovate', 'lanceolate'):
            for dimensions in ({'width': 0.01}, {'length': 0.01}):
                with self.subTest(shape=shape, dimensions=dimensions):
                    with self.assertRaisesRegex(ValueError, 'too small.*sampling grid'):
                        botany_foliage.generate_blade_textures(
                            shape=shape, **(base | dimensions))
            maps = botany_foliage.generate_blade_textures(shape=shape, **base)
            self.assertIsNotNone(maps['alpha'].getbbox())

    def test_narrow_blade_boundary_has_mirrored_coverage(self):
        from PIL import ImageOps
        width = 0.010418758611866018
        for candidate in (math.nextafter(width, 0.0), width,
                          math.nextafter(width, math.inf)):
            with self.subTest(width=candidate):
                try:
                    maps = botany_foliage.generate_blade_textures(
                        shape='lanceolate', size=24, length=1, width=candidate,
                        vein_count=2)
                except ValueError as exc:
                    self.assertIn('too small for the sampling grid', str(exc))
                    continue
                alpha = maps['alpha']
                self.assertEqual(alpha.tobytes(), ImageOps.mirror(alpha).tobytes())

    def test_deterministic_and_vein_parameters_matter(self):
        a, b = self.make(), self.make()
        self.assertEqual({k: v.tobytes() for k, v in a.items()},
                         {k: v.tobytes() for k, v in b.items()})
        c = self.make(midrib_width=0.04, secondary_width=0.02)
        self.assertNotEqual(a['albedo'].tobytes(), c['albedo'].tobytes())
        self.assertNotEqual(a['normal'].tobytes(), c['normal'].tobytes())
        self.assertEqual(a['alpha'].tobytes(), c['alpha'].tobytes())

    def test_new_shapes_have_distinct_silhouettes_and_matching_maps(self):
        from PIL import ImageOps
        shapes = ('palmate', 'needle_cluster', 'fern_frond', 'petal')
        generated = {shape: self.make(shape) for shape in shapes}
        silhouettes = {shape: maps['alpha'].tobytes()
                       for shape, maps in generated.items()}
        self.assertEqual(len(set(silhouettes.values())), len(shapes))

        for shape, maps in generated.items():
            with self.subTest(shape=shape):
                alpha = maps['alpha']
                self.assertIsNotNone(alpha.getbbox())
                self.assertEqual(alpha.getbbox(), maps['albedo'].getchannel('a').getbbox())
                self.assertEqual(alpha.getbbox(), maps['normal'].getchannel('A').getbbox())
                self.assertEqual(alpha.getbbox(), maps['subsurface'].getbbox())
                partial = False
                for color, normal, coverage in zip(
                        maps['albedo'].get_flattened_data(),
                        maps['normal'].get_flattened_data(),
                        alpha.get_flattened_data()):
                    self.assertEqual(color[3], coverage)
                    self.assertEqual(normal[3], coverage)
                    self.assertTrue(all(c <= coverage for c in color[:3]))
                    if coverage == 0:
                        self.assertEqual(color[:3], (0, 0, 0))
                        self.assertEqual(normal[:3], (0, 0, 0))
                    else:
                        decoded = [c / 255 * 2 - 1 for c in normal[:3]]
                        self.assertAlmostEqual(math.sqrt(sum(c*c for c in decoded)),
                                               1, delta=0.012)
                        partial |= coverage < 255
                self.assertTrue(partial)

        # These four forms have a centered axis in this generator: paired
        # lobes, needles, pinnae and petal shoulders must mirror around it.
        for shape in shapes:
            with self.subTest(shape=shape, symmetry=True):
                alpha = generated[shape]['alpha']
                self.assertEqual(alpha.tobytes(), ImageOps.mirror(alpha).tobytes())

    def test_new_shape_landmarks_and_vein_relief_are_visible(self):
        shapes = ('palmate', 'needle_cluster', 'fern_frond', 'petal')
        outputs = {shape: self.make(shape) for shape in shapes}
        # A central raised axis creates a consistent relief signature; each
        # requested leaflet/lobe form must also vary along its length.
        for shape, maps in outputs.items():
            with self.subTest(shape=shape):
                alpha = maps['alpha']
                box = alpha.getbbox()
                self.assertIsNotNone(box)
                self.assertGreater(box[2] - box[0], 12)
                self.assertGreater(box[3] - box[1], 12)
                row_coverage = [sum(alpha.crop((0, y, 96, y + 1)).get_flattened_data())
                                for y in range(96)]
                self.assertGreater(max(row_coverage), min(row_coverage) + 255)
                relief = {pixel[:3] for pixel, coverage in zip(
                    maps['normal'].get_flattened_data(),
                    alpha.get_flattened_data()) if coverage}
                self.assertGreater(len(relief), 1)

    def test_invalid_inputs(self):
        base = dict(shape='ovate', size=64, length=0.8, width=0.5, vein_count=4)
        for change in ({'shape': 'fern'}, {'size': 0}, {'size': 513},
                       {'size': 2.5}, {'length': float('nan')}, {'width': 1.2},
                       {'vein_count': 0}, {'vein_count': 33}, {'midrib_width': 0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                botany_foliage.generate_blade_textures(**(base | change))


if __name__ == '__main__':
    unittest.main()
