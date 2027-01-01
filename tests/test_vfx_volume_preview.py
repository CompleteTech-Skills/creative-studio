import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vfx_volume_preview import project_volume, bake_volume_flipbook


class VolumePreviewTests(unittest.TestCase):
    def test_empty_volume_is_fully_transparent_black(self):
        density = np.zeros((5, 7, 9), dtype=np.float32)
        color, normal = project_volume(density)
        self.assertEqual(color.size, (9, 7))
        self.assertEqual(color.getbbox(), None)
        self.assertEqual(normal.getbbox(), None)
        self.assertEqual(set(color.get_flattened_data()), {(0, 0, 0, 0)})
        self.assertEqual(set(normal.get_flattened_data()), {(0, 0, 0, 0)})

    def test_projection_rejects_an_unbounded_axis_before_working(self):
        density = np.zeros((8193, 1, 1), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, 'bounded projection work limit'):
            project_volume(density)

    def test_uniform_slab_matches_beer_lambert_opacity_and_flat_normal(self):
        density = np.ones((4, 5, 6), dtype=np.float32)
        spacing = (0.5, 1.0, 1.0)
        absorption = 0.7
        color, normal = project_volume(density, voxel_spacing=spacing,
                                       absorption=absorption, color=(1, 0.5, 0.25), ambient=1)
        expected_alpha = round(255 * (1 - np.exp(-absorption * 4 * spacing[0])))
        self.assertEqual(color.getpixel((2, 2)), (255, 128, 64, expected_alpha))
        self.assertEqual(normal.getpixel((2, 2)), (128, 128, 255, expected_alpha))
        self.assertEqual(color.getpixel((0, 0))[3], expected_alpha)

    def test_asymmetric_lobe_projects_in_documented_xy_orientation(self):
        density = np.zeros((7, 9, 11), dtype=np.float32)
        density[2:5, 2:4, 7:10] = 1
        color, _ = project_volume(density, absorption=2, ambient=1)
        alpha = np.asarray(color)[:, :, 3]
        ys, xs = np.nonzero(alpha)
        self.assertGreater(xs.mean(), color.width / 2)
        self.assertLess(ys.mean(), color.height / 2)
        self.assertEqual((color.width, color.height), (11, 9))

    def test_seeded_cloud_frames_repeat_and_pack_with_clean_gutters(self):
        from vfx_volume_fields import cumulus_density
        fields_a = [cumulus_density((7, 9, 11), seed=42 + i, frequency=2, octaves=1)
                    for i in range(4)]
        fields_b = [cumulus_density((7, 9, 11), seed=42 + i, frequency=2, octaves=1)
                    for i in range(4)]
        for a, b in zip(fields_a, fields_b):
            self.assertTrue(np.array_equal(a, b))
        result_a = bake_volume_flipbook(fields_a, cols=2, rows=2, gutter=1,
                                        loop_blend=True, blend_frames=1)
        result_b = bake_volume_flipbook(fields_b, cols=2, rows=2, gutter=1,
                                        loop_blend=True, blend_frames=1)
        color, normal, rects = result_a
        self.assertEqual(color.tobytes(), result_b[0].tobytes())
        self.assertEqual(normal.tobytes(), result_b[1].tobytes())
        self.assertEqual(rects, [(1, 1, 12, 10), (14, 1, 25, 10),
                                 (1, 12, 12, 21), (14, 12, 25, 21)])
        occupied = set()
        for rect in rects:
            x0, y0, x1, y1 = rect
            occupied.update((x, y) for y in range(y0, y1) for x in range(x0, x1))
        for y in range(color.height):
            for x in range(color.width):
                if (x, y) not in occupied:
                    self.assertEqual(color.getpixel((x, y)), (0, 0, 0, 0))
                    self.assertEqual(normal.getpixel((x, y)), (0, 0, 0, 0))
        first = color.getpixel(rects[0][:2])
        last = color.getpixel(rects[-1][:2])
        self.assertEqual(first, last)


if __name__ == '__main__':
    unittest.main()
