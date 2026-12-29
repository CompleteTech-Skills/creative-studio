import math
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    from PIL import Image, ImageDraw
except ImportError:
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import vfx2d_inbetween


@unittest.skipIf(np is None, 'NumPy and Pillow are optional')
class InbetweenTests(unittest.TestCase):
    def test_integer_crossing_with_unequal_shapes_is_stable(self):
        for vertical in (False, True):
            a = Image.new('RGBA', (6, 1))
            b = Image.new('RGBA', a.size)
            a.putpixel((1, 0), (255, 0, 0, 255))
            for x in (2, 4):
                b.putpixel((x, 0), (0, 0, 255, 255))
            if vertical:
                a, b = (image.transpose(Image.Transpose.TRANSPOSE) for image in (a, b))
            for first, second in ((a, b), (b, a)):
                midpoint = np.asarray(vfx2d_inbetween.interpolate(first, second, .5), dtype=int)
                for t in (.49999999995000005, .5000000000499999):
                    with self.subTest(vertical=vertical, reverse=first is b, t=t):
                        actual = np.asarray(vfx2d_inbetween.interpolate(first, second, t), dtype=int)
                        self.assertLessEqual(np.abs(actual - midpoint).max(), 1)

    def test_corner_weights_populate_both_sides_at_integer_crossing(self):
        ink = np.ones((1, 1), dtype=np.uint8)
        corners = (ink,) * 4
        matches, changes, crossings = vfx2d_inbetween._corner_weights(
            corners, corners, (2, 0), ((-1, 0), (1.0000000001, 0)),
            (corners, corners), np)
        for side in range(2):
            for index in (0, 1):
                self.assertIsNotNone(matches[side][index])
                self.assertIsNotNone(changes[side][index])
                self.assertIsNotNone(crossings[side][index])

    def test_antialiased_overlap_with_faint_only_core(self):
        for fringe, wide, expected in ((1, 127, (170, 0, 85, 190)),
                                       (32, 96, (159, 0, 96, 128))):
            a = Image.new('RGBA', (16, 9))
            b = Image.new('RGBA', a.size)
            ImageDraw.Draw(a).rectangle((6, 0, 8, 8), fill=(255, 0, 0, 255))
            ImageDraw.Draw(b).rectangle((2, 0, 12, 8), fill=(0, 0, 255, wide))
            for x in (5, 9):
                ImageDraw.Draw(a).line((x, 0, x, 8), fill=(255, 0, 0, fringe))
            for first, second in ((a, b), (b, a)):
                with self.subTest(fringe=fringe, wide=wide, reverse=first is b):
                    result = vfx2d_inbetween.interpolate(first, second, .5)
                    for x in (5, 9):
                        for actual, wanted in zip(result.getpixel((x, 4)), expected):
                            self.assertAlmostEqual(actual, wanted, delta=1)

    def disc(self, x, color=(240, 20, 10, 255)):
        image = Image.new('RGBA', (80, 48), (0, 255, 0, 0))
        ImageDraw.Draw(image).ellipse((x-7, 17, x+7, 31), fill=color)
        return image

    def test_disjoint_translation_endpoints_and_reproducibility(self):
        a, b = self.disc(12), self.disc(66)
        self.assertEqual(vfx2d_inbetween.interpolate(a, b, 0).tobytes(), a.tobytes())
        self.assertEqual(vfx2d_inbetween.interpolate(a, b, 1).tobytes(), b.tobytes())
        result = vfx2d_inbetween.interpolate(a, b, .5)
        mask = np.asarray(result)[:, :, 3] >= 128
        ys, xs = np.nonzero(mask)
        self.assertGreaterEqual(mask.sum(), .85 * (np.asarray(a)[:, :, 3] >= 128).sum())
        self.assertAlmostEqual(xs.mean(), 39, delta=.6)
        self.assertAlmostEqual(ys.mean(), 24, delta=.6)
        self.assertEqual(result.tobytes(), vfx2d_inbetween.interpolate(a, b, .5).tobytes())
        pixels = np.asarray(result)
        self.assertTrue(np.all(pixels[mask, :3] == (240, 20, 10)))

    def test_hole_and_empty_frames(self):
        a = Image.new('RGBA', (32, 32))
        draw = ImageDraw.Draw(a)
        draw.ellipse((4, 4, 27, 27), fill=(100, 40, 200, 255))
        draw.ellipse((12, 12, 19, 19), fill=(0, 0, 0, 0))
        result = np.asarray(vfx2d_inbetween.interpolate(a, a, .5))
        self.assertEqual(result[16, 16, 3], 0)
        self.assertGreater(result[7, 16, 3], 127)
        empty = Image.new('RGBA', a.size, (1, 2, 3, 0))
        faded = np.asarray(vfx2d_inbetween.interpolate(a, empty, .5))
        self.assertGreater(faded[7, 16, 3], 0)
        self.assertLess(faded[7, 16, 3], 255)
        self.assertFalse(np.asarray(vfx2d_inbetween.interpolate(empty, empty, .5))[:, :, 3].any())

    def test_distance_transform_matches_euclidean_distances(self):
        features = np.zeros((7, 9), dtype=bool)
        features[1, 7] = features[5, 2] = True
        distances, ys, xs = vfx2d_inbetween._edt(features, np)
        for y in range(7):
            for x in range(9):
                self.assertAlmostEqual(distances[y, x], min(math.hypot(y-1, x-7), math.hypot(y-5, x-2)))
                self.assertTrue(features[ys[y, x], xs[y, x]])

    def test_unequal_strokes_keep_foreground_opacity(self):
        for start, end in ((1, 1), (32, 96), (160, 240)):
            with self.subTest(start=start, end=end):
                a = Image.new('RGBA', (8, 8))
                b = Image.new('RGBA', (8, 8))
                ImageDraw.Draw(a).line((2, 3, 4, 3), fill=(255, 0, 0, start))
                ImageDraw.Draw(b).line((1, 3, 5, 3), fill=(255, 0, 0, end))
                result = vfx2d_inbetween.interpolate(a, b, .5)
                self.assertEqual(result.getpixel((3, 3))[3], (start + end) // 2)
                self.assertEqual(result.getpixel((1, 3))[3], round((start + end) / 4))

    def test_translation_weights_neighbors_by_alpha(self):
        a = Image.new('RGBA', (8, 8))
        b = Image.new('RGBA', (8, 8))
        for image, x in ((a, 1), (b, 4)):
            image.putpixel((x, 2), (255, 0, 0, 255))
            image.putpixel((x+1, 2), (0, 0, 255, 1))
        result = vfx2d_inbetween.interpolate(a, b, .5)
        self.assertEqual(result.getpixel((3, 2)), (254, 0, 1, 128))

    def test_color_blend_weights_frames_by_alpha(self):
        a = Image.new('RGBA', (8, 8))
        b = Image.new('RGBA', (8, 8))
        a.putpixel((0, 2), (255, 0, 0, 255))
        b.putpixel((3, 2), (0, 0, 255, 85))
        result = vfx2d_inbetween.interpolate(a, b, .5)
        self.assertEqual(result.getpixel((1, 2)), (191, 0, 64, 85))

    def test_opposite_edge_strokes_keep_coverage(self):
        a = Image.new('RGBA', (8, 8))
        b = Image.new('RGBA', (8, 8))
        ImageDraw.Draw(a).line((0, 0, 0, 7), fill=(255, 0, 0, 255))
        ImageDraw.Draw(b).line((7, 0, 7, 6), fill=(255, 0, 0, 255))
        alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))[:, :, 3]
        self.assertGreater(int(alpha[:, 3:5].sum()), 0)

    def test_diagonal_pixel_translation_preserves_coverage(self):
        a = Image.new('RGBA', (8, 8))
        b = Image.new('RGBA', (8, 8))
        a.putpixel((2, 2), (200, 20, 10, 255))
        b.putpixel((5, 5), (200, 20, 10, 255))
        alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))[:, :, 3]
        self.assertAlmostEqual(int(alpha.sum()), 255, delta=2)
        self.assertTrue(np.all(alpha[3:5, 3:5] > 0))

    def test_edge_pixel_to_larger_shape_is_symmetric(self):
        a = Image.new('RGBA', (16, 9))
        b = Image.new('RGBA', (16, 9))
        a.putpixel((0, 4), (255, 0, 0, 255))
        ImageDraw.Draw(b).rectangle((6, 0, 14, 8), fill=(255, 0, 0, 255))
        alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))[:, :, 3]
        self.assertEqual(int(alpha[4, 3]), 255)
        self.assertEqual(int(alpha[4, 7]), 255)

    def test_off_canvas_foreground_matches_transparent_padding(self):
        red = (255, 0, 0, 255)
        for opacity in (255, 153):
            a = Image.new('RGBA', (18, 9))
            a.putpixel((0, 6), (0, 0, 255, opacity))
            for point in ((1, 4), (2, 2)):
                a.putpixel(point, red)
            b = Image.new('RGBA', a.size)
            ImageDraw.Draw(b).rectangle((6, 0, 16, 8), fill=red)
            padded = []
            for frame in (a, b):
                larger = Image.new('RGBA', (20, 9))
                larger.paste(frame, (2, 0))
                padded.append(larger)
            for t in (.45, .5):
                with self.subTest(opacity=opacity, t=t):
                    result = vfx2d_inbetween.interpolate(a, b, t)
                    reference = vfx2d_inbetween.interpolate(*padded, t).crop((2, 0, 20, 9))
                    # At t=.5 the nearest mark to (-2, 4) is blue, while
                    # the nearest mark at the canvas border (0, 4) is red.
                    self.assertGreater(result.getpixel((3, 4))[2], 0)
                    np.testing.assert_array_equal(np.asarray(result), np.asarray(reference))

    def test_diagonal_faint_translation_preserves_total_alpha(self):
        for value in (1, 2):
            with self.subTest(alpha=value):
                a = Image.new('RGBA', (8, 8))
                b = Image.new('RGBA', (8, 8))
                a.putpixel((2, 2), (200, 20, 10, value))
                b.putpixel((5, 5), (200, 20, 10, value))
                result = vfx2d_inbetween.interpolate(a, b, .5)
                self.assertEqual(int(np.asarray(result)[:, :, 3].sum()), value)
                self.assertEqual(result.tobytes(), vfx2d_inbetween.interpolate(a, b, .5).tobytes())

    def test_separate_translated_marks_keep_their_own_alpha(self):
        colors = [(255, 0, 0), (0, 0, 255)]
        # With a gap of one transparent pixel the two resampled footprints
        # touch, but their source pixels still contribute to separate marks.
        for dx, dy in ((4, 0), (0, 4), (2, 0), (0, 2)):
            with self.subTest(dx=dx, dy=dy):
                a = Image.new('RGBA', (12, 12))
                b = Image.new('RGBA', a.size)
                for i, color in enumerate(colors):
                    x, y = i*dx, i*dy
                    a.putpixel((x, y), (*color, 1))
                    b.putpixel((x+3, y+3), (*color, 1))
                pixels = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))
                for i, color in enumerate(colors):
                    x, y = 1+i*dx, 1+i*dy
                    mark = pixels[y:y+2, x:x+2]
                    self.assertEqual(int(mark[:, :, 3].sum()), 1)
                    np.testing.assert_array_equal(mark[mark[:, :, 3] > 0], [[*color, 1]])
                # Shared lines have exactly one unit each before rounding.
                totals = pixels[:, :, 3].sum(axis=1 if dx else 0)
                np.testing.assert_array_equal(totals, [0, 1, 1] + [0]*9)

    def test_translated_grid_balances_shared_rows_and_columns(self):
        a = Image.new('RGBA', (8, 8))
        b = Image.new('RGBA', a.size)
        for y in (0, 4):
            for x in (0, 4):
                a.putpixel((x, y), (255, 0, 0, 1))
                b.putpixel((x+3, y+3), (255, 0, 0, 1))
        alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))[:, :, 3]
        for axis in (0, 1):
            np.testing.assert_array_equal(alpha.sum(axis=axis), [0, 1, 1, 0]*2)
        np.testing.assert_array_equal(alpha.reshape(2, 4, 2, 4).sum(axis=(1, 3)), np.ones((2, 2)))

    def test_translated_strokes_and_faint_pixels_preserve_alpha(self):
        for value in (96, 255):
            with self.subTest(alpha=value):
                a = Image.new('RGBA', (8, 8))
                b = Image.new('RGBA', (8, 8))
                ImageDraw.Draw(a).line((0, 0, 0, 7), fill=(40, 30, 20, value))
                ImageDraw.Draw(b).line((7, 0, 7, 7), fill=(40, 30, 20, value))
                alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))[:, :, 3]
                self.assertAlmostEqual(int(alpha.sum()), 8 * value, delta=8)
                self.assertTrue(np.all(alpha[:, 3:5] > 0))

    def test_faint_horizontal_translation_keeps_each_row(self):
        a = Image.new('RGBA', (8, 8))
        b = Image.new('RGBA', (8, 8))
        ImageDraw.Draw(a).line((0, 0, 0, 7), fill=(40, 30, 20, 1))
        ImageDraw.Draw(b).line((7, 0, 7, 7), fill=(40, 30, 20, 1))
        alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))[:, :, 3]
        np.testing.assert_array_equal(alpha.sum(axis=1), np.ones(8))
        np.testing.assert_array_equal(alpha.sum(axis=0), [0, 0, 0, 4, 4, 0, 0, 0])

    def test_translated_opaque_stroke_keeps_interior_and_total(self):
        a = Image.new('RGBA', (8, 1))
        b = Image.new('RGBA', (8, 1))
        ImageDraw.Draw(a).line((0, 0, 2, 0), fill=(40, 30, 20, 255))
        ImageDraw.Draw(b).line((5, 0, 7, 0), fill=(40, 30, 20, 255))
        alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))[0, :, 3]
        np.testing.assert_array_equal(alpha[3:5], [255, 255])
        self.assertEqual(int(alpha.sum()), 765)

    def test_half_unit_total_rounds_to_even_without_changing_opaque_pixel(self):
        for start in (1, 2):
            a = Image.new('RGBA', (2, 1), (40, 30, 20, 255))
            b = a.copy()
            a.putpixel((0, 0), (40, 30, 20, start))
            b.putpixel((0, 0), (40, 30, 20, start + 1))
            alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))[0, :, 3]
            self.assertEqual(alpha[1], 255)
            self.assertEqual(int(alpha.sum()), round(255 + start + .5))

    def test_faint_vertical_translation_keeps_each_column(self):
        a = Image.new('RGBA', (8, 8))
        b = Image.new('RGBA', (8, 8))
        ImageDraw.Draw(a).line((0, 0, 7, 0), fill=(40, 30, 20, 1))
        ImageDraw.Draw(b).line((0, 7, 7, 7), fill=(40, 30, 20, 1))
        alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))[:, :, 3]
        np.testing.assert_array_equal(alpha.sum(axis=0), np.ones(8))
        np.testing.assert_array_equal(alpha.sum(axis=1), [0, 0, 0, 4, 4, 0, 0, 0])

    def test_fractional_minor_axis_preserves_each_stroke_position(self):
        for transpose in (False, True):
            with self.subTest(transpose=transpose):
                a = Image.new('RGBA', (16, 2))
                b = Image.new('RGBA', (16, 2))
                ImageDraw.Draw(a).line((0, 0, 7, 0), fill=(40, 30, 20, 1))
                ImageDraw.Draw(b).line((8, 1, 15, 1), fill=(40, 30, 20, 1))
                if transpose:
                    a, b = a.transpose(Image.Transpose.TRANSPOSE), b.transpose(Image.Transpose.TRANSPOSE)
                alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))[:, :, 3]
                coverage = alpha.sum(axis=1 if transpose else 0)
                np.testing.assert_array_equal(coverage, [0]*4 + [1]*8 + [0]*4)
                self.assertEqual(int(alpha.sum()), 8)

    def test_fractional_motion_on_both_axes_preserves_stroke_coverage(self):
        for transpose in (False, True):
            with self.subTest(transpose=transpose):
                a = Image.new('RGBA', (17, 2))
                b = Image.new('RGBA', a.size)
                ImageDraw.Draw(a).line((0, 0, 7, 0), fill=(40, 30, 20, 1))
                ImageDraw.Draw(b).line((9, 1, 16, 1), fill=(40, 30, 20, 1))
                if transpose:
                    a = a.transpose(Image.Transpose.TRANSPOSE)
                    b = b.transpose(Image.Transpose.TRANSPOSE)
                alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))[:, :, 3]
                if transpose:
                    alpha = alpha.T
                self.assertEqual(int(alpha.sum()), 8)
                np.testing.assert_array_equal(alpha.sum(axis=1), [4, 4])
                coverage = alpha.sum(axis=0)
                np.testing.assert_array_equal(coverage[5:12], [1] * 7)
                self.assertEqual(int(coverage[4] + coverage[12]), 1)

    def test_matching_masks_balance_nonuniform_opacity_in_both_dimensions(self):
        rng = np.random.default_rng(1400)
        for t in (.25, .5, .75):
            with self.subTest(t=t):
                a, b = rng.integers(1, 10, size=(2, 12, 15, 4), dtype=np.uint8)
                expected = (1 - t) * a[:, :, 3] + t * b[:, :, 3]
                result = vfx2d_inbetween.interpolate(Image.fromarray(a), Image.fromarray(b), t)
                alpha = np.asarray(result)[:, :, 3]
                self.assertEqual(int(alpha.sum()), round(expected.sum()))
                for actual, target in ((alpha, expected),
                                       (alpha.sum(axis=0), expected.sum(axis=0)),
                                       (alpha.sum(axis=1), expected.sum(axis=1))):
                    self.assertTrue(np.all(np.abs(actual - target) < 1))

    def test_stationary_antialiased_edge_without_alignment(self):
        a = Image.new('RGBA', (2, 1))
        a.putpixel((0, 0), (20, 30, 40, 255))
        a.putpixel((1, 0), (40, 50, 60, 127))
        b = a.copy()
        b.putpixel((1, 0), (60, 70, 80, 127))
        result = vfx2d_inbetween.interpolate(a, b, .5, align_centroids=False)
        self.assertEqual(result.getpixel((1, 0)), (50, 60, 70, 127))

    def test_stationary_edges_survive_distant_mask_changes(self):
        a = Image.new('RGBA', (7, 1))
        a.putpixel((3, 0), (20, 30, 40, 255))
        for x in (2, 4):
            a.putpixel((x, 0), (40, 50, 60, 127))
        b = a.copy()
        for x in (0, 6):
            b.putpixel((x, 0), (100, 110, 120, 255))
        for align in (True, False):
            for t in (.001, .5, .999):
                with self.subTest(align=align, t=t):
                    result = vfx2d_inbetween.interpolate(a, b, t, align_centroids=align)
                    for x in (2, 4):
                        self.assertEqual(result.getpixel((x, 0)), a.getpixel((x, 0)))

    def test_equal_bilinear_averages_do_not_flash_on_changing_edges(self):
        # The dots contribute from opposite corners at (2, 2). With a
        # fractional centroid shift they can also have equal weights in
        # the same corner at (3, 2), despite sampling different positions.
        for start, pixel in ((3, (2, 2)), (4, (3, 2))):
            for background, ink in ((0, 255), (0, 96), (1, 255), (64, 255)):
                a = Image.new('RGBA', (12, 12), (40, 50, 60, background))
                b = a.copy()
                for image, dots in ((a, (1, 5)), (b, (start, 9))):
                    for d in dots:
                        image.putpixel((d, d), (255, 0, 0, ink))
                for t in (.499, .5, .501):
                    with self.subTest(pixel=pixel, background=background, ink=ink, t=t):
                        result = vfx2d_inbetween.interpolate(a, b, t)
                        # With fractional motion, each filter sees 13/16
                        # background at the midpoint. Only their shared
                        # faint ink should survive the disjoint dots.
                        color = result.getpixel(pixel)
                        if start == 4 and background:
                            self.assertAlmostEqual(color[3], background * (13/16)**2, delta=1)
                            # Balancing sub-unit alpha can round the faintest
                            # background down to transparent black.
                            if color[3]:
                                np.testing.assert_allclose(color[:3], (40, 50, 60), atol=1)
                            else:
                                self.assertEqual(color[:3], (0, 0, 0))
                        else:
                            self.assertEqual(color[3], background)

    def test_changed_mask_still_uses_distance_over_faint_ink(self):
        a = Image.new('RGBA', (7, 1), (40, 50, 60, 1))
        a.putpixel((3, 0), (20, 30, 40, 255))
        b = a.copy()
        for x in (0, 6):
            b.putpixel((x, 0), (100, 110, 120, 255))
        result = vfx2d_inbetween.interpolate(a, b, .5)
        # The midpoint is outside the silhouette, so only common ink remains.
        for x in (0, 6):
            self.assertEqual(result.getpixel((x, 0)), (70, 80, 90, 1))
        self.assertEqual(result.getpixel((2, 0)), a.getpixel((2, 0)))
        later = vfx2d_inbetween.interpolate(a, b, .8)
        for x in (0, 6):
            *rgb, alpha = later.getpixel((x, 0))
            self.assertAlmostEqual(alpha, 1 + .7 * 254, delta=1)
            self.assertEqual(tuple(rgb), (84, 94, 104))

    def test_antialiased_overlap_reaches_full_foreground_inside_shape(self):
        for fringe, narrow, wide, other_color in (
            (32, 255, 255, (0, 0, 255)),
            (1, 255, 255, (255, 0, 0)),
            (96, 192, 224, (0, 0, 255)),
            (96, 224, 192, (0, 0, 255)),
        ):
            a = Image.new('RGBA', (16, 9))
            b = Image.new('RGBA', a.size)
            ImageDraw.Draw(a).rectangle((6, 0, 8, 8), fill=(255, 0, 0, narrow))
            ImageDraw.Draw(b).rectangle((2, 0, 12, 8), fill=(*other_color, wide))
            for x in (5, 9):
                ImageDraw.Draw(a).line((x, 0, x, 8), fill=(255, 0, 0, fringe))
            for first, second in ((a, b), (b, a)):
                with self.subTest(fringe=fringe, reverse=first is b):
                    result = vfx2d_inbetween.interpolate(first, second, .5)
                    for x, neighbor in ((5, 6), (9, 8)):
                        self.assertEqual(result.getpixel((x, 4)), result.getpixel((neighbor, 4)))
                        self.assertEqual(result.getpixel((x, 4))[3], (narrow + wide) // 2)
                        # On the top row the outside canvas limits coverage to .5.
                        self.assertAlmostEqual(result.getpixel((x, 0))[3],
                                               .5 * fringe + .25 * (narrow + wide), delta=1)

    def test_foreground_extension_ignores_faint_off_mask_color(self):
        a = Image.new('RGBA', (8, 1))
        b = Image.new('RGBA', a.size)
        ImageDraw.Draw(a).line((3, 0, 5, 0), fill=(255, 0, 0, 255))
        ImageDraw.Draw(b).line((0, 0, 5, 0), fill=(255, 0, 0, 255))
        a.putpixel((2, 0), (0, 255, 0, 1))
        # At x=0, the first filter sees .2 faint ink and the second .7
        # solid ink. The faint and clear overlap is .06 out of .76 ink.
        # The remaining weight extends solid red across the distance field.
        coverage = .5 + .2 * -1.8 + .8 * .4
        expected = 255 * coverage * (1 - .06 / .76) + .2 * .06
        for first, second, t in ((a, b, .8), (b, a, .2)):
            with self.subTest(reverse=first is b):
                *rgb, alpha = vfx2d_inbetween.interpolate(first, second, t).getpixel((0, 0))
                self.assertAlmostEqual(alpha, expected, delta=1)
                self.assertEqual(tuple(rgb), (255, 0, 0))

    def test_aligned_edges_blend_without_extended_foreground_color(self):
        a = Image.new('RGBA', (12, 1))
        b = Image.new('RGBA', a.size)
        for image, x, color in ((a, 3, (255, 0, 0, 96)), (b, 6, (0, 0, 255, 96))):
            image.putpixel((x, 0), (0, 255, 0, 255))
            image.putpixel((x+1, 0), color)
        for x in (2, 10):
            b.putpixel((x, 0), (0, 255, 0, 255))
        result = vfx2d_inbetween.interpolate(a, b, .5)
        self.assertEqual(result.getpixel((6, 0)), (128, 0, 128, 48))

    def test_faint_aligned_marks_survive_distant_mask_changes(self):
        a = Image.new('RGBA', (16, 12))
        b = Image.new('RGBA', a.size)
        for image, d in ((a, 0), (b, 3)):
            image.putpixel((5+d, 6+d), (255, 255, 255, 255))
            image.putpixel((d, d), (255, 0, 0, 1))
            image.putpixel((4+d, d), (0, 0, 255, 1))
        for x in (3, 13):
            b.putpixel((x, 9), (255, 255, 255, 255))
        alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5))[:, :, 3]
        for x in (1, 5):
            self.assertEqual(int(alpha[1:3, x:x+2].sum()), 1)

    def test_disabling_alignment_does_not_move_matching_masks(self):
        a = Image.new('RGBA', (8, 8))
        b = Image.new('RGBA', (8, 8))
        a.putpixel((2, 2), (255, 0, 0, 255))
        b.putpixel((5, 5), (255, 0, 0, 255))
        alpha = np.asarray(vfx2d_inbetween.interpolate(a, b, .5, align_centroids=False))[:, :, 3]
        self.assertEqual(int(alpha[3:5, 3:5].sum()), 0)

    def test_shared_transparent_neighbors_do_not_thicken_moving_ink(self):
        ink = (200, 40, 10, 200)
        for height in (1, 5):
            a = Image.new('RGBA', (12, height))
            b = Image.new('RGBA', a.size)
            # Omitting the top row in the taller drawing gives a half-pixel
            # vertical motion while the middle row still samples solid ink.
            top = int(height > 1)
            ImageDraw.Draw(a).line((3, 0, 3, height-1), fill=ink)
            ImageDraw.Draw(b).line((6, top, 6, height-1), fill=ink)
            for outer in (False, True):
                if outer:
                    for x in (2, 10):
                        ImageDraw.Draw(b).line((x, top, x, height-1), fill=ink)
                with self.subTest(height=height, outer=outer):
                    result = vfx2d_inbetween.interpolate(a, b, .5)
                    for x in (4, 5):
                        self.assertEqual(result.getpixel((x, height//2)), (*ink[:3], 100))

    def test_shared_transparent_neighbors_at_diagonal_crossing(self):
        a = Image.new('RGBA', (10, 6))
        b = Image.new('RGBA', a.size)
        ink = (200, 40, 10, 200)
        a.putpixel((3, 2), ink)
        for x in (4, 5, 6):
            b.putpixel((x, 3), ink)
        # At the crossing only the middle dot and its transparent vertical
        # neighbor contribute. The side dots enter with tiny weights.
        for t in (.499, .5, .501):
            result = vfx2d_inbetween.interpolate(a, b, t)
            for y in (2, 3):
                with self.subTest(t=t, y=y):
                    self.assertAlmostEqual(result.getpixel((4, y))[3], 100, delta=1)

    def test_mixed_axis_motion_weights_shared_stroke_at_crossing(self):
        a = Image.new('RGBA', (12, 6))
        b = Image.new('RGBA', a.size)
        # Only the opaque pixels set the centroid motion to (2, .5).
        a.putpixel((1, 2), (255, 255, 255, 255))
        ImageDraw.Draw(b).line((3, 2, 3, 3), fill=(255, 255, 255, 255))
        ink = (200, 40, 10, 96)
        ImageDraw.Draw(a).line((6, 2, 6, 4), fill=ink)
        ImageDraw.Draw(b).rectangle((7, 2, 9, 4), fill=ink)
        for transpose in (False, True):
            if transpose:
                a = a.transpose(Image.Transpose.TRANSPOSE)
                b = b.transpose(Image.Transpose.TRANSPOSE)
            pixel = (3, 7) if transpose else (7, 3)
            for t in (.25, .499, .5, .501, .75):
                with self.subTest(transpose=transpose, t=t):
                    result = vfx2d_inbetween.interpolate(a, b, t)
                    # Only the narrow first stroke mixes with transparency.
                    first_weight = 1 - abs(1 - 2*t)
                    expected = 96 * ((1-t)*first_weight + t)
                    self.assertAlmostEqual(result.getpixel(pixel)[3], expected, delta=1)

    def test_shared_faint_mark_survives_integer_crossing(self):
        a = Image.new('RGBA', (10, 1))
        b = Image.new('RGBA', a.size)
        for x, alpha in ((3, 255), (5, 96)):
            a.putpixel((x, 0), (200, 40, 10, alpha))
        for x, alpha in ((2, 255), (4, 255), (5, 255), (6, 255),
                         (7, 96), (8, 255)):
            b.putpixel((x, 0), (200, 40, 10, alpha))
        for t in (.499, .5, .501):
            with self.subTest(t=t):
                alpha = vfx2d_inbetween.interpolate(a, b, t).getpixel((6, 0))[3]
                self.assertGreaterEqual(alpha, 95)
                self.assertLessEqual(alpha, 97)

    def test_faint_mask_member_survives_diagonal_shape_change(self):
        a = Image.new('RGBA', (10, 10))
        b = Image.new('RGBA', a.size)
        a.putpixel((2, 2), (200, 40, 10, 96))
        for x in (1, 5, 9):
            b.putpixel((x, 5), (200, 40, 10, 255))
        for first, second in ((a, b), (b, a)):
            alpha = np.asarray(vfx2d_inbetween.interpolate(first, second, .5))[:, :, 3]
            self.assertTrue(np.all(alpha[3:5, 3:5] > 0))
            self.assertEqual(int(alpha[3:5, 3:5].sum()), 176)

    def test_core_mark_crosses_integer_sampling_without_flashing(self):
        a = Image.new('RGBA', (12, 1))
        b = Image.new('RGBA', a.size)
        for image, dots in ((a, (1, 6)), (b, (4, 8))):
            for x in dots:
                image.putpixel((x, 0), (200, 40, 10, 255))
        # At t=.8 half the ink is shared. The remaining half has distance
        # coverage .7 (distances +1 and 0), for a total of .85.
        for t in (.79999, .8, .80001):
            with self.subTest(t=t):
                result = vfx2d_inbetween.interpolate(a, b, t)
                self.assertAlmostEqual(result.getpixel((8, 0))[3], .85 * 255, delta=1)

    def test_moving_threshold_crossing_keeps_common_edge_opacity(self):
        a = Image.new('RGBA', (12, 1))
        b = Image.new('RGBA', a.size)
        for x, alpha in ((1, 255), (5, 255), (6, 127)):
            a.putpixel((x, 0), (200, 40, 10, alpha))
        for x, alpha in ((1, 255), (4, 255), (8, 128), (9, 128)):
            b.putpixel((x, 0), (200, 40, 10, alpha))
        for t in (.39999, .4, .40001):
            with self.subTest(t=t):
                result = vfx2d_inbetween.interpolate(a, b, t)
                self.assertAlmostEqual(result.getpixel((7, 0))[3], 127, delta=1)

    def test_moving_threshold_crossing_does_not_fill_shared_clear_corners(self):
        a = Image.new('RGBA', (16, 1))
        b = Image.new('RGBA', a.size)
        ink = (200, 40, 10)
        for image, stroke in ((a, ((0, 255), (1, 127))),
                              (b, ((9, 255), (10, 255), (11, 128)))):
            for x, alpha in stroke:
                image.putpixel((x, 0), (*ink, alpha))
        # Motion is ten pixels. Only the edge fraction of each filter
        # should contribute appreciable alpha at x=11.
        for first, second in ((a, b), (b, a)):
            for t in (.95, .97, .99):
                with self.subTest(reverse=first is b, t=t):
                    result = vfx2d_inbetween.interpolate(first, second, t if first is a else 1-t)
                    *rgb, alpha = result.getpixel((11, 0))
                    self.assertAlmostEqual(alpha, (1 - 10*(1-t)) * 128, delta=1)
                    self.assertEqual(tuple(rgb), ink)

    def test_faint_mark_crosses_integer_sampling_on_both_axes(self):
        a = Image.new('RGBA', (12, 1))
        b = Image.new('RGBA', a.size)
        for x, alpha in ((1, 255), (6, 96)):
            a.putpixel((x, 0), (200, 40, 10, alpha))
        for x, alpha in ((3, 255), (4, 255), (8, 96)):
            b.putpixel((x, 0), (200, 40, 10, alpha))
        for wide in (False, True):
            if wide:
                b.putpixel((9, 0), (200, 40, 10, 96))
            for transpose in (False, True):
                first = a.transpose(Image.Transpose.TRANSPOSE) if transpose else a
                second = b.transpose(Image.Transpose.TRANSPOSE) if transpose else b
                pixel = (0, 7) if transpose else (7, 0)
                for t in (.399, .4, .401, .5):
                    with self.subTest(wide=wide, transpose=transpose, t=t):
                        result = vfx2d_inbetween.interpolate(first, second, t)
                        # Each mark starts one pixel from the sample point.
                        first_weight = 1 - abs(1 - 2.5*t)
                        second_weight = 1 if wide else 1 - abs(1 - 2.5*(1-t))
                        expected = 96 * ((1-t)*first_weight + t*second_weight)
                        self.assertAlmostEqual(result.getpixel(pixel)[3], expected, delta=1)

    def test_faint_mark_crossing_with_fractional_motion_on_both_axes(self):
        a = Image.new('RGBA', (12, 12))
        b = Image.new('RGBA', a.size)
        a.putpixel((1, 1), (200, 40, 10, 255))
        for y in (3, 4):
            for x in (3, 4):
                b.putpixel((x, y), (200, 40, 10, 255))
        a.putpixel((6, 5), (200, 40, 10, 96))
        b.putpixel((8, 7), (200, 40, 10, 96))
        for wide in (False, True):
            if wide:
                ImageDraw.Draw(b).rectangle((8, 6, 9, 9), fill=(200, 40, 10, 96))
            for t in (.399, .4, .401):
                with self.subTest(wide=wide, t=t):
                    result = vfx2d_inbetween.interpolate(a, b, t)
                    # The horizontal and vertical displacements are equal.
                    first_weight = (1 - abs(1 - 2.5*t))**2
                    second_weight = 1 if wide else (1 - abs(1 - 2.5*(1-t)))**2
                    expected = 96 * ((1-t)*first_weight + t*second_weight)
                    self.assertAlmostEqual(result.getpixel((7, 6))[3], expected, delta=1)

    def test_antialiased_edge_fades_despite_distant_core_changes(self):
        ink = (200, 40, 10)
        a = Image.new('RGBA', (12, 1))
        a.putpixel((3, 0), (0, 255, 0, 255))
        a.putpixel((2, 0), (*ink, 96))
        for last in (6, 5):
            b = Image.new('RGBA', a.size, (0, 0, 255, 0))
            for x in (0, 3, last):
                b.putpixel((x, 0), (0, 255, 0, 255))
            motion = (last - 6) / 3
            for reverse in (False, True):
                first, second = (b, a) if reverse else (a, b)
                for t in (.0001, .01, .1, .5, .9, .99, .9999):
                    with self.subTest(motion=motion, reverse=reverse, t=t):
                        result = vfx2d_inbetween.interpolate(first, second, t)
                        progress = 1-t if reverse else t
                        # The faint pixel moves left as it fades into clear blue.
                        expected = 96 * (1-progress) * (1-abs(motion)*progress)
                        *rgb, alpha = result.getpixel((2, 0))
                        self.assertAlmostEqual(alpha, expected, delta=1)
                        if alpha:
                            self.assertEqual(tuple(rgb), ink)

    def test_fractional_fade_does_not_extend_the_core_over_faint_ink(self):
        a = Image.new('RGBA', (9, 7))
        b = Image.new('RGBA', a.size)
        green = (0, 255, 0, 255)
        a.putpixel((6, 3), green)
        a.putpixel((5, 3), (255, 0, 0, 96))
        for x in (2, 5):
            ImageDraw.Draw(b).line((x, 3, x, 5), fill=green)

        # Motion (-2.5, 1) samples A at (5.625, 2.75). B sees only
        # transparency, one pixel from green in both rows.
        pixel = vfx2d_inbetween.interpolate(a, b, .25).getpixel((5, 3))
        distance_a = .75 * (.625 - .375) - .25 * (.625 + .375*math.sqrt(2))
        coverage = .5 + .75 * distance_a - .25
        # Only the green fraction of the ink extends into clear corners.
        solid = 255 * .625 * coverage
        faint = 96 * .375 * .75 * .75
        self.assertAlmostEqual(pixel[3], solid + faint, delta=1)
        red = round(255 * faint / (solid + faint))
        self.assertEqual(pixel[:3], (red, 255-red, 0))

    def test_stationary_threshold_crossing_keeps_common_edge_opacity(self):
        a = Image.new('RGBA', (3, 1))
        b = Image.new('RGBA', a.size)
        for x, alpha in enumerate((127, 255, 127)):
            a.putpixel((x, 0), (200, 40, 10, alpha))
        for x, alpha in enumerate((128, 255, 128)):
            b.putpixel((x, 0), (200, 40, 10, alpha))
        for first, second in ((a, b), (b, a)):
            for t in (.25, .5, .75):
                with self.subTest(reverse=first is b, t=t):
                    result = vfx2d_inbetween.interpolate(first, second, t)
                    for x in (0, 2):
                        self.assertGreaterEqual(result.getpixel((x, 0))[3], 127)
                        self.assertLessEqual(result.getpixel((x, 0))[3], 128)

    def test_isolated_threshold_crossing_keeps_common_mark(self):
        a = Image.new('RGBA', (9, 1))
        for x in (0, 8):
            a.putpixel((x, 0), (255, 255, 255, 255))
        a.putpixel((4, 0), (255, 0, 0, 127))
        b = a.copy()
        b.putpixel((4, 0), (255, 0, 0, 128))
        for first, second in ((a, b), (b, a)):
            for t in (.1, .5, .8, .95):
                with self.subTest(reverse=first is b, t=t):
                    result = vfx2d_inbetween.interpolate(first, second, t)
                    *rgb, alpha = result.getpixel((4, 0))
                    self.assertIn(alpha, (127, 128))
                    self.assertEqual(tuple(rgb), (255, 0, 0))

    def test_faint_excess_over_fallback_core_keeps_its_own_color(self):
        a = Image.new('RGBA', (5, 1))
        b = Image.new('RGBA', a.size)
        for x in (1, 3):
            a.putpixel((x, 0), (0, 255, 0, 255))
        a.putpixel((2, 0), (255, 0, 0, 96))
        b.putpixel((2, 0), (0, 0, 255, 64))
        for first, second, t in ((a, b, .875), (b, a, .125)):
            with self.subTest(reverse=first is b):
                result = vfx2d_inbetween.interpolate(first, second, t)
                self.assertEqual(result.getpixel((2, 0)), (45, 0, 210, 68))

    def test_isolated_marks_survive_faint_only_mask_change(self):
        a = Image.new('RGBA', (5, 1))
        a.putpixel((0, 0), (255, 0, 0, 96))
        a.putpixel((4, 0), (0, 0, 255, 96))
        b = a.copy()
        b.putpixel((2, 0), (0, 255, 0, 255))
        for first, second in ((a, b), (b, a)):
            for t in (.01, .25, .5, .75, .99):
                with self.subTest(reverse=first is b, t=t):
                    result = vfx2d_inbetween.interpolate(first, second, t)
                    for x in (0, 4):
                        self.assertEqual(result.getpixel((x, 0)), a.getpixel((x, 0)))
                    if t == .5:
                        self.assertEqual(result.getpixel((2, 0)), (0, 0, 0, 0))

    def test_faint_only_mask_change_keeps_common_color_and_opacity(self):
        a = Image.new('RGBA', (5, 1))
        b = Image.new('RGBA', a.size)
        for x in (0, 4):
            a.putpixel((x, 0), (255, 0, 0, 64))
            b.putpixel((x, 0), (0, 0, 255, 96))
        b.putpixel((2, 0), (0, 255, 0, 255))
        # Distance coverage is zero at the marks, so only the shared 64
        # alpha units contribute, with equal red and blue premultiplied ink.
        for first, second in ((a, b), (b, a)):
            result = vfx2d_inbetween.interpolate(first, second, .5)
            for x in (0, 4):
                self.assertEqual(result.getpixel((x, 0)), (128, 0, 128, 64))

    def test_translated_marks_survive_faint_only_mask_change(self):
        a = Image.new('RGBA', (16, 9))
        moved = Image.new('RGBA', a.size)
        for x, ink in ((1, (255, 0, 0, 96)), (9, (0, 0, 255, 96))):
            a.putpixel((x, 1), ink)
            moved.putpixel((x+3, 4), ink)
        b = moved.copy()
        b.putpixel((8, 4), (0, 255, 0, 255))
        for first, second, reference in ((a, b, (a, moved)), (b, a, (moved, a))):
            for t in (.01, .125, .25, .5, .75, .875, .99):
                with self.subTest(reverse=first is b, t=t):
                    result = vfx2d_inbetween.interpolate(first, second, t)
                    expected = vfx2d_inbetween.interpolate(*reference, t)
                    for box in ((0, 0, 6, 9), (9, 0, 16, 9)):
                        actual = np.asarray(result.crop(box), dtype=int)
                        target = np.asarray(expected.crop(box), dtype=int)
                        np.testing.assert_allclose(actual[:, :, 3], target[:, :, 3], atol=1)
                        visible = target[:, :, 3] > 1
                        np.testing.assert_array_equal(actual[visible, :3], target[visible, :3])

    def test_invalid_inputs(self):
        a = self.disc(12)
        for t in (-.1, 1.1, math.nan, math.inf):
            with self.subTest(t=t), self.assertRaises(ValueError):
                vfx2d_inbetween.interpolate(a, a, t)
        with self.assertRaises(ValueError):
            vfx2d_inbetween.interpolate(a, Image.new('RGBA', (1, 1)), .5)
