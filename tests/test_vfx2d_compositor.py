"""Ground shadow, rim light and glow: geometry, light direction, color bounds and hostile input."""
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import PIL
from PIL import Image, ImageChops, ImageDraw

import vfx2d_compositor
from vfx2d_compositor import cel_glow, composite, drop_shadow, main, rim_light, write_composite

RED, BLACK, WHITE = (200, 60, 40), (0, 0, 0), (255, 255, 255)
FULL = {'color': '#ffffff', 'strength': 1}


def drawing(kind, box, *, color=RED, size=(128, 128), scale=4, opacity=255):
    """Antialiased by default; scale=1 gives hard pixel-art edges."""
    mask = Image.new('L', (size[0] * scale, size[1] * scale))
    left, top, right, bottom = (round(value * scale) for value in box)
    getattr(ImageDraw.Draw(mask), kind)((left, top, right - 1, bottom - 1), fill=opacity)
    mask = mask.reduce(scale)
    result = Image.new('RGBA', size)
    result.paste((*color, 255), (0, 0), mask.point([0] + [255] * 255))
    result.putalpha(mask)
    return result


def pet():
    with Image.open(ROOT / 'assets/pet/spritesheet.webp') as sheet:
        return sheet.convert('RGBA').crop((0, 0, 192, 208))


def spot(box, size=(128, 128), value=255):
    mask = Image.new('L', size)
    mask.paste(value, box)
    return mask


def pixels(image):
    """(x, y, pixel) for every pixel."""
    data, bands = image.tobytes(), len(image.getbands())
    for index in range(0, len(data), bands):
        yield index // bands % image.width, index // bands // image.width, data[index:index + bands]


def bounds(band, threshold):
    return band.point([255 * (value >= threshold) for value in range(256)]).getbbox()


def chunk(name, data):
    return struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name + data))


def png(size, rows=b'', header=None):
    header = chunk(b'IHDR', struct.pack('>2I5B', *size, 8, 6, 0, 0, 0)) if header is None else header
    return b'\x89PNG\r\n\x1a\n' + header + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b'')


class RimTests(unittest.TestCase):
    def test_lights_exactly_the_side_that_faces_the_light(self):
        # On a black disc a white rim shows its own weight, which geometry gives exactly.
        disc, radius, thickness = drawing('ellipse', (24, 24, 104, 104), color=BLACK), 40, 6
        for azimuth in (0, 30, 45, 90, 135, 200, 270, 315, -45):
            result, _ = rim_light(disc, azimuth, thickness_px=thickness, **FULL)
            light = math.cos(math.radians(azimuth)), -math.sin(math.radians(azimuth))
            lit = 0
            for x, y, (red, _, _, alpha) in pixels(result):
                x, y = x + .5 - 64, y + .5 - 64
                toward = x * light[0] + y * light[1]
                past = math.hypot(x + thickness * light[0], y + thickness * light[1]) - radius
                if toward < -1.5 or past < -1.5 or not alpha:
                    self.assertLessEqual(red, 5, (azimuth, x, y))    # rounding at the faint edge
                elif toward > 1.5 and past > 1.5 and math.hypot(x, y) < radius - 1:
                    self.assertGreaterEqual(red, 253, (azimuth, x, y))
                    lit += 1
            self.assertGreater(lit, 200)

    def test_azimuth_zero_is_right_and_ninety_is_above(self):
        block = drawing('rectangle', (40, 40, 90, 90), scale=1)
        for azimuth, box in ((0, (86, 40, 90, 90)), (90, (40, 40, 90, 44)), (180, (40, 40, 44, 90)), (270, (40, 86, 90, 90)),
                             (-90, (40, 86, 90, 90)), (360, (86, 40, 90, 90))):
            result, summary = rim_light(block, azimuth, thickness_px=4, **FULL)
            self.assertEqual(ImageChops.difference(result.convert('RGB'), block.convert('RGB')).getbbox(), box)
            self.assertEqual(summary['lit_px'], 200)

    def test_a_fraction_of_a_pixel_counts(self):
        block = drawing('rectangle', (40, 40, 90, 90), color=BLACK, opacity=254)    # not pixel art
        result, _ = rim_light(block, 90, thickness_px=2.5, **FULL)
        self.assertEqual([round(result.getpixel((60, y))[0] / 255, 1) for y in range(40, 44)], [1, 1, .5, 0])

    def test_the_outline_stays_and_colors_only_get_brighter(self):
        for image in (pet(), drawing('ellipse', (20, 30, 100, 90)), drawing('ellipse', (20, 30, 100, 90), scale=1, color=WHITE)):
            for color in ('#ffffff', '#204080', '#000000'):
                result, _ = rim_light(image, 60, color=color, strength=1)
                self.assertEqual(result.getchannel('A').tobytes(), image.getchannel('A').tobytes())
                self.assertTrue(all(new >= old for new, old in zip(result.tobytes(), image.tobytes())))
                # Screened: the result is below both a plain sum and full white, unless a color starts there.
                for band, light in zip('RGB', bytes.fromhex(color[1:])):
                    for old, new in {*zip(image.getchannel(band).tobytes(), result.getchannel(band).tobytes())}:
                        self.assertLessEqual(new, 255 - (255 - old) * (255 - light) / 255 + 1)

    def test_strength_scales_the_light(self):
        block = drawing('rectangle', (40, 40, 90, 90), color=BLACK)
        for strength in (0, .25, .8, 1):
            result, _ = rim_light(block, 90, color='#ff8000', strength=strength)
            self.assertEqual(result.getpixel((60, 40)), (round(255 * strength), round(128 * round(255 * strength) / 255), 0, 255))

    def test_a_thin_limb_is_lit_on_the_facing_half(self):
        limb = drawing('rectangle', (20, 60, 100, 66), scale=1)
        for azimuth, box in ((90, (20, 60, 100, 63)), (270, (20, 63, 100, 66))):
            result, _ = rim_light(limb, azimuth, thickness_px=20)
            self.assertEqual(ImageChops.difference(result.convert('RGB'), limb.convert('RGB')).getbbox(), box)

    def test_a_one_pixel_line_gets_a_rim_only_at_the_facing_end(self):
        line = drawing('rectangle', (20, 60, 100, 61), scale=1)
        result, summary = composite(line, rim={'azimuth_deg': 0, 'thickness_px': 3, **FULL})
        expected = line.copy()
        expected.paste((*WHITE, 255), (97, 60, 100, 61))
        self.assertEqual(result.tobytes(), expected.tobytes())
        self.assertEqual(summary['rim']['lit_px'], 3)
        self.assertEqual(summary['warnings'], [])

        result, summary = composite(line, rim={'azimuth_deg': 90, 'thickness_px': 3, **FULL})
        self.assertEqual(result.tobytes(), line.tobytes())
        self.assertEqual(summary['rim']['lit_px'], 0)
        self.assertIn('no edge to light', summary['warnings'][0])
        self.assertIn('across', summary['warnings'][0])
        self.assertIn('along', summary['warnings'][0])

    def test_the_band_starts_at_the_edge_even_across_a_narrow_gap(self):
        block = drawing('rectangle', (20, 20, 100, 100), color=BLACK, scale=1)
        block.paste((0, 0, 0, 0), (20, 60, 100, 62))
        result, _ = rim_light(block, 90, thickness_px=5, **FULL)
        self.assertEqual([y for y in range(128) if result.getpixel((50, y))[0]], [*range(20, 25), *range(62, 67)])

    def test_pixel_art_rays_stop_at_a_diagonal_gap(self):
        image = Image.new('RGBA', (64, 64))
        for y in range(64):
            for x in range(64):
                if x + y <= 59 or 61 <= x + y <= 64:
                    image.putpixel((x, y), (*BLACK, 255))
        for angle, expected in ((320, [0, 0, 255, 255]), (140, [255, 255, 0, 0])):
            with self.subTest(angle=angle):
                result, _ = rim_light(image, angle, thickness_px=4, **FULL)
                self.assertEqual([result.getpixel((x, 30))[0] for x in range(31, 35)], expected)

    def test_mixed_alpha_rays_stop_at_a_diagonal_gap(self):
        # One distant translucent pixel switches off the binary fast path, yet clear diagonal gaps must still stop light.
        distant = Image.new('RGBA', (64, 64))
        for y in range(64):
            for x in range(64):
                if x + y <= 59 or 61 <= x + y <= 64:
                    distant.putpixel((x, y), (*BLACK, 255))
        distant.putpixel((0, 0), (*BLACK, 254))
        for angle, expected in ((320, [0, 0, 255, 255]), (140, [255, 255, 0, 0])):
            with self.subTest(case='distant translucent pixel', angle=angle):
                result, _ = rim_light(distant, angle, thickness_px=4, **FULL)
                self.assertEqual([result.getpixel((x, 30))[0] for x in range(31, 35)], expected)

        # A two-pixel strip whose forward and backward clear exits both fall within one pixel still lights only its facing half.
        narrow = Image.new('RGBA', (64, 64))
        for y in range(64):
            for x in range(64):
                if x + y <= 59 or 61 <= x + y <= 62:
                    narrow.putpixel((x, y), (*BLACK, 255))
        narrow.putpixel((0, 0), (*BLACK, 254))
        for angle, expected in ((320, [0, 255]), (140, [255, 0])):
            with self.subTest(case='two-pixel strip with distant translucent pixel', angle=angle):
                result, _ = rim_light(narrow, angle, thickness_px=4, **FULL)
                self.assertEqual([result.getpixel((x, 30))[0] for x in range(31, 33)], expected)

        # Translucent and soft-edged limbs across a clear diagonal gap also light only the facing half.
        translucent = Image.new('RGBA', (64, 64))
        soft = Image.new('RGBA', (64, 64))
        for y in range(64):
            for x in range(64):
                total = x + y
                if total <= 59:
                    translucent.putpixel((x, y), (*BLACK, 255))
                    soft.putpixel((x, y), (*BLACK, 180 if total == 59 else 255))
                elif 61 <= total <= 64:
                    translucent.putpixel((x, y), (*BLACK, 128))
                    soft.putpixel((x, y), (*BLACK, 180 if total in (61, 64) else 255))
        for name, image in (('translucent limb', translucent), ('soft-edged limb', soft)):
            for angle, expected in ((320, [0, 0, 255, 255]), (140, [255, 255, 0, 0])):
                with self.subTest(case=name, angle=angle):
                    result, _ = rim_light(image, angle, thickness_px=4, **FULL)
                    self.assertEqual([result.getpixel((x, 30))[0] for x in range(31, 35)], expected)

    def test_pixel_art_rays_cross_corners_at_the_exact_band_distance(self):
        image = Image.new('RGBA', (5, 5))
        for i in range(1, 4):
            image.putpixel((i, i), (*BLACK, 255))
        for thickness, count in ((.7, 0), (.71, 1), (4, 1)):
            result, record = rim_light(image, 315, thickness_px=thickness, **FULL)
            self.assertEqual(record['lit_px'], count)
            self.assertEqual(result.getpixel((3, 3))[0], 255 * count)

    def test_shallow_ray_skips_cells_touched_only_at_a_corner(self):
        image = Image.new('RGBA', (7, 5))
        image.paste((*BLACK, 255), (2, 2, 5, 3))
        image.putpixel((1, 1), (*BLACK, 255))
        angle = -math.degrees(math.atan(1 / 3))
        result, _ = rim_light(image, angle, thickness_px=2, **FULL)
        self.assertEqual(result.getpixel((3, 2)), (*WHITE, 255))

    def test_half_transparent_drawings_are_lit_like_opaque_ones(self):
        for opacity in (40, 128, 255):
            result, _ = rim_light(drawing('rectangle', (40, 40, 90, 90), color=BLACK, opacity=opacity), 90, thickness_px=4, **FULL)
            self.assertEqual([result.getpixel((60, y)) for y in (40, 43, 44, 89)],
                             [(*WHITE, opacity)] * 2 + [(*BLACK, opacity)] * 2)

    def test_the_canvas_edge_counts_as_an_outline(self):
        bust = drawing('rectangle', (40, 40, 90, 128), color=BLACK, scale=1)
        result, _ = composite(bust, rim={'azimuth_deg': 270, **FULL}, padding=4)
        self.assertEqual([result.getpixel((64, y)) for y in range(128, 133)],
                         [(*BLACK, 255)] + [(*WHITE, 255)] * 3 + [(0, 0, 0, 0)])

    def test_pixel_art_gains_one_color_per_color(self):
        image = drawing('ellipse', (20, 20, 100, 100), scale=1)
        result, _ = rim_light(image, 37, thickness_px=3.3, strength=.6)
        self.assertEqual(len(result.getcolors()), 3)
        self.assertGreater(len(rim_light(drawing('ellipse', (20, 20, 100, 100)), 37)[0].getcolors()), 10)
        block = drawing('rectangle', (40, 40, 90, 90), scale=1)
        for thickness, rows in ((2, 2), (2.25, 2), (2.75, 3)):    # a pixel is lit from half on
            self.assertEqual(rim_light(block, 90, thickness_px=thickness)[1]['lit_px'], 50 * rows)


class ShadowTests(unittest.TestCase):
    def test_the_contact_shadow_is_an_ellipse_on_the_ground_under_the_mass(self):
        for flatness in (.1, .25, 1):
            layer, (left, top), summary = drop_shadow(drawing('ellipse', (30, 20, 90, 100)), blur_px=0, opacity=1, flatness=flatness)
            box = bounds(layer.getchannel('A'), 128)
            # As wide as the drawn ellipse, and flatness times as high.
            for got, wanted in zip((box[0] + left, box[1] + top, box[2] + left, box[3] + top),
                                   (30, 100 - 30 * flatness, 90, 100 + 30 * flatness)):
                self.assertAlmostEqual(got, wanted, delta=1)
            self.assertEqual((summary['ground_y'], summary['lean']), (100, None))
            alpha = layer.getchannel('A')
            for band, corner, middle in ((alpha, left, 60), (alpha.transpose(Image.Transpose.TRANSPOSE), top, 100)):
                mass = [sum(band.crop((x, 0, x + 1, band.height)).tobytes()) for x in range(band.width)]
                self.assertAlmostEqual(sum((x + .5) * value for x, value in enumerate(mass)) / sum(mass) + corner, middle, delta=.1)

    def test_a_thin_tail_hardly_moves_the_contact_shadow(self):
        image = drawing('rectangle', (20, 40, 60, 100))
        image.paste((*RED, 255), (60, 90, 120, 92))
        layer, (left, _), _ = drop_shadow(image, blur_px=0, opacity=1)
        box = bounds(layer.getchannel('A'), 128)
        self.assertLess((box[0] + box[2]) / 2 + left, 45)
        self.assertLess(box[2] - box[0], 65)

    def test_a_faint_trace_below_the_feet_is_not_the_ground(self):
        image = drawing('rectangle', (40, 40, 80, 90))
        image.paste((*RED, 15), (50, 110, 60, 111))
        self.assertEqual(drop_shadow(image)[2]['ground_y'], 90)
        image.paste((*RED, 16), (50, 110, 60, 111))
        self.assertEqual(drop_shadow(image)[2]['ground_y'], 111)

    def test_the_projected_shadow_is_the_silhouette_laid_down(self):
        # The top edge is 80 above the ground, so it lands lean * 80 to the side and flatness * 80 up or down.
        block = drawing('rectangle', (40, 20, 60, 100))
        for lean, flatness in ((.5, .25), (-1, .5), (0, 1), (.5, -.25), (-2, -.1)):
            layer, (left, top), _ = drop_shadow(block, 'projected', lean=lean, flatness=flatness, blur_px=0, opacity=1)
            alpha = layer.getchannel('A')
            slant = 1 + abs(lean / flatness) / 2      # how far the edge moves within half a row
            for y in range(alpha.height):
                height = (100 - (y + top + .5)) / flatness
                row = bounds(alpha.crop((0, y, alpha.width, y + 1)), 128)
                if 2 / abs(flatness) < height < 80 - 2 / abs(flatness):
                    self.assertAlmostEqual(row[0] + left, 40 + lean * height, delta=slant)
                    self.assertAlmostEqual(row[2] + left, 60 + lean * height, delta=slant)
                elif height < -1 / abs(flatness) or height > 80 + 1 / abs(flatness):
                    self.assertIsNone(row)

    def test_a_lower_ground_moves_the_shadow_away_from_the_feet(self):
        block = drawing('rectangle', (40, 20, 60, 80))
        layer, (_, top), _ = drop_shadow(block, ground_y=110, blur_px=0, opacity=1)
        box = bounds(layer.getchannel('A'), 128)
        self.assertAlmostEqual((box[1] + box[3]) / 2 + top, 110, delta=1)
        layer, (left, top), _ = drop_shadow(block, 'projected', ground_y=110, lean=1, flatness=.5, blur_px=0, opacity=1)
        box = bounds(layer.getchannel('A'), 128)
        for got, wanted in zip((box[0] + left, box[1] + top, box[2] + left, box[3] + top), (70, 65, 150, 95)):
            self.assertAlmostEqual(got, wanted, delta=1.5)

    def test_a_thin_projected_shadow_keeps_its_coverage_as_the_caster_moves(self):
        for flatness in (.05, .07, .1, .2, .25, .5, 1):
            for direction in (1, -1):
                for y in range(8, 19):
                    with self.subTest(flatness=direction * flatness, y=y):
                        bar = drawing('rectangle', (20, y, 100, y + 2), scale=1)
                        layer, (left, _), _ = drop_shadow(bar, 'projected', ground_y=20, lean=0,
                                                         flatness=direction * flatness, blur_px=0, opacity=1)
                        column = layer.getchannel('A').crop((60 - left, 0, 61 - left, layer.height))
                        self.assertAlmostEqual(sum(column.tobytes()), 2 * 255 * flatness, delta=2)

    def test_projected_shadow_counts_only_the_part_above_fractional_ground(self):
        bar = drawing('rectangle', (20, 19, 100, 24), scale=1)
        for flatness in (.05, -.05, .25, -.25, 1, -1):
            for ground in (19.25, 20.5):
                with self.subTest(flatness=flatness, ground=ground):
                    layer, (left, _), _ = drop_shadow(bar, 'projected', ground_y=ground, lean=0,
                                                     flatness=flatness, blur_px=0, opacity=1)
                    column = layer.getchannel('A').crop((60 - left, 0, 61 - left, layer.height))
                    self.assertAlmostEqual(sum(column.tobytes()), (ground - 19) * abs(flatness) * 255, delta=2)

    def test_a_thin_projected_shadow_has_no_gaps_at_a_strong_lean(self):
        post = drawing('rectangle', (54, 8, 55, 24), scale=1)
        for flatness in (.05, -.05, .1, -.1):
            for lean in (4, -4):
                with self.subTest(flatness=flatness, lean=lean):
                    layer, (left, _), _ = drop_shadow(post, 'projected', ground_y=30, lean=lean,
                                                     flatness=flatness, blur_px=0, opacity=1)
                    alpha = layer.getchannel('A')
                    start, end = sorted(54 + lean * (30 - y) - left for y in (8, 24))
                    for x in range(start + 4, end - 4):
                        column = alpha.crop((x, 0, x + 1, layer.height))
                        self.assertAlmostEqual(sum(column.tobytes()), 255 * abs(flatness / lean), delta=2)

    def test_projected_shadow_limits_the_size_of_each_sampled_image(self):
        image = drawing('rectangle', (0, 10, 257, 12), size=(257, 32), scale=1)
        settings = dict(ground_y=20, lean=0, flatness=.05, blur_px=0, opacity=1)
        expected, _, _ = drop_shadow(image, 'projected', **settings)
        with mock.patch.object(vfx2d_compositor, '_MAX_WORK', 2500), \
                mock.patch.object(Image.Image, 'transform', autospec=True, side_effect=Image.Image.transform) as transform:
            layer, _, _ = drop_shadow(image, 'projected', **settings)
        self.assertTrue(transform.call_args_list)
        for call in transform.call_args_list:
            self.assertLessEqual(math.prod(call.args[1]), 2500)
        self.assertEqual(layer.tobytes(), expected.tobytes())

    def test_blur_softens_and_keeps_the_mass_and_is_never_cut(self):
        image = drawing('ellipse', (30, 20, 90, 100))
        for kind in vfx2d_compositor.SHADOWS:
            sharp = sum(drop_shadow(image, kind, blur_px=0, opacity=1)[0].getchannel('A').tobytes())
            for blur in (.3, 3, 20, 64):
                alpha = drop_shadow(image, kind, blur_px=blur, opacity=1)[0].getchannel('A')
                self.assertAlmostEqual(sum(alpha.tobytes()) / sharp, 1, delta=.12 if blur == 64 else .03)
                rim = alpha.copy()
                rim.paste(0, (1, 1, alpha.width - 1, alpha.height - 1))
                self.assertIsNone(rim.getbbox())

    def test_the_shadow_lies_under_the_drawing_in_one_color(self):
        image = drawing('rectangle', (40, 40, 80, 90))
        result, _ = composite(image, shadow={'color': '#102030', 'opacity': .5})
        self.assertEqual(result.crop((40, 40, 80, 90)).tobytes(), image.crop((40, 40, 80, 90)).tobytes())
        below = result.crop((0, 90, 128, 128))
        self.assertAlmostEqual(below.getchannel('A').getextrema()[1], 122, delta=6)
        self.assertEqual({pixel[:3] for *_, pixel in pixels(below) if pixel[3]}, {bytes((16, 32, 48))})

    def test_refuses_what_casts_no_shadow(self):
        with self.assertRaisesRegex(ValueError, 'no pixel reaches'):
            drop_shadow(Image.new('RGBA', (32, 32), (*RED, 15)))
        with self.assertRaisesRegex(ValueError, 'below the ground'):
            drop_shadow(drawing('rectangle', (40, 40, 80, 90)), 'projected', ground_y=30)
        with self.assertRaisesRegex(ValueError, 'only a projected'):
            drop_shadow(drawing('rectangle', (40, 40, 80, 90)), lean=.2)


class GlowTests(unittest.TestCase):
    def setUp(self):
        self.image = drawing('rectangle', (30, 30, 98, 98), color=(40, 30, 30))
        self.image.paste((0, 200, 100, 255), (60, 60, 68, 68))    # an eye
        self.eye = spot((60, 60, 68, 68))

    def test_light_fades_evenly_around_the_marked_part_in_its_color(self):
        layer, (left, top), _ = cel_glow(self.image, self.eye, radius_px=5)
        near, far = layer.getpixel((64 - left, 58 - top)), layer.getpixel((64 - left, 52 - top))
        self.assertEqual(near[0], 0)
        self.assertAlmostEqual(near[1], 2 * near[2], delta=2)
        self.assertGreater(near[1], 2 * far[1])
        self.assertGreater(far[1], 0)
        greens = [layer.getpixel((x - left, y - top))[1] for x, y in ((57, 64), (70, 63), (63, 70), (64, 57))]
        self.assertLessEqual(max(greens) - min(greens), 1)

    def test_the_radius_is_the_deviation_of_a_gaussian(self):
        image, mask = drawing('rectangle', (10, 10, 118, 118), color=WHITE), spot((60, 10, 61, 118))
        for radius in (.5, 2, 6, 20):
            layer, (left, top), _ = cel_glow(image, mask, radius_px=radius, strength=1)
            row = layer.crop((0, 64 - top, layer.width, 65 - top)).getchannel(0).tobytes()
            middle, mass = 60 - left, sum(row)
            self.assertEqual((row[0], row[-1]), (0, 0))
            self.assertAlmostEqual(math.sqrt(sum((x - middle) ** 2 * value for x, value in enumerate(row)) / mass), radius,
                                   delta=.2 * radius if radius > 1 else .35)

    def test_only_visible_marked_parts_glow_and_brightness_counts(self):
        def light(mask):
            return sum(cel_glow(self.image, mask, color='#ffffff', strength=1)[0].getchannel(0).tobytes())
        full = light(self.eye)
        self.assertAlmostEqual(light(spot((60, 60, 68, 68), value=128)) / full, .5, delta=.1)
        clear = Image.new('RGBA', (128, 128), (*WHITE, 0))
        clear.paste((*WHITE, 255), (60, 60, 68, 68))
        self.assertEqual(light(clear), full)
        outside = self.eye.copy()
        outside.paste(255, (0, 0, 20, 20))    # where the drawing is clear
        self.assertEqual(light(outside), full)
        with self.assertRaisesRegex(ValueError, 'no visible part'):
            light(spot((0, 0, 20, 20)))

    def test_every_color_stays_within_its_opacity_and_nothing_clips(self):
        for color in (None, '#ff8000', '#ffffff'):
            for strength in (.3, 1, 4):
                layer, _, _ = cel_glow(self.image, self.eye, color=color, strength=strength)
                self.assertTrue(all(max(pixel[:3]) == pixel[3] for *_, pixel in pixels(layer)))
                result, _ = composite(self.image, glow={'mask': self.eye, 'color': color, 'strength': strength})
                before = self.image.convert('RGBa').tobytes()
                self.assertTrue(all(new >= old - 1 for new, old in zip(result.convert('RGBa').tobytes(), before)))
        inside = composite(self.image, glow={'mask': self.eye, 'color': '#ffffff', 'strength': 4})[0]
        layer, (left, top), _ = cel_glow(self.image, self.eye, color='#ffffff', strength=4)
        light = layer.getpixel((64 - left, 64 - top))[0]
        self.assertGreater(light, 120)
        for new, old in zip(inside.getpixel((64, 64)), (0, 200, 100)):
            self.assertAlmostEqual(new, 255 - (255 - old) * (255 - light) / 255, delta=1)
        # Twice the strength is the light screened on twice, not doubled and cut at white.
        one, two = (cel_glow(self.image, self.eye, color='#ff8000', strength=value)[0] for value in (1, 2))
        self.assertLessEqual(max(ImageChops.difference(ImageChops.screen(one, one), two).tobytes()), 2)

    def test_weak_glow_scales_even_saturated_channels(self):
        mask = spot((40, 40, 80, 80))
        black = Image.new('RGBA', mask.size, 'black')
        colored = Image.new('RGBA', mask.size, (255, 250, 100, 255))
        for strength in (0, .001, .1, .5, 1):
            with self.subTest(strength=strength):
                glow = {'mask': mask, 'radius_px': 2, 'strength': strength}
                result, _ = composite(black, glow={**glow, 'color': '#ffffff'})
                self.assertEqual(result.getpixel((60, 60)), (round(255 * strength),) * 3 + (255,))
                layer, (left, top), _ = cel_glow(colored, **glow)
                expected = tuple(round(channel * strength) for channel in (255, 250, 100, 255))
                self.assertEqual(layer.getpixel((60 - left, 60 - top)), expected)

    def test_dark_parts_make_no_haze(self):
        image = drawing('rectangle', (50, 50, 70, 70), color=BLACK)
        result, summary = composite(image, glow={'mask': spot((50, 50, 70, 70))})
        self.assertEqual(result.tobytes(), image.tobytes())
        self.assertIn('no light', summary['warnings'][0])
        result, summary = composite(image, glow={'mask': spot((50, 50, 70, 70)), 'color': '#ff0000'})
        self.assertEqual((result.getpixel((48, 60))[:3], summary['warnings']), ((255, 0, 0), []))

    def test_light_past_the_outline_has_a_soft_alpha_and_brightens_the_shadow(self):
        image, mask = drawing('rectangle', (50, 50, 70, 70), color=(255, 0, 0)), spot((50, 50, 70, 70))
        result, _ = composite(image, glow={'mask': mask})
        alphas = [result.getpixel((x, 60))[3] for x in range(49, 34, -1)]
        self.assertEqual(alphas, sorted(alphas, reverse=True))
        self.assertTrue(250 > alphas[0] > 60 and alphas[-1] < 12)
        shadow = composite(image, shadow={'opacity': 1})[0].getpixel((60, 72))
        both = composite(image, shadow={'opacity': 1}, glow={'mask': mask})[0].getpixel((60, 72))
        self.assertGreater(both[0], shadow[0] + 60)

    def test_pixels_the_light_does_not_reach_are_untouched(self):
        image = drawing('ellipse', (10, 10, 118, 118), opacity=90)
        result, _ = composite(image, glow={'mask': spot((60, 60, 62, 62)), 'radius_px': 2})
        self.assertEqual(result.crop((0, 0, 128, 45)).tobytes(), image.crop((0, 0, 128, 45)).tobytes())


class CompositeTests(unittest.TestCase):
    def test_all_passes_together(self):
        image, mask = pet(), spot((80, 90, 90, 100), (192, 208))
        result, summary = composite(image, shadow={'kind': 'ellipse'}, rim={'azimuth_deg': 60}, glow={'mask': mask}, padding=20)
        self.assertEqual((result.size, summary['warnings'], summary['padding']), ((232, 248), [], 20))
        # Rim first, then the shadow beneath, then the glow above.
        step = composite(rim_light(image, 60)[0], shadow={}, padding=20)[0]
        step = composite(step, glow={'mask': mask.crop((-20, -20, 212, 228))})[0]
        self.assertEqual(result.tobytes(), step.tobytes())
        self.assertTrue(all(summary[name] for name in ('shadow', 'rim', 'glow')))
        self.assertEqual([composite(image, rim={})[1][name] for name in ('shadow', 'glow')], [None, None])

    def test_clear_pixels_hide_no_color(self):
        image = pet()
        image.paste((0, 255, 0, 0), (0, 0, 20, 20))
        for passes in ({'rim': {}}, {'shadow': {'kind': 'projected'}, 'padding': 60},
                       {'glow': {'mask': spot((80, 90, 90, 100), image.size)}}):
            result, _ = composite(image, **passes)
            self.assertEqual({pixel for *_, pixel in pixels(result) if not pixel[3]}, {bytes(4)})

    def test_an_effect_that_would_be_cut_names_the_padding_it_needs(self):
        blocks = {'left': (2, 40, 22, 80), 'top': (40, 2, 80, 22), 'right': (106, 40, 126, 80), 'bottom': (40, 106, 80, 126)}
        for side, box in blocks.items():
            image, needed = drawing('rectangle', box, color=WHITE), None
            for passes in ({'glow': {'mask': spot(box)}}, {'glow': {'mask': spot(box)}, 'rim': {}, 'shadow': {'opacity': 0}}):
                with self.subTest(side), self.assertRaisesRegex(ValueError, r'needs a padding of (\d+)$') as caught:
                    composite(image, **passes)
                needed = int(str(caught.exception).split()[-1])
                with self.assertRaisesRegex(ValueError, f'needs a padding of {needed}$'):
                    composite(image, padding=needed - 1, **passes)
                alpha = composite(image, padding=needed, **passes)[0].getchannel('A').getbbox()
                self.assertIn(0, (alpha[0], alpha[1], 128 + 2 * needed - alpha[2], 128 + 2 * needed - alpha[3]))
        # The larger need of two passes wins.
        image = drawing('rectangle', (40, 40, 80, 126))
        for radius in (1, 12):
            passes, needs = {'shadow': {}, 'glow': {'mask': spot((40, 100, 80, 126)), 'radius_px': radius}}, []
            for name in passes:
                with self.assertRaises(ValueError) as caught:
                    composite(image, **{name: passes[name]})
                needs.append(int(str(caught.exception).split()[-1]))
            self.assertEqual(needs[1] > needs[0], radius == 12)
            with self.assertRaisesRegex(ValueError, f'of {max(needs)}$'):
                composite(image, **passes)

    def test_rejects_bad_arguments(self):
        image, nan, inf = drawing('rectangle', (40, 40, 80, 80)), math.nan, math.inf
        mask = spot((50, 50, 60, 60))
        numbers = (nan, inf, -inf, True, None, '1', 10 ** 400, [1])
        cases = [('padding', {'rim': {}, 'padding': value}) for value in (-1, 1025, 1., True, None)]
        cases += [('nothing to do', {})]
        cases += [('shadow is one of', {'shadow': {'kind': value}}) for value in ('drop', None, 1, ['ellipse'])]
        for name, key, label, extra in (
                ('rim', 'azimuth_deg', 'azimuth', (361, -361)), ('rim', 'thickness_px', 'thickness', (0, .49, 65)),
                ('rim', 'strength', 'rim strength', (-.1, 1.1)), ('shadow', 'opacity', 'opacity', (-.1, 1.1)),
                ('shadow', 'blur_px', 'blur', (-1, 65)), ('shadow', 'flatness', 'flatness', (0, .04, -.25, 1.1)),
                ('shadow', 'ground_y', 'ground', (-1, 1153)), ('glow', 'radius_px', 'radius', (0, 65)),
                ('glow', 'strength', 'glow strength', (-1, 4.1))):
            values = [value for value in (*numbers, *extra) if value is not None or key != 'ground_y']
            cases += [(label, {name: {key: value, **({'mask': mask} if name == 'glow' else {})}}) for value in values]
        cases += [(label, {'shadow': {'kind': 'projected', key: value}})
                  for key, label, values in (('flatness', 'flatness', (0, .04, -.04, -1.1, nan)), ('lean', 'lean', (4.1, -4.1, nan, '1')))
                  for value in values]
        for value in ('red', '#fff', '#12345g', '#1234567', '#123456\n', 5, b'#123456', (1, 2, 3)):
            cases += [('rrggbb', {'rim': {'color': value}}), ('rrggbb', {'shadow': {'color': value}}),
                      ('rrggbb', {'glow': {'mask': mask, 'color': value}})]
        cases += [('same size', {'glow': {'mask': Image.new('L', (127, 128), 255)}})]
        for label, options in cases:
            with self.subTest(options), self.assertRaisesRegex(ValueError, label):
                composite(image, **options)
        for passes in ({'rim': {}}, {'glow': {'mask': spot((0, 0, 32, 32), (32, 32))}}, {'shadow': {}}):
            with self.assertRaisesRegex(ValueError, 'nothing|no visible'):
                composite(Image.new('RGBA', (32, 32)), **passes)

    def test_rejects_oversized_work_before_doing_it(self):
        wide = Image.new('RGBA', (400_000, 1), (*WHITE, 255))
        with mock.patch.object(Image.Image, 'filter', side_effect=AssertionError('drawn')), \
                mock.patch.object(Image.Image, 'transform', side_effect=AssertionError('drawn')):
            with self.assertRaisesRegex(ValueError, 'canvas exceeds'):
                composite(wide, rim={}, padding=8)
            with self.assertRaisesRegex(ValueError, 'canvas exceeds'):
                composite(Image.new('L', (2_000_001, 1)), rim={})
            for passes in ({'rim': {'thickness_px': 20}}, {'glow': {'mask': wide}}, {'shadow': {}},
                           {'shadow': {'kind': 'projected', 'blur_px': 9}}):
                with self.assertRaisesRegex(ValueError, 'would cover more than'):
                    composite(wide, **passes)

    def test_tiny_drawings_work(self):
        for size in ((1, 1), (1, 9), (9, 1)):
            image = Image.new('RGBA', size, (*WHITE, 255))
            for kind in vfx2d_compositor.SHADOWS:
                result, _ = composite(image, shadow={'kind': kind, 'flatness': .05}, rim={}, glow={'mask': image}, padding=64)
                self.assertIsNotNone(result.getbbox())

    def test_does_not_change_the_images_it_is_given(self):
        image, mask = pet(), pet()
        before = image.tobytes()
        composite(image, shadow={}, rim={}, glow={'mask': mask}, padding=64)
        self.assertEqual((image.tobytes(), mask.tobytes()), (before, before))


class GuideTests(unittest.TestCase):
    def test_skill_links_to_compositor_guide(self):
        guide = 'references/vfx2d-compositor.md'
        self.assertTrue((ROOT / guide).is_file())
        self.assertIn(f']({guide})', (ROOT / 'SKILL.md').read_text(encoding='utf-8'))


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.sprite, self.mask = self.root / 'idle.png', self.root / 'eyes.png'
        drawing('ellipse', (34, 40, 94, 100)).save(self.sprite)
        spot((50, 60, 58, 68)).save(self.mask)

    def run_command(self, *extra, source=None, output='out'):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(['--input', str(source or self.sprite), '--output', str(self.root / output), *(extra or ('--rim-azimuth', '45'))])
        return code, out.getvalue(), err.getvalue()

    def refused(self, *extra, **options):
        """The error of a run that must fail with this tool's own message and leave nothing behind."""
        before = sorted(self.root.iterdir())
        code, out, err = self.run_command(*extra, **options)
        self.assertEqual((code, out), (1, ''))
        report = json.loads(err)
        self.assertEqual((set(report), report['ok']), ({'ok', 'error'}, False))
        self.assertNotIn(self.root.name, err)
        self.assertEqual(sorted(self.root.iterdir()), before)
        return report['error']

    def test_writes_the_image_and_its_record(self):
        before = self.sprite.read_bytes(), self.mask.read_bytes()
        code, out, err = self.run_command(
            '--shadow', 'projected', '--shadow-color', '#102030', '--shadow-opacity', '0.5', '--shadow-blur', '2', '--shadow-flatness=-0.3',
            '--shadow-lean=-0.4', '--shadow-ground', '101', '--rim-azimuth=-30', '--rim-thickness', '4', '--rim-color', '#80C0FF',
            '--rim-strength', '0.7', '--glow-mask', str(self.mask), '--glow-radius', '5', '--glow-color', '#ffee00', '--glow-strength', '2',
            '--padding', '30')
        self.assertEqual((code, err), (0, ''))
        record = json.loads((self.root / 'out/composite.json').read_bytes())
        self.assertEqual({'ok': True, **record}, json.loads(out))
        with Image.open(self.sprite) as source, Image.open(self.mask) as mask:
            expected, summary = composite(
                source, padding=30, rim={'azimuth_deg': -30, 'thickness_px': 4, 'color': '#80c0ff', 'strength': .7},
                shadow={'kind': 'projected', 'color': '#102030', 'opacity': .5, 'blur_px': 2, 'flatness': -.3, 'lean': -.4, 'ground_y': 101},
                glow={'mask': mask, 'radius_px': 5, 'color': '#ffee00', 'strength': 2})
        data = (self.root / 'out/composite.png').read_bytes()
        with Image.open(io.BytesIO(data)) as written:
            self.assertEqual((written.mode, written.tobytes()), ('RGBA', expected.tobytes()))
        self.assertEqual(record, {
            'schema_version': 1, 'kind': 'vfx2d-composite', 'source_sha256': hashlib.sha256(before[0]).hexdigest(),
            'glow_mask_sha256': hashlib.sha256(before[1]).hexdigest(), **summary, 'pillow': PIL.__version__,
            'image': {'path': 'composite.png', 'size': [188, 188], 'sha256': hashlib.sha256(data).hexdigest(),
                      'pixels_sha256': hashlib.sha256(expected.tobytes()).hexdigest()}})
        self.assertEqual(summary['rim']['color'], '#80c0ff')
        self.assertEqual(sorted(path.name for path in self.root.rglob('*')), ['composite.json', 'composite.png', 'eyes.png', 'idle.png', 'out'])
        self.assertEqual((self.sprite.read_bytes(), self.mask.read_bytes()), before)

    def test_the_same_input_gives_the_same_bytes(self):
        for name in ('one', 'two'):
            self.assertEqual(self.run_command('--shadow', 'ellipse', '--glow-mask', str(self.mask), output=name)[0], 0)
        for name in ('composite.png', 'composite.json'):
            self.assertEqual((self.root / 'one' / name).read_bytes(), (self.root / 'two' / name).read_bytes())
        record = json.loads((self.root / 'one/composite.json').read_bytes())
        self.assertIsNone(record['rim'])

    def test_never_replaces_an_existing_output(self):
        (self.root / 'out').mkdir()
        (self.root / 'out/keep.txt').write_text('mine')
        self.assertIn('choose a new folder', self.refused())
        self.assertEqual([path.name for path in (self.root / 'out').iterdir()], ['keep.txt'])

    def test_an_output_that_appears_during_the_run_is_kept(self):
        def racing(*arguments, **options):
            (self.root / 'out').mkdir()
            return composite(*arguments, **options)
        with mock.patch.object(vfx2d_compositor, 'composite', racing):
            code, _, err = self.run_command()
        self.assertEqual((code, json.loads(err)['ok']), (1, False))
        self.assertNotIn(self.root.name, err)
        self.assertEqual(list((self.root / 'out').iterdir()), [])

    def test_a_failed_run_leaves_nothing_behind_and_repeats_no_path(self):
        with mock.patch.object(Path, 'write_bytes', side_effect=OSError(28, 'No space left', str(self.root / 'secret'))):
            self.assertIn('No space left', self.refused())
        self.assertIn('could not', self.refused(output='idle.png/below'))    # the parent is a file
        self.assertIn('azimuth', self.refused('--rim-azimuth', 'nan'))
        self.assertIn('padding of', self.refused('--shadow', 'projected', '--shadow-flatness=-1'))

    def test_usage_errors_exit_with_two(self):
        for extra in (('--padding', '1'), ('--rim-color', '#ffffff'), ('--shadow-blur', '0'), ('--shadow', 'ellipse', '--glow-radius', '3'),
                      ('--shadow', 'round'), ('--rim-azimuth', 'x'), ('--rim-azimuth', '1', '--padding', '1.5')):
            with self.subTest(extra), self.assertRaises(SystemExit) as caught:
                self.run_command(*extra)
            self.assertEqual(caught.exception.code, 2)

    def test_rejects_hostile_images(self):
        good = self.sprite.read_bytes()
        animated, jpeg, gray = io.BytesIO(), io.BytesIO(), io.BytesIO()
        drawing('ellipse', (9, 9, 60, 60)).save(animated, 'WEBP', save_all=True, append_images=[drawing('ellipse', (20, 20, 60, 60))])
        Image.new('RGB', (8, 8)).save(jpeg, 'JPEG')
        Image.new('I;16', (8, 8), 16384).save(gray, 'PNG')
        late = b''.join(chunk(b'IHDR', struct.pack('>2I5B', *size, 8, 6, 0, 0, 0)) for size in ((8, 8), (1500, 1400)))
        rgb_header = chunk(b'IHDR', struct.pack('>2I5B', 1, 1, 8, 2, 0, 0, 0))
        palette_header = chunk(b'IHDR', struct.pack('>2I5B', 1, 1, 8, 3, 0, 0, 0))
        late_palette = png(None, bytes(4), rgb_header)[:-12] + palette_header + chunk(b'tRNS', b'') + chunk(b'IEND', b'')
        cases = {'empty': (b'', 'not a readable'), 'text': (b'not an image', 'not a readable'),
                 'truncated': (good[:len(good) // 2], 'not a readable'), 'jpeg': (jpeg.getvalue(), 'not a readable'),
                 'animated': (animated.getvalue(), 'animated'), 'gray': (gray.getvalue(), '16-bit'),
                 'huge': (png((2_000_001, 1)), '2000000 pixels'), 'warned': (png((10_000, 10_000)), '2000000 pixels'),
                 'bomb': (png((60_000, 60_000)), 'not a readable'), 'second header': (png(None, header=late), '2000000 pixels'),
                 'missing rows': (png((128, 128), b'\0' * 9), 'not a readable'),
                 'late empty profile': (good[:-12] + chunk(b'iCCP', b'') + good[-12:], 'not a readable'),
                 'late palette header': (late_palette, 'not a readable')}
        path = self.root / 'bad.png'
        for name, (data, message) in cases.items():
            path.write_bytes(data)
            with self.subTest(name, input='drawing'):
                error = self.refused(source=path)
                self.assertTrue(error.startswith('the drawing '), error)
                self.assertIn(message, error)
            with self.subTest(name, input='glow mask'):
                error = self.refused('--glow-mask', str(path))
                self.assertTrue(error.startswith('the glow mask '), error)
                self.assertIn(message, error)
        with mock.patch.object(vfx2d_compositor, 'MAX_SOURCE_BYTES', 10):
            self.assertIn('exceeds 10 bytes', self.refused())

    def test_never_waits_for_a_pipe_or_reads_a_folder(self):
        sources = [self.root, self.root / 'missing.png']
        if hasattr(os, 'mkfifo'):
            os.mkfifo(self.root / 'pipe')
            sources.append(self.root / 'pipe')
        for source in sources:
            self.assertEqual(self.refused(source=source), 'the drawing is not a regular file')
            self.assertEqual(self.refused('--glow-mask', str(source)), 'the glow mask is not a regular file')

    def run_without(self, *packages):
        code = ('import sys\n'
                'for name in sys.argv.pop(1).split(","): sys.modules[name] = None\n'
                'sys.path.insert(0, sys.argv.pop(1))\n'
                'from vfx2d_compositor import main\n'
                'raise SystemExit(main())')
        return subprocess.run([sys.executable, '-c', code, ','.join(packages), str(ROOT / 'scripts'), '--input', str(self.sprite),
                               '--rim-azimuth', '45', '--glow-mask', str(self.mask), '--output', str(self.root / 'plain')],
                              capture_output=True, text=True, timeout=60)

    def test_runs_without_optional_packages(self):
        result = self.run_without('numpy', 'scipy', 'cv2', 'jsonschema')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_says_so_when_pillow_is_missing(self):
        result = self.run_without('PIL')
        self.assertEqual((result.returncode, result.stdout), (1, ''))
        self.assertIn('Pillow', json.loads(result.stderr)['error'])
        self.assertFalse((self.root / 'plain').exists())
        with mock.patch.object(vfx2d_compositor, 'Image', None), self.assertRaisesRegex(ValueError, 'Pillow'):
            composite(None, rim={})


if __name__ == '__main__':
    unittest.main()
