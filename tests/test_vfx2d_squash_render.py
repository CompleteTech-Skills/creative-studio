"""Squash and stretch: area, ground contact, lean, lattice bends, edges and hostile input."""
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

from PIL import Image, ImageChops, ImageDraw, ImageFilter

import vfx2d_squash
from vfx2d_squash import load_lattice, main, squash_with_summary

RED, BLUE = (200, 60, 40), (40, 80, 200)
STILL = [[(0, 0)] * 3] * 3


def drawing(kind, box, *, color=RED, size=(128, 128), scale=4, opacity=255):
    """Antialiased by default; scale=1 gives hard pixel-art edges."""
    mask = Image.new('L', (size[0] * scale, size[1] * scale))
    left, top, right, bottom = (round(value * scale) for value in box)
    getattr(ImageDraw.Draw(mask), kind)((left, top, right - 1, bottom - 1), fill=opacity)
    result = Image.new('RGBA', size)
    mask = mask.reduce(scale)
    result.paste((*color, 255), (0, 0), mask.point([0] + [255] * 255))
    result.putalpha(mask)
    return result


def pet(row=0, column=0):
    with Image.open(ROOT / 'assets/pet/spritesheet.webp') as sheet:
        return sheet.convert('RGBA').crop((column * 192, row * 208, column * 192 + 192, row * 208 + 208))


def area(image):
    return sum(image.getchannel('A').tobytes()) / 255


def bounds(image, threshold=128):
    return image.getchannel('A').point([255 * (value >= threshold) for value in range(256)]).getbbox()


def centroid(image):
    alpha = image.getchannel('A').tobytes()
    return tuple(math.fsum((at % image.width if axis == 0 else at // image.width) * value + value / 2
                           for at, value in enumerate(alpha)) / sum(alpha) for axis in (0, 1))


def curl(box, degrees, points=13):
    """Offsets that roll a flat bar into part of a ring."""
    (left, top, right, bottom), turn = box, math.radians(degrees)
    rows = []
    for y in (top, bottom):
        row = []
        for index in range(points):
            share = index / (points - 1)
            radius = (right - left) / turn + y - (top + bottom) / 2
            row.append(((left + right) / 2 + radius * math.sin(turn * share) - (left + (right - left) * share),
                        bottom + radius * math.cos(turn * share) - y))
        rows.append(row)
    return rows


def chunk(name, data):
    return struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name + data))


def png(size, rows=b'', header=None):
    header = chunk(b'IHDR', struct.pack('>2I5B', *size, 8, 6, 0, 0, 0)) if header is None else header
    return b'\x89PNG\r\n\x1a\n' + header + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b'')


class RenderTests(unittest.TestCase):
    def test_explicit_pivot_keeps_both_shear_conventions(self):
        image = drawing('rectangle', (18, 10, 22, 30), size=(40, 40), scale=1)
        options = dict(shear_x=.5, pivot_xy=(20, 30))
        clipped = vfx2d_squash.squash(image, .5, **options)
        rendered, summary = squash_with_summary(image, .5, **options)
        # At y=20.5 the original point was 19 pixels above the pivot.
        # The affine API leans left by 9.5, the command right by 4.75.
        self.assertGreater(clipped.getpixel((10, 20))[3], 128)
        self.assertEqual(clipped.getpixel((25, 20))[3], 0)
        self.assertEqual(rendered.getpixel((10, 20))[3], 0)
        self.assertEqual(rendered.getpixel((25, 20))[3], 255)
        self.assertEqual(summary['baseline_y'], [30, 30])

    def test_only_affine_api_clips_at_canvas_edges(self):
        image = Image.new('RGBA', (20, 20), 'white')
        self.assertEqual(vfx2d_squash.squash(image, .5, pivot_xy=(10, 20)).size, image.size)
        with self.assertRaisesRegex(ValueError, 'padding of 10'):
            squash_with_summary(image, .5, pivot_xy=(10, 20))

    def test_a_factor_of_four_fifths_keeps_the_area_and_the_feet(self):
        ball, block = (34, 40, 94, 100), (40, 30, 88, 100)
        for name, image in (('ball', drawing('ellipse', ball)), ('block', drawing('rectangle', block)),
                            ('pixel ball', drawing('ellipse', ball, scale=1)),
                            ('pixel block', drawing('rectangle', block, scale=1)), ('pet', pet())):
            with self.subTest(name):
                result, summary = squash_with_summary(image, .8, padding=20)
                old, new = bounds(image), bounds(result)
                self.assertAlmostEqual(new[3] - new[1], .8 * (old[3] - old[1]), delta=1)
                self.assertAlmostEqual(new[2] - new[0], 1.25 * (old[2] - old[0]), delta=1)
                self.assertEqual(bounds(result, 16)[3] - 20, bounds(image, 16)[3])
                self.assertAlmostEqual(area(result) / area(image), 1, delta=.02)
                self.assertEqual(summary['baseline_y'][0], summary['baseline_y'][1])
                self.assertEqual((summary['width_factor'], summary['warnings']), (1.25, []))
                self.assertEqual(summary['area_px'], [round(area(image), 3), round(area(result), 3)])

    def test_every_factor_keeps_the_area_and_the_ground(self):
        image = drawing('ellipse', (30.5, 20.25, 97.75, 99.5))
        for factor in (.25, .5, .9, 1.1, 1.37, 2, 4):
            result, summary = squash_with_summary(image, factor, padding=250)
            self.assertAlmostEqual(area(result) / area(image), 1, delta=.01)
            # Even the faintest edge pixel of the lowest row stays in its row.
            self.assertEqual(result.getchannel('A').getbbox()[3] - 250, image.getchannel('A').getbbox()[3])
            self.assertEqual(summary['warnings'], [])

    def test_a_faint_trace_below_the_feet_is_not_the_ground(self):
        image = drawing('rectangle', (40, 40, 80, 90))
        image.paste((*RED, 15), (50, 110, 60, 111))
        self.assertEqual(squash_with_summary(image, .8)[1]['pivot_xy'][1], 90)
        image.paste((*RED, 16), (50, 110, 60, 111))
        self.assertEqual(squash_with_summary(image, .8)[1]['pivot_xy'][1], 111)

    def test_a_factor_of_one_changes_nothing(self):
        for image in (pet(), drawing('ellipse', (20, 20, 100, 90), scale=1)):
            result, _ = squash_with_summary(image)
            self.assertEqual(result.getchannel('A').tobytes(), image.getchannel('A').tobytes())
            solid = image.getchannel('A').point([0] * 255 + [255])
            difference = ImageChops.difference(result.convert('RGB'), image.convert('RGB'))
            self.assertIsNone(Image.composite(difference, Image.new('RGB', image.size), solid).getbbox())

    def test_a_lean_moves_the_top_and_not_the_feet(self):
        image = drawing('rectangle', (50, 28, 70, 108))
        for factor in (1, .5):
            for shear in (.25, -.25):
                result, _ = squash_with_summary(image, factor, shear_x=shear, padding=40)
                top = 108 - 80 * factor
                self.assertEqual(result.getchannel('A').getbbox()[1::2], (40 + top, 148))
                for y in (round(top) + 2, 107):
                    row = bounds(result.crop((0, 40 + y, result.width, 41 + y)))
                    self.assertAlmostEqual((row[0] + row[2]) / 2 - 40, 60 + shear * (107.5 - y), delta=.6)
                self.assertAlmostEqual(area(result), 1600, delta=32)

    def test_a_lean_just_either_side_of_a_pixel_center(self):
        image = drawing('rectangle', (0, 0, 40, 40), size=(80, 40), scale=1)
        for lattice in (None, STILL):
            for shear, left in ((.9999999, 39), (1.0000001, 40)):
                with self.subTest(shear=shear, lattice=lattice):
                    result, _ = squash_with_summary(image, shear_x=shear, lattice=lattice)
                    self.assertEqual(result.crop((0, 0, 80, 1)).getbbox(), (left, 0, left + 40, 1))

    def test_pixel_centers_on_shared_edges_belong_to_one_source_pixel(self):
        image = drawing('rectangle', (20, 20, 100, 100), scale=1)
        image.paste((*BLUE, 255), (60, 20, 61, 100))
        for lattice in (None, STILL):
            for shear in (1 / 3, -1 / 3, .2, -.2):
                with self.subTest(lattice=lattice, shear=shear):
                    result, _ = squash_with_summary(image, shear_x=shear, lattice=lattice, padding=20)
                    for y in range(80):
                        # At an exact tie, pixel x covers [x, x + 1).
                        shift = math.ceil(round(shear * (79.5 - y) - .5, 10))
                        row = result.crop((0, y + 40, result.width, y + 41))
                        self.assertEqual(row.getbbox(), (40 + shift, 0, 120 + shift, 1), y)
                        self.assertEqual(row.getpixel((80 + shift, 0)), (*BLUE, 255), y)
                        self.assertEqual(row.getchannel('A').histogram()[255], 80, y)

    def test_the_pivot_stays_put(self):
        image = drawing('rectangle', (40, 40, 80, 80))
        for pivot, expected in (((40, 40), (40, 40, 90, 72)), ((80, 80), (30, 48, 80, 80)), ((60, 60), (35, 44, 85, 76)),
                                (None, (35, 48, 85, 80))):
            result, summary = squash_with_summary(image, .8, pivot_xy=pivot)
            self.assertEqual(bounds(result), expected)
            self.assertEqual(summary['pivot_xy'], list(pivot or (60, 80)))
        _, summary = squash_with_summary(image, .8, pivot_xy=(60, 60))
        self.assertEqual((summary['baseline_y'], summary['warnings']), ([80, 76], []))

    def test_the_default_pivot_sits_under_the_mass(self):
        image = drawing('rectangle', (20, 40, 60, 100))
        image.paste((*RED, 255), (60, 60, 100, 65))    # a thin arm
        self.assertAlmostEqual(squash_with_summary(image, .9)[1]['pivot_xy'][0], (2400 * 40 + 200 * 80) / 2600)

    def test_half_transparent_drawings_keep_their_opacity(self):
        image = drawing('rectangle', (40, 40, 80, 80), opacity=128)
        result, _ = squash_with_summary(image, .8)
        self.assertEqual(result.getchannel('A').getextrema()[1], 128)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(result.getpixel((60, 60)), image.getpixel((60, 60)))), 1)
        self.assertAlmostEqual(area(result), area(image), delta=.02 * area(image))

    def test_edges_gain_no_fringe_and_clear_pixels_hide_no_color(self):
        image = drawing('ellipse', (30, 30, 90, 90))
        image.paste((0, 255, 0, 0), (0, 0, 20, 20))    # hidden color outside the drawing
        for lattice in (None, STILL):
            data = squash_with_summary(image, .83, shear_x=.1, lattice=lattice)[0].tobytes()
            for at in range(0, len(data), 4):
                if data[at + 3] == 0:
                    self.assertEqual(data[at:at + 4], bytes(4))
                elif data[at + 3] >= 64:
                    self.assertLessEqual(max(abs(a - b) for a, b in zip(data[at:at + 3], RED)), 3)

    def test_pixel_art_stays_hard_edged_and_gains_no_colors(self):
        image = drawing('ellipse', (20, 20, 100, 100), scale=1)
        image.paste((*BLUE, 255), (40, 40, 60, 60))
        for options in ({'squash_factor': .8}, {'squash_factor': 1.3, 'shear_x': .2},
                        {'squash_factor': .9, 'lattice': [[(6, 0), (6, 0)], [(-5, 2), (-5, 2)], [(0, 0), (0, 0)]]}):
            result, summary = squash_with_summary(image, padding=30, **options)
            self.assertEqual(summary['edges'], 'hard')
            self.assertEqual({color for _, color in result.getcolors()}, {(0, 0, 0, 0), (*RED, 255), (*BLUE, 255)})
        image.putpixel((0, 0), (*RED, 1))
        self.assertEqual(squash_with_summary(image)[1]['edges'], 'antialiased')

    def test_reports_pixel_art_that_the_pixel_grid_distorts(self):
        line = drawing('rectangle', (20, 60, 100, 63), scale=1)
        for factor, change in ((.8, 'area changed by -'), (.9, 'area changed by +')):    # 2.4 and 2.7 rows
            self.assertIn(change, squash_with_summary(line, factor)[1]['warnings'][0])
        tip = drawing('rectangle', (40, 40, 80, 80), scale=1)
        tip.paste((*RED, 255), (50, 80, 51, 82))
        moved = [squash_with_summary(tip, factor, padding=100)[1] for factor in (2, 2.5, 3, 3.5, 4)]
        moved = [summary for summary in moved if summary['baseline_y'][1] != 82]
        self.assertTrue(moved)
        self.assertTrue(all('lowest row' in summary['warnings'][-1] for summary in moved))

    def test_a_result_that_would_be_cut_names_the_padding_it_needs(self):
        image = drawing('rectangle', (4, 40, 124, 100))
        with self.assertRaisesRegex(ValueError, 'needs a padding of 11$'):
            squash_with_summary(image, .8)
        with self.assertRaisesRegex(ValueError, 'needs a padding of 11$'):
            squash_with_summary(image, .8, padding=10)
        result, _ = squash_with_summary(image, .8, padding=11)
        self.assertEqual((result.size, bounds(result)), ((150, 150), (0, 63, 150, 111)))
        # Each side counts: left, right, top and bottom.
        for factor, pivot, needed in ((.5, (124, 100), 116), (.5, (4, 100), 116), (2, (64, 100), 20), (2, (64, 40), 32)):
            with self.assertRaisesRegex(ValueError, f'needs a padding of {needed}$'):
                squash_with_summary(image, factor, pivot_xy=pivot)


class LatticeTests(unittest.TestCase):
    def test_a_lattice_that_does_not_move_changes_nothing(self):
        image = pet()
        for factor in (1, .8, 1.37):
            plain, bent = (squash_with_summary(image, factor, shear_x=.2, lattice=lattice, padding=80)[0] for lattice in (None, STILL))
            self.assertLess(ImageChops.difference(plain, bent).getchannel('A').getextrema()[1], 32)
            self.assertAlmostEqual(area(bent) / area(plain), 1, delta=.002)

    def test_moving_every_point_alike_moves_the_picture(self):
        image = pet()
        result, summary = squash_with_summary(image, lattice=[[(7, -5)] * 4] * 3, padding=8)
        self.assertEqual(result.getchannel('A').tobytes(), squash_with_summary(ImageChops.offset(image, 7, -5), padding=8)[0]
                         .getchannel('A').tobytes())
        self.assertAlmostEqual(summary['width_factor'], 1)
        self.assertEqual(summary['baseline_y'], [202, 197])
        self.assertIn('lowest row', summary['warnings'][0])

    def test_the_curve_passes_through_every_point_smoothly(self):
        values = [3, -2, 7, 7, 1]

        def at(place):
            return math.fsum(weight * value for weight, value in zip(vfx2d_squash._spline(5, place), values))
        for index, value in enumerate(values):
            self.assertAlmostEqual(at(index / 4), value)
        for knot in (.25, .5, .75):
            before, after = (at(knot) - at(knot - 1e-6)) / 1e-6, (at(knot + 1e-6) - at(knot)) / 1e-6
            self.assertAlmostEqual(before, after, delta=1e-3)
        for count in (2, 3, 5, 16):
            for place in (0, .1, .5, .77, 1):
                weights = vfx2d_squash._spline(count, place)
                self.assertAlmostEqual(math.fsum(weights), 1)
                # Points in a straight line give a straight line.
                self.assertAlmostEqual(math.fsum(w * i for i, w in enumerate(weights)), place * (count - 1))

    def test_a_point_lands_where_it_is_sent(self):
        for scale in (4, 1):
            image = drawing('rectangle', (20, 20, 108, 108), scale=scale)
            image.paste((*BLUE, 255), (62, 62, 66, 66))    # on the center point
            lattice = [[(0, 0)] * 3, [(0, 0), (0, -12), (0, 0)], [(0, 0)] * 3]
            result, summary = squash_with_summary(image, lattice=lattice)
            mark = Image.new('RGBA', result.size)
            blue = result.getchannel('B').point([255 * (value > 150) for value in range(256)])
            mark.paste(result, (0, 0), blue)
            self.assertAlmostEqual(centroid(mark)[0], 64, delta=.6)
            self.assertAlmostEqual(centroid(mark)[1], 52, delta=.6)
            self.assertEqual(summary['warnings'], [])

    def test_a_point_between_pixel_boundaries_lands_where_it_is_sent(self):
        lattice = [[(0, 0), (0, -70), (0, 0)]] * 2
        for opacity in (255, 254):
            image = drawing('rectangle', (60, 90, 65, 110), opacity=opacity)
            with self.subTest(opacity=opacity):
                result, _ = squash_with_summary(image, lattice=lattice)
                self.assertAlmostEqual(bounds(result, 1)[1], 20, delta=2)
                transposed = image.transpose(Image.Transpose.TRANSPOSE)
                result, _ = squash_with_summary(transposed, lattice=[[(0, 0)] * 2, [(-70, 0)] * 2, [(0, 0)] * 2])
                self.assertAlmostEqual(bounds(result, 1)[0], 20, delta=2)

    def test_fractional_cell_edges_do_not_drop_samples_on_the_seam(self):
        image = drawing('rectangle', (4, 4, 95, 82), scale=1)
        image.paste((*BLUE, 255), (49, 4, 50, 82))  # its center lies on a shared mesh edge
        lattice = [[(0, 0)] * 5] * 6
        result, _ = squash_with_summary(image, lattice=lattice)
        self.assertEqual(result.tobytes(), image.tobytes())

    def test_the_first_row_is_the_top_and_the_first_point_is_on_the_left(self):
        image = drawing('rectangle', (40, 40, 80, 80))
        result, _ = squash_with_summary(image, lattice=[[(-10, 0), (0, 0)], [(0, 0), (0, 0)]], pivot_xy=(80, 80))
        self.assertLess(bounds(result.crop((0, 41, 128, 42)))[0], 38)
        self.assertGreater(bounds(result.crop((0, 78, 128, 79)))[0], 40)

    def test_the_outer_points_sit_on_the_bounds_of_the_drawing(self):
        result, _ = squash_with_summary(drawing('rectangle', (40, 40, 80, 80)), lattice=[[(0, 0), (0, -12)]] * 2)
        self.assertEqual(bounds(result), (40, 28, 80, 80))

    def test_each_piece_stays_within_its_own_outline(self):
        wavy = [[(12 * math.sin(2 * row + column), 9 * math.cos(row - 2 * column)) for column in range(4)] for row in range(4)]
        coarse = squash_with_summary(pet(), lattice=wavy, padding=40)[0]
        with mock.patch.object(vfx2d_squash, '_BENT_PATCH', 2):
            fine = squash_with_summary(pet(), lattice=wavy, padding=40)[0]
        difference = ImageChops.difference(coarse.getchannel('A'), fine.getchannel('A'))
        self.assertLess(difference.getextrema()[1], 90)

    def test_lattice_mesh_has_a_cell_budget_for_any_aspect_ratio(self):
        class MeshChecked(Exception):
            pass

        lattice = [[(0, 0)] * 16] * 16
        for width, height in ((100, 19000), (19000, 100), (1, 19000), (19000, 1), (1400, 1400), (100, 180)):
            def check_mesh(xs, ys, offsets):
                self.assertEqual((xs[0], xs[-1], ys[0], ys[-1]), (0, width, 0, height))
                self.assertLessEqual((len(xs) - 1) * (len(ys) - 1), 32_768)
                for lines, length in ((xs, width), (ys, height)):
                    self.assertTrue(all(length * i / 15 in lines for i in range(16)))
                    if length <= 180:
                        self.assertLessEqual(max(b - a for a, b in zip(lines, lines[1:])), max(1, length // 60))
                raise MeshChecked

            image = Image.new('RGBA', (width, height), (*RED, 255))
            with self.subTest(size=image.size), mock.patch.object(vfx2d_squash, '_bend', side_effect=check_mesh):
                with self.assertRaises(MeshChecked):
                    squash_with_summary(image, lattice=lattice, pivot_xy=(0, 0))

    def test_a_curled_tip_cannot_erase_or_thin_the_body(self):
        box = (100, 180, 300, 200)
        lattice = curl(box, 385)
        for scale, tip_alpha in ((1, 255), (4, 255), (4, 128)):
            body = drawing('rectangle', (100, 180, 284, 200), size=(400, 400), scale=scale)
            edge = .25 if scale > 1 else 0
            tip = drawing('rectangle', (284, 187 + edge, 300, 193 + edge),
                          size=body.size, scale=scale, color=BLUE, opacity=tip_alpha)
            body.alpha_composite(tip)
            for vertical in (False, True):
                with self.subTest(scale=scale, tip_alpha=tip_alpha, vertical=vertical):
                    image = body.transpose(Image.Transpose.TRANSPOSE) if vertical else body
                    offsets = list(zip(*[[(dy, dx) for dx, dy in row] for row in lattice])) if vertical else lattice
                    result, summary = squash_with_summary(image, lattice=offsets)
                    radius = 200 / math.radians(385)
                    pivot_x = summary['pivot_xy'][0]
                    width_factor = summary['width_factor']
                    for degrees in (7, 12, 17):
                        for radial_offset in (-5, 0, 5):
                            angle = math.radians(degrees)
                            x = 200 + (radius + radial_offset) * math.sin(angle)
                            y = 200 + (radius + radial_offset) * math.cos(angle)
                            if vertical:
                                x, y = y, x
                            pixel = (math.floor(pivot_x + (x - pivot_x) * width_factor), math.floor(y))
                            color = BLUE if radial_offset == 0 and tip_alpha == 255 else RED
                            self.assertEqual(result.getpixel(pixel), (*color, 255), (degrees, radial_offset))

    def test_bent_triangles_do_not_sample_across_the_diagonal(self):
        image = drawing('rectangle', (0, 0, 40, 40), size=(80, 40), scale=1)
        image.paste((*BLUE, 255), (2, 0, 3, 8))
        lattice = [[(0, 0), (0, 0)], [(0, 0), (200, 0)]]
        result, summary = squash_with_summary(image, lattice=lattice, pivot_xy=(0, 0))
        self.assertAlmostEqual(summary['width_factor'], 2 / 7)
        # Undo width correction at the first sample in row 5. (1.75, 5.5)
        # lies inside the unchanged top-left triangle (x + y < 8).
        # Extending the other triangle here would sample x = 2.125 instead.
        self.assertEqual(result.getpixel((0, 5)), (*RED, 255))
        self.assertEqual(result.getpixel((1, 7)), (*BLUE, 255))

    def test_a_bent_pixel_block_has_no_pinhole_or_area_growth(self):
        image = drawing('rectangle', (20, 20, 39, 44), size=(100, 100), scale=1)
        lattice = [
            [(4, 3), (4, -2), (0, -3), (-1, -3)],
            [(2, 1), (-1, 2), (2, -2), (4, -3)],
            [(1, -1), (4, -3), (0, -2), (2, 2)],
            [(-1, -4), (1, 4), (3, 4), (2, 1)],
        ]
        result, _ = squash_with_summary(image, lattice=lattice)
        self.assertEqual(result.crop((28, 32, 31, 35)).getchannel('A').getextrema(), (255, 255))
        self.assertAlmostEqual(area(result) / area(image), 1, delta=.02)

    def test_a_bend_keeps_the_area_and_the_ground(self):
        image = pet()
        bulge = [[(0, 0)] * 3, [(-15, 0), (0, 0), (15, 0)], [(0, 0)] * 3]
        for factor in (1, .8, 1.2):
            result, summary = squash_with_summary(image, factor, lattice=bulge, padding=60)
            self.assertAlmostEqual(area(result) / area(image), 1, delta=.005)
            self.assertLess(summary['width_factor'], .95 / factor)
            self.assertEqual((summary['baseline_y'], summary['warnings']), ([202, 202], []))

    def test_area_correction_weights_uneven_ink_inside_each_cell(self):
        image = drawing('rectangle', (40, 40, 80, 42), size=(400, 400))
        image.putpixel((40, 79), (*RED, 1))  # extends the lattice without adding significant area
        lattice = [[(0, 0), (0, 0)], [(0, 0), (200, 0)]]
        for transpose in (False, True):
            with self.subTest(transpose=transpose):
                source = image.transpose(Image.Transpose.TRANSPOSE) if transpose else image
                offsets = [[(0, 0), (0, 0)], [(0, 0), (0, 200)]] if transpose else lattice
                result, summary = squash_with_summary(source, lattice=offsets)
                self.assertAlmostEqual(summary['width_factor'], 1 / 1.125, delta=.001)
                self.assertAlmostEqual(area(result) / area(source), 1, delta=.02)

    def test_triangle_ink_splits_pixels_touched_by_fractional_edges(self):
        alpha = Image.new('L', (3, 3))
        alpha.putpixel((0, 0), 200)  # one quarter inside the first triangle
        alpha.putpixel((1, 1), 80)   # half inside each triangle
        alpha.putpixel((2, 2), 120)  # one quarter inside the second triangle
        self.assertEqual(vfx2d_squash._triangle_ink(alpha, (.5, .5, 2.5, 2.5)), (90, 70))

    def test_a_zero_bottom_row_anchors_a_faint_shadow_below_the_ground(self):
        image = drawing('rectangle', (40, 40, 80, 80))
        image.putpixel((50, 100), (*RED, 15))
        lattice = [[(0, -10)] * 2, [(0, 0)] * 2]
        result, summary = squash_with_summary(image, lattice=lattice)
        self.assertEqual(bounds(result, 1)[3], 101)
        self.assertEqual(summary['baseline_y'], [80, 77])
        self.assertTrue(any('lowest row' in warning for warning in summary['warnings']))

    def test_no_seam_shows_between_the_pieces(self):
        image = drawing('rectangle', (14, 14, 114, 114))
        wavy = [[(8 * math.sin(2 * row + column), 6 * math.cos(row - 2 * column)) for column in range(5)] for row in range(5)]
        for lattice in (None, wavy):
            alpha = squash_with_summary(image, 1.37, shear_x=.3, lattice=lattice, padding=90)[0].getchannel('A')
            inner = alpha.point([0] + [255] * 255).filter(ImageFilter.MinFilter(5))
            self.assertGreater(inner.histogram()[255], 6000)
            self.assertEqual(Image.composite(alpha, Image.new('L', alpha.size, 255), inner).getextrema()[0], 255)

    def test_refuses_a_fold_and_reports_a_drawing_that_covers_itself(self):
        box = (100.5, 180.5, 299.5, 199.5)
        bar = drawing('rectangle', box, size=(400, 400))
        ring, summary = squash_with_summary(bar, lattice=curl(box, 300))
        self.assertAlmostEqual(area(ring) / area(bar), 1, delta=.01)
        self.assertNotIn('area', ' '.join(summary['warnings']))
        _, summary = squash_with_summary(bar, lattice=curl(box, 400))
        self.assertIn('cover itself', summary['warnings'][0])
        for lattice in ([[(110, 0), (-110, 0)], [(0, 0), (0, 0)]], [[(200, 0), (-200, 0)]] * 2, [[(0, 20), (0, 20)], [(0, 0), (0, 0)]]):
            with self.assertRaisesRegex(ValueError, 'folds'):
                squash_with_summary(bar, lattice=lattice)

    def test_tiny_drawings_can_be_bent(self):
        for size in (1, 2, 5):
            image = drawing('rectangle', (30, 30, 30 + size, 30 + size), scale=1)
            result, _ = squash_with_summary(image, lattice=[[(3, 0)] * 16] * 16)
            self.assertEqual(bounds(result), (33, 30, 33 + size, 30 + size))


class InputTests(unittest.TestCase):
    def test_rejects_bad_arguments(self):
        image, nan, inf = drawing('rectangle', (40, 40, 80, 80)), math.nan, math.inf
        point = [0, 0]
        cases = [('squash_factor', {'squash_factor': value}) for value in (0, -1, .2499, 4.01, nan, inf, True, None, '1', 10 ** 400)]
        cases += [('shear_x', {'shear_x': value}) for value in (2.01, -2.01, nan, False, '0')]
        cases += [('padding', {'padding': value}) for value in (-1, 1025, 1., True, None)]
        cases += [('pivot', {'pivot_xy': value}) for value in (5, 'ab', (1,), (1, 2, 3), (-1, 0), (0, 129), (nan, 0), (0, True))]
        cases += [('lattice', {'lattice': value}) for value in (
            5, 'ab', {}, [], [[point, point]], [[point], [point]], [[point] * 2, [point] * 3], [[point] * 17] * 2,
            [[point] * 2] * 17, [[point, 5]] * 2, [[point, [0]]] * 2, [[point, [0, 0, 0]]] * 2, [[point, [0, nan]]] * 2,
            [[point, [0, inf]]] * 2, [[point, [0, 1e5]]] * 2, [[point, [0, '1']]] * 2, [[point, [0, True]]] * 2)]
        for label, options in cases:
            with self.subTest(options), self.assertRaisesRegex(ValueError, label):
                squash_with_summary(image, **options)

    def test_rejects_drawings_with_nothing_to_squash(self):
        for alpha in (0, 15):
            with self.assertRaisesRegex(ValueError, 'nothing to squash'):
                squash_with_summary(Image.new('RGBA', (32, 32), (*RED, alpha)), .8)
        speck = Image.new('RGBA', (32, 32))
        speck.putpixel((8, 8), (*RED, 255))
        speck.putpixel((23, 8), (*RED, 255))
        for factor in (.25, .5, 1, 2, 3, 4):
            with contextlib.suppress(ValueError):
                self.assertGreater(squash_with_summary(speck, factor, padding=40)[1]['area_px'][1], 0)

    def test_identity_at_the_pixel_limit(self):
        image = Image.new('RGBA', (1000, 2000), (*RED, 255))
        result, summary = squash_with_summary(image, 1)
        self.assertEqual(result.tobytes(), image.tobytes())
        self.assertEqual(summary['warnings'], [])

    def test_area_correction_at_the_pixel_limit(self):
        image = Image.new('RGBA', (1000, 2000), (*RED, 255))
        # Correcting the stretched width gives 1159 * (1000 / 1159), one ulp above 1000.
        lattice = [[(0, 0), (159, 0)]] * 2
        result, _ = squash_with_summary(image, 1, pivot_xy=(0, 0), lattice=lattice)
        self.assertEqual(result.tobytes(), image.tobytes())
        # At the default pivot, 500 - 594 * (1000 / 1188) lands just below zero.
        centered = [[(-94, 0), (94, 0)]] * 2
        result, _ = squash_with_summary(image, 1, lattice=centered)
        self.assertEqual(result.tobytes(), image.tobytes())
        # Even a small real shear pushes the lower right corner beyond the budget.
        with self.assertRaisesRegex(ValueError, 'cover more than'):
            squash_with_summary(image, 1, pivot_xy=(0, 0), lattice=lattice, shear_x=-1e-10)

    def test_bounds_snap_roundoff_on_all_sides(self):
        points = [(math.nextafter(-2., -math.inf), -math.ulp(1.)),
                  (math.nextafter(3., math.inf), math.nextafter(8., math.inf))]
        self.assertEqual(vfx2d_squash._bounds(points), (-2, 0, 3, 8))

    def test_sheared_l_at_the_pixel_limit(self):
        image = Image.new('RGBA', (1000, 2000))
        image.paste((*RED, 255), (0, 0, 40, 2000))
        image.paste((*RED, 255), (0, 1960, 990, 2000))
        result, summary = squash_with_summary(image, shear_x=.125)
        self.assertEqual(result.getbbox(), (0, 0, 995, 2000))
        self.assertEqual(summary['area_px'], [118000, 118000])
        with self.assertRaisesRegex(ValueError, 'cover more than'):
            squash_with_summary(image, shear_x=.5)

    def test_lattice_ignores_clear_cell_corners_at_the_limit(self):
        image = Image.new('RGBA', (64, 64))
        image.paste((*RED, 255), (0, 0, 4, 64))
        image.paste((*BLUE, 255), (0, 62, 62, 64))
        lattice = [[(32, 0), (32, 0)], [(0, 0), (0, 0)]]
        expected, _ = squash_with_summary(image, lattice=lattice)
        with mock.patch.object(vfx2d_squash, 'MAX_SOURCE_PIXELS', 64 * 64):
            result, _ = squash_with_summary(image, lattice=lattice)
        self.assertEqual(result.tobytes(), expected.tobytes())

    def test_bent_run_can_reach_furthest_at_the_cell_diagonal(self):
        alpha = Image.new('L', (8, 8))
        alpha.paste(255, (0, 4, 8, 5))
        grid = [[(0, 0), (8, 0)], [(0, 8), (-4, 14)]]
        points = vfx2d_squash._bent_corners(alpha, [0, 8], [0, 8], grid, [(0, 0)])
        # The top edge reaches x=4 at the diagonal, then bends back to x=2.
        self.assertEqual(vfx2d_squash._bounds(points), (0, 4, 4, 9))

    def test_rejects_oversized_work_before_doing_it(self):
        image = drawing('rectangle', (10, 10, 1100, 20), size=(1200, 40), scale=1)
        with mock.patch.object(vfx2d_squash, '_draw', side_effect=AssertionError('drawn')):
            with self.assertRaisesRegex(ValueError, 'canvas exceeds'):
                squash_with_summary(image, padding=1024)
            with self.assertRaisesRegex(ValueError, 'canvas exceeds'):
                squash_with_summary(Image.new('L', (2_000_001, 1)))
            with self.assertRaisesRegex(ValueError, 'cover more than'):
                squash_with_summary(image, lattice=[[(0, 0), (0, 9000)]] * 2)

    def test_does_not_change_the_image_it_is_given(self):
        image = pet()
        before = image.tobytes()
        squash_with_summary(image, .8, lattice=STILL)
        self.assertEqual(image.tobytes(), before)


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.sprite, self.lattice = self.root / 'idle.png', self.root / 'bend.json'
        drawing('ellipse', (34, 40, 94, 100)).save(self.sprite)
        self.lattice.write_text(json.dumps({'schema_version': 1, 'offsets': [[[5, 0], [5, 0]], [[0, 0], [0, 0]]]}))

    def run_command(self, *extra, source=None, output='out'):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(['--input', str(source or self.sprite), '--output', str(self.root / output), *extra])
        return code, out.getvalue(), err.getvalue()

    def assert_empty_wrapper(self, parent):
        wrappers = list(parent.glob('.vfx2d-*'))
        self.assertEqual(len(wrappers), 1)
        self.assertEqual(list(wrappers[0].iterdir()), [])

    def test_writes_the_sprite_and_its_record(self):
        before = self.sprite.read_bytes()
        code, out, err = self.run_command('--squash-factor', '0.8', '--shear-x', '-0.1', '--pivot', '64,99.5',
                                          '--lattice', str(self.lattice), '--padding', '4')
        self.assertEqual((code, err), (0, ''))
        record = json.loads((self.root / 'out/squash.json').read_bytes())
        self.assertEqual({'ok': True, **record}, json.loads(out))
        self.assertEqual({name: record[name] for name in ('schema_version', 'kind', 'squash_factor', 'shear_x', 'pivot_xy',
                                                          'padding', 'lattice', 'source_sha256')},
                         {'schema_version': 1, 'kind': 'vfx2d-squash', 'squash_factor': .8, 'shear_x': -.1,
                          'pivot_xy': [64, 99.5], 'padding': 4, 'lattice': [[[5, 0], [5, 0]], [[0, 0], [0, 0]]],
                          'source_sha256': hashlib.sha256(before).hexdigest()})
        data = (self.root / 'out/sprite.png').read_bytes()
        with Image.open(io.BytesIO(data)) as written, Image.open(self.sprite) as source:
            expected, _ = squash_with_summary(source, .8, shear_x=-.1, pivot_xy=(64, 99.5), lattice=load_lattice(self.lattice), padding=4)
            self.assertEqual(written.tobytes(), expected.tobytes())
            self.assertEqual(record['image'], {'path': 'sprite.png', 'size': [136, 136], 'sha256': hashlib.sha256(data).hexdigest(),
                                               'pixels_sha256': hashlib.sha256(expected.tobytes()).hexdigest()})
        self.assertEqual(sorted(path.name for path in (self.root / 'out').iterdir()), ['sprite.png', 'squash.json'])
        self.assertEqual(self.sprite.read_bytes(), before)
        self.assert_empty_wrapper(self.root)
        self.assertEqual(sorted(path.name for path in self.root.iterdir() if not path.name.startswith('.vfx2d-')),
                         ['bend.json', 'idle.png', 'out'])

    def test_both_calls_are_available_from_the_scripts_package(self):
        code = ("from scripts.vfx2d_squash import squash, write_squash\n"
                "from PIL import Image\n"
                "with Image.open('idle.png') as image:\n"
                "    squash(image, .8, pivot_xy=(64, 100)).getbbox()\n"
                "write_squash('idle.png', 'out', .8, pivot_xy=(64, 100))")
        result = subprocess.run([sys.executable, '-c', code], cwd=self.root,
                                env={**os.environ, 'PYTHONPATH': str(ROOT)},
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / 'out/squash.json').is_file())

    def test_the_same_input_gives_the_same_bytes(self):
        for name in ('one', 'two'):
            self.assertEqual(self.run_command('--squash-factor', '1.2', '--lattice', str(self.lattice), output=name)[0], 0)
        for name in ('sprite.png', 'squash.json'):
            self.assertEqual((self.root / 'one' / name).read_bytes(), (self.root / 'two' / name).read_bytes())

    def test_never_replaces_an_existing_output(self):
        (self.root / 'out').mkdir()
        (self.root / 'out/keep.txt').write_text('mine')
        code, _, err = self.run_command()
        self.assertEqual((code, json.loads(err)['ok']), (1, False))
        self.assertIn('choose a new folder', err)
        self.assertEqual([path.name for path in (self.root / 'out').iterdir()], ['keep.txt'])

    def test_output_traversal_requires_existing_directories(self):
        (self.root / 'existing').mkdir()
        prefixes = ['idle.png/..', 'missing/..', 'existing/../idle.png/..', 'idle.png/../existing/..']
        if os.name == 'posix':
            (self.root / 'invalid').symlink_to('idle.png/../existing')
            (self.root / 'dangling').symlink_to('missing/../existing')
            prefixes.extend(('invalid', 'dangling'))
        for index, prefix in enumerate(prefixes):
            with self.subTest(prefix=prefix):
                code, out, err = self.run_command(output=f'{prefix}/poses-{index}/crouch')
                self.assertEqual((code, out), (1, ''))
                self.assertFalse(json.loads(err)['ok'])
                for parent in (self.root, self.root / 'existing'):
                    self.assertFalse((parent / f'poses-{index}').exists())
                self.assertFalse((self.root / 'missing').exists())

    if os.name == 'posix':
        def test_output_alias_can_traverse_a_directory_and_add_children(self):
            (self.root / 'work/old').mkdir(parents=True)
            (self.root / 'alias').symlink_to('work/old')
            code, _, err = self.run_command(output='alias/../poses/new/crouch')
            self.assertEqual((code, err), (0, ''))
            self.assertTrue((self.root / 'work/poses/new/crouch/sprite.png').is_file())
            self.assertFalse((self.root / 'poses').exists())

        def test_output_alias_cannot_redirect_the_pin_after_validation(self):
            for name in ('original', 'other'):
                (self.root / name).mkdir()
            alias = self.root / 'alias'
            alias.symlink_to('original')
            realpath = os.path.realpath

            def redirect(path, *args, **kwargs):
                if Path(path) == alias:
                    alias.unlink()
                    alias.symlink_to('other')
                return realpath(path, *args, **kwargs)

            with mock.patch.object(os.path, 'realpath', redirect):
                code, out, err = self.run_command(output='alias/pose')
            self.assertEqual((code, out), (1, ''))
            self.assertFalse(json.loads(err)['ok'])
            self.assertEqual(list((self.root / 'other').iterdir()), [])

    def test_an_output_that_appears_during_the_run_is_kept(self):
        def racing(*arguments, **options):
            (self.root / 'out').mkdir()
            return squash_with_summary(*arguments, **options)
        with mock.patch.object(vfx2d_squash, 'squash_with_summary', racing):
            self.assertEqual(self.run_command()[0], 1)
        self.assertEqual(list((self.root / 'out').iterdir()), [])

    def test_output_ancestor_is_pinned_during_rendering(self):
        parent = self.root / 'parent'
        parent.mkdir()
        moved = self.root / 'moved'

        def render(*args, **options):
            if os.name == 'nt':
                with self.assertRaises(OSError):
                    parent.rename(moved)
            else:
                parent.rename(moved)
                parent.mkdir()
            return squash_with_summary(*args, **options)

        with mock.patch.object(vfx2d_squash, 'squash_with_summary', render):
            code, out, err = self.run_command(output='parent/poses/crouch')
        if os.name == 'nt':
            self.assertEqual((code, err), (0, ''))
            self.assertTrue((parent / 'poses/crouch/sprite.png').is_file())
        else:
            self.assertEqual((code, out), (1, ''))
            self.assertFalse(json.loads(err)['ok'])
            self.assertEqual(list(parent.iterdir()), [])
            self.assertEqual(list(moved.iterdir()), [])

    def test_publication_stays_with_the_pinned_parent_and_stage(self):
        for move_parent in (True, False):
            with self.subTest(move_parent=move_parent):
                parent = self.root / ('parent' if move_parent else 'wrapper')
                parent.mkdir()
                target = parent / 'out'
                moved = parent.with_suffix('.moved')
                real_open = io.open
                marker = None

                def replace_before_second_write(file, mode, *args, **kwargs):
                    nonlocal marker
                    if Path(file).name == 'squash.json' and mode in ('wb', 'xb'):
                        wrapper, = parent.glob('.vfx2d-*')
                        self.assertTrue((wrapper / 'payload/sprite.png').is_file())
                        original = parent if move_parent else wrapper
                        marker = wrapper / 'user-data'
                        if os.name == 'nt':
                            with self.assertRaises(OSError):
                                original.rename(moved)
                        else:
                            original.rename(moved)
                            wrapper.mkdir(parents=True)
                            marker.write_text('keep', encoding='utf-8')
                    return real_open(file, mode, *args, **kwargs)

                with mock.patch.object(io, 'open', side_effect=replace_before_second_write):
                    code, out, err = self.run_command(output=target)
                self.assertIsNotNone(marker)
                if os.name == 'nt':
                    self.assertFalse(moved.exists())
                    self.assert_empty_wrapper(parent)
                else:
                    self.assertEqual(marker.read_text(encoding='utf-8'), 'keep')
                    if move_parent:
                        self.assertFalse(target.exists())
                        target = moved / target.name
                        self.assert_empty_wrapper(moved)
                    else:
                        self.assertEqual(list(moved.iterdir()), [])
                self.assertEqual((code, err), (0, ''))
                record = json.loads((target / 'squash.json').read_bytes())
                self.assertEqual({'ok': True, **record}, json.loads(out))
                self.assertEqual(hashlib.sha256((target / 'sprite.png').read_bytes()).hexdigest(),
                                 record['image']['sha256'])

    def test_replaced_payload_cannot_be_published(self):
        real_open = io.open

        def replace_payload(file, mode, *args, **kwargs):
            if Path(file).name == 'squash.json' and mode in ('wb', 'xb'):
                wrapper, = self.root.glob('.vfx2d-*')
                payload = wrapper / 'payload'
                if os.name == 'nt':
                    with self.assertRaises(OSError):
                        payload.rename(wrapper / 'moved')
                else:
                    payload.rename(wrapper / 'moved')
                    payload.mkdir()
            return real_open(file, mode, *args, **kwargs)

        with mock.patch.object(io, 'open', side_effect=replace_payload):
            code, out, err = self.run_command()
        if os.name == 'nt':
            self.assertEqual((code, err), (0, ''))
            self.assertTrue((self.root / 'out/sprite.png').is_file())
        else:
            self.assertEqual((code, out), (1, ''))
            self.assertIn('directory changed', json.loads(err)['error'])
            self.assertFalse((self.root / 'out').exists())
        self.assert_empty_wrapper(self.root)

    def test_a_failed_write_leaves_no_partial_output(self):
        real_open = io.open

        def fail_second_write(file, mode, *args, **kwargs):
            if Path(file).name == 'squash.json' and mode in ('wb', 'xb'):
                raise OSError('disk full')
            return real_open(file, mode, *args, **kwargs)

        with mock.patch.object(io, 'open', side_effect=fail_second_write):
            code, out, err = self.run_command()
        self.assertEqual((code, out, json.loads(err)), (1, '', {'ok': False, 'error': 'disk full'}))
        self.assertIn('squash_factor', self.run_command('--squash-factor', 'nan')[2])
        self.assertIn('padding of', self.run_command('--squash-factor', '0.3')[2])
        self.assertFalse((self.root / 'out').exists())
        self.assert_empty_wrapper(self.root)

    def test_both_staged_files_are_verified_before_publication(self):
        real_open = io.open
        for name in ('sprite.png', 'squash.json'):
            with self.subTest(name=name):
                def corrupt_readback(file, mode, *args, **kwargs):
                    if Path(file).name == name and mode == 'rb':
                        return io.BytesIO(b'wrong bytes')
                    return real_open(file, mode, *args, **kwargs)

                target = self.root / name / 'out'
                with mock.patch.object(io, 'open', side_effect=corrupt_readback):
                    code, out, err = self.run_command(output=target)
                self.assertEqual((code, out), (1, ''))
                self.assertIn('differs', json.loads(err)['error'])
                self.assertFalse(target.exists())
                self.assert_empty_wrapper(target.parent)

    def test_usage_errors_exit_with_two(self):
        for extra in (('--pivot', '5'), ('--pivot=-1,5',), ('--pivot', 'nan,5'), ('--squash-factor', 'x'), ('--padding', '1.5')):
            with self.subTest(extra), self.assertRaises(SystemExit) as caught:
                self.run_command(*extra)
            self.assertEqual(caught.exception.code, 2)

    def test_pivots_fit_wide_and_tall_canvases(self):
        for size, pixel, pivot in (((120_000, 8), (100_000, 3), '100000,4'),
                                   ((1, 1_000_000), (0, 999_999), '0.5,1000000')):
            with self.subTest(size=size):
                image = Image.new('RGBA', size)
                image.putpixel(pixel, (*RED, 255))
                image.save(self.sprite)
                code, out, err = self.run_command('--pivot', pivot, output=f'out-{size[0]}')
                self.assertEqual((code, err), (0, ''))
                self.assertEqual(json.loads(out)['pivot_xy'], [float(value) for value in pivot.split(',')])
        code, _, err = self.run_command('--pivot', '0,1000001')
        self.assertEqual(code, 1)
        self.assertIn('pivot Y', json.loads(err)['error'])

    def test_rejects_hostile_drawings(self):
        good = self.sprite.read_bytes()
        animated, jpeg, gray = io.BytesIO(), io.BytesIO(), io.BytesIO()
        drawing('ellipse', (9, 9, 60, 60)).save(animated, 'WEBP', save_all=True, append_images=[drawing('ellipse', (20, 20, 60, 60))])
        Image.new('RGB', (8, 8)).save(jpeg, 'JPEG')
        Image.new('I;16', (8, 8), 16384).save(gray, 'PNG')
        late = b''.join(chunk(b'IHDR', struct.pack('>2I5B', *size, 8, 6, 0, 0, 0)) for size in ((8, 8), (1500, 1400)))
        rgb_header = chunk(b'IHDR', struct.pack('>2I5B', 1, 1, 8, 2, 0, 0, 0))
        palette_header = chunk(b'IHDR', struct.pack('>2I5B', 1, 1, 8, 3, 0, 0, 0))
        late_palette = png(None, bytes(4), rgb_header)[:-12] + palette_header + chunk(b'tRNS', b'') + chunk(b'IEND', b'')
        cases = {'empty': (b'', ''), 'text': (b'not an image', 'not a readable'), 'truncated': (good[:len(good) // 2], ''),
                 'jpeg': (jpeg.getvalue(), 'not a readable'), 'animated': (animated.getvalue(), 'single drawings'),
                 'gray': (gray.getvalue(), '16-bit'), 'huge': (png((2_000_001, 1)), '2000000 pixels'),
                 'bomb warning': (png((10_000, 10_000)), '2000000 pixels'),
                 'bomb error': (png((60_000, 60_000)), '2000000 pixels'),
                 'second header': (png(None, header=late), '2000000 pixels'),
                 'late palette header': (late_palette, ''),
                 'missing rows': (png((128, 128), b'\0' * 9), ''),
                 'invalid animation': (good[:33] + chunk(b'acTL', bytes(8)) + good[33:], 'Invalid APNG'),
                 'empty late color profile': (good[:-12] + chunk(b'iCCP', b'') + good[-12:], '')}
        path = self.root / 'bad.png'
        for index, (name, (data, message)) in enumerate(cases.items()):
            with self.subTest(name):
                path.write_bytes(data)
                code, out, err = self.run_command(source=path, output=f'out-{index}')
                self.assertEqual((code, out), (1, ''))
                error = json.loads(err)
                self.assertIs(error['ok'], False)
                self.assertTrue(error['error'].startswith('bad.png: '))
                self.assertIn(message, err)
                self.assertNotIn(str(self.root), err)
                self.assertFalse((self.root / f'out-{index}').exists())
        self.assertEqual(self.run_command(source=self.root / 'missing.png')[0], 1)
        with mock.patch.object(vfx2d_squash, 'MAX_SOURCE_BYTES', 10):
            self.assertIn('file exceeds 10 bytes', self.run_command()[2])

    def test_a_decoder_struct_error_is_json(self):
        with mock.patch.object(Image.Image, 'convert', side_effect=struct.error('invalid chunk')):
            code, out, err = self.run_command()
        self.assertEqual((code, out, json.loads(err)), (1, '', {'ok': False, 'error': 'idle.png: invalid chunk'}))
        self.assertFalse((self.root / 'out').exists())

    def test_rejects_hostile_lattice_files(self):
        still = [[[0, 0], [0, 0]]] * 2
        path = self.root / 'bad.json'
        cases = (b'', b'\xff\xfe', b'[' * 60_000, b'9' * 60_000, b'[]', b'{}', json.dumps({'schema_version': 1}).encode(),
                 *(json.dumps({'schema_version': version, 'offsets': still}).encode() for version in (0, 2, True, 1., '1', None)),
                 json.dumps({'schema_version': 1, 'offsets': still, 'other': 1}).encode(),
                 b'{"schema_version": 1, "offsets": null}',
                 b'{"schema_version": 2, "schema_version": 1, "offsets": [[[0,0],[0,0]],[[0,0],[0,0]]]}',
                 b'{"schema_version": 1, "offsets": null, "offsets": [[[0,0],[0,0]],[[0,0],[0,0]]]}',
                 b'{"schema_version": 1, "offsets": [[[NaN, 0], [0, 0]], [[0, 0], [0, 0]]]}',
                 b'{"schema_version": 1, "offsets": [[[1e999, 0], [0, 0]], [[0, 0], [0, 0]]]}', b' ' * 65_537)
        for index, data in enumerate(cases):
            with self.subTest(data[:70]):
                path.write_bytes(data)
                code, out, err = self.run_command('--lattice', str(path), output=f'out-{index}')
                self.assertEqual((code, out), (1, ''))
                self.assertFalse(json.loads(err)['ok'])
                self.assertNotIn(str(self.root), err)
                self.assertFalse((self.root / f'out-{index}').exists())

    def test_never_waits_for_a_pipe_or_reads_a_folder(self):
        sources = [self.root]
        if hasattr(os, 'mkfifo'):
            os.mkfifo(self.root / 'pipe')
            sources.append(self.root / 'pipe')
        for source in sources:
            self.assertIn('not a regular file', self.run_command(source=source)[2])
            self.assertIn('not a regular file', self.run_command('--lattice', str(source))[2])

    if hasattr(os, 'mkfifo'):
        def test_input_replaced_by_a_pipe_at_open(self):
            # The audit event precedes the actual open for both Path.open and os.open.
            # Isolate the hook and bound the wait if the open ever blocks again.
            code = """
import os, sys
from scripts.vfx2d_squash import main

target = sys.argv.pop(1)
def replace(event, args):
    if event == 'open' and args[0] == target and os.path.isfile(target):
        os.unlink(target)
        os.mkfifo(target)

sys.addaudithook(replace)
raise SystemExit(main())
"""
            for target, extra in ((self.lattice, ['--lattice', str(self.lattice)]), (self.sprite, [])):
                with self.subTest(target=target.name):
                    result = subprocess.run([sys.executable, '-c', code, str(target), '--input', str(self.sprite),
                                             '--output', str(self.root / 'out'), *extra], cwd=ROOT,
                                            capture_output=True, text=True, timeout=5)
                    self.assertTrue(target.is_fifo())
                    self.assertEqual((result.returncode, result.stdout), (1, ''))
                    self.assertEqual(json.loads(result.stderr), {'ok': False, 'error': f'{target.name}: not a regular file'})
                    self.assertFalse((self.root / 'out').exists())

    def test_runs_without_optional_packages(self):
        code = ('import sys\n'
                'for name in ("numpy", "scipy", "cv2", "jsonschema"): sys.modules[name] = None\n'
                'sys.path.insert(0, sys.argv.pop(1))\n'
                'from vfx2d_squash import main\n'
                'raise SystemExit(main())')
        result = subprocess.run([sys.executable, '-c', code, str(ROOT / 'scripts'), '--input', str(self.sprite),
                                 '--squash-factor', '0.8', '--output', str(self.root / 'plain')],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
