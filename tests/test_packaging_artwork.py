"""Sheet registration, folded reading direction and cut coverage on a real blank."""

from contextlib import chdir
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from packaging_artwork import compose_artwork, rotation_for_up
from packaging_dieline import build_fefco_0201_spec
from packaging_fold3d import evaluate_panels


CLEAR = (0, 0, 0, 0)
RED = (220, 10, 40, 255)
BLUE = (10, 30, 210, 255)
GOLD = (255, 190, 0, 255)
PAPER = (240, 242, 245, 255)
QUARTER = math.pi / 2


def blank(bleed_mm=0):
    # At one pixel per mm the walls span x = 8..40..60..92..112, y = 10..30.
    return build_fefco_0201_spec(
        .030, .018, .016, .002, slot_width_m=.006, glue_tab_width_m=.008,
        glue_tab_taper_m=.004, bleed_m=bleed_mm / 1000)


def letter_f():
    image = Image.new('RGBA', (5, 5), PAPER)
    for y, row in enumerate(('R###B', '#....', '###..', '#....', 'G....')):
        for x, mark in enumerate(row):
            if mark != '.':
                image.putpixel((x, y), {'R': RED, 'B': BLUE, 'G': GOLD, '#': (0, 0, 0, 255)}[mark])
    return image


def direction(a, b):
    return tuple(round((v - u) / math.dist(a, b), 9) for u, v in zip(a, b))


class ArtworkOrientationTests(unittest.TestCase):
    def test_explicit_clockwise_turns_and_reverse_registration(self):
        spec = blank()
        art = letter_f()
        for side in ('outside', 'inside'):
            for angle in (0, 90, 180, 270):
                with self.subTest(side=side, angle=angle):
                    panels = ('front', 'front_top_flap', 'back')
                    sheet = compose_artwork(spec, dict.fromkeys(panels, art), side=side,
                                            rotations=dict.fromkeys(panels, angle), pixels_per_m=1000)
                    self.assertEqual((sheet.mode, sheet.size), ('RGBA', (112, 40)))
                    for x, y, w, h in ((8, 10, 32, 20), (11, 0, 26, 10), (60, 10, 32, 20)):
                        for j in range(5):
                            for i in range(5):
                                u, v = i, j
                                for _ in range(angle // 90):
                                    u, v = 4 - v, u
                                if side == 'inside':
                                    u = 4 - u
                                p = x + int((u + .5) * w / 5), y + int((v + .5) * h / 5)
                                self.assertEqual(sheet.getpixel(p), art.getpixel((i, j)))
                    self.assertEqual(sheet.getpixel((41, 15)), CLEAR)

    def test_reference_example_keeps_outside_print_outward(self):
        path = Path(__file__).resolve().parents[1] / 'references' / 'packaging-slotted-box.md'
        example = path.read_text(encoding='utf-8').split('```python\n', 1)[1].split('```', 1)[0]
        scope = {}
        with TemporaryDirectory() as directory, chdir(directory):
            letter_f().save('front.png')
            letter_f().save('lid.png')
            exec(compile(example, str(path), 'exec'), scope)

        folded = evaluate_panels(scope['spec']['panel_tree'], scope['angles'], unit_scale=1)
        # The front faces +Y. The back must sit behind it and the lid fold toward it.
        self.assertEqual(direction(folded['front'][1], folded['back'][0]), (0, -1, 0))
        lid = folded['back_top_flap']
        self.assertEqual(direction(lid[3], lid[0]), (0, 1, 0))
        self.assertEqual(scope['turn'], 180)

    def test_folded_letter_reads_up_with_correct_handedness(self):
        spec = blank()
        walls = {'right': -QUARTER, 'back': -QUARTER}
        # Independently locate the printed F's three landmarks on the folded corners.
        cases = [
            ('front', {}, 'outside', (0, 0, -1), (1, 0, 0)),
            ('front_top_flap', {'front_top_flap': -QUARTER}, 'outside', (0, -1, 0), (1, 0, 0)),
            ('front_top_flap', {'front_top_flap': -math.pi}, 'inside', (0, 0, 1), (-1, 0, 0)),
            ('back', walls, 'outside', (0, 0, -1), (-1, 0, 0)),
            ('back', walls, 'inside', (0, 0, -1), (1, 0, 0)),
            ('back_top_flap', {**walls, 'back_top_flap': -QUARTER}, 'outside', (0, -1, 0), (1, 0, 0)),
            ('right_top_flap', {**walls, 'right_top_flap': -QUARTER}, 'outside', (0, 1, 0), (-1, 0, 0)),
            ('right_top_flap', {**walls, 'right_top_flap': -QUARTER}, 'inside', (0, 1, 0), (1, 0, 0)),
        ]
        for name, angles, side, up, right in cases:
            with self.subTest(name=name, angles=angles, side=side):
                rotation = rotation_for_up(spec, name, angles, up, side=side)
                sheet = compose_artwork(spec, {name: letter_f()}, pixels_per_m=1000,
                                        rotations={name: rotation}, side=side)
                folded = evaluate_panels(spec['panel_tree'], angles, unit_scale=1)[name]
                marks = {}
                for i, (x, y) in enumerate(spec['panels'][name]):
                    px = round(x * 1000) - (i in (1, 2))
                    py = round(y * 1000) - (i in (2, 3))
                    marks[sheet.getpixel((px, py))] = folded[i]
                self.assertEqual(direction(marks[GOLD], marks[RED]), up)
                self.assertEqual(direction(marks[RED], marks[BLUE]), right)

    def test_hinge_direction_controls_signed_fold(self):
        spec = blank()
        lid = 'front_top_flap'
        self.assertEqual(rotation_for_up(spec, lid, {lid: QUARTER}, (0, 1, 0)), 0)
        node = spec['panel_tree'][lid]
        node['hinge'] = node['hinge'][::-1]
        self.assertEqual(rotation_for_up(spec, lid, {lid: QUARTER}, (0, 1, 0)), 180)
        self.assertEqual(rotation_for_up(spec, lid, {lid: -QUARTER}, (0, 1, 0)), 0)
        with self.assertRaises(ValueError):
            rotation_for_up(spec, lid, {lid: QUARTER}, (0, 0, 1))


class ArtworkBleedTests(unittest.TestCase):
    def test_tapered_tab_mask_and_zero_bleed(self):
        sheet = compose_artwork(blank(), {'glue_tab': Image.new('RGB', (2, 4), RED[:3])},
                                pixels_per_m=1000)
        for y in range(40):
            for x in range(112):
                inside = x < 8 and 14 - (x + .5) / 2 <= y + .5 < 26 + (x + .5) / 2
                self.assertEqual(sheet.getpixel((x, y)), RED if inside else CLEAR)

    def test_fractional_bleed_distance_from_actual_cut_and_corner(self):
        # Cover the outer edge, round corner and side edge away from the fold.
        for bleed in (.2, .8, 1.2, 1.4, 1.75, 2.5):
            with self.subTest(bleed_mm=bleed):
                image = Image.new('RGBA', (26, 10), BLUE)
                image.paste(RED, (0, 0, 26, 1))
                image.putpixel((0, 0), GOLD)
                sheet = compose_artwork(blank(bleed), {'front_top_flap': image}, pixels_per_m=1000)
                self.assertEqual(sheet.size, (math.ceil(112 + 2 * bleed), math.ceil(40 + 2 * bleed)))
                for y in range(7):
                    for x in range(7, 26):
                        u, v = x + .5 - bleed - 11, y + .5 - bleed
                        distance = math.hypot(min(u, 0), min(v, 0))
                        expected = image.getpixel((max(0, int(u)), max(0, int(v))))
                        self.assertEqual(sheet.getpixel((x, y)), expected if distance <= bleed else CLEAR,
                                         (bleed, x, y))

    def test_fractional_radius_includes_pixel_center_exactly_on_limit(self):
        # 112 mm at 1250 px/m gives a 140 px blank. The right cut plus
        # two 0.75 px margins puts the last pixel center exactly on the limit.
        art = {'left': Image.new('RGBA', (1, 1), BLUE)}
        for bleed, expected in ((.599, CLEAR), (.600, BLUE), (.601, BLUE)):
            with self.subTest(bleed_mm=bleed):
                sheet = compose_artwork(blank(bleed), art, pixels_per_m=1250)
                self.assertEqual(sheet.getpixel((141, 25)), expected)

    def test_fractional_slot_tie_uses_panel_id_order(self):
        spec = blank(2.3)
        art = {'right_top_flap': Image.new('RGBA', (1, 1), BLUE),
               'right': Image.new('RGBA', (1, 1), RED)}
        # At 1000 px/m the center (44.5, 11.5) is 0.8 px from both the
        # wall at y=12.3 and the flap at x=45.3. Scaling down favors the flap.
        for ppm, expected in ((999, BLUE), (1000, RED), (1001, RED)):
            with self.subTest(ppm=ppm):
                sheet = compose_artwork(spec, art, pixels_per_m=ppm)
                self.assertEqual(sheet.getpixel((44, 11)), expected)

    def test_angled_cut_uses_perpendicular_distance(self):
        sheet = compose_artwork(blank(), {'glue_tab': Image.new('RGBA', (3, 3), RED)},
                                pixels_per_m=1000, bleed_m=.002)
        # Top cut is x + 2*y = 28 mm. Both samples project onto the segment.
        self.assertEqual(sheet.getpixel((2 + 3, 2 + 10)), RED)
        self.assertEqual(sheet.getpixel((2 + 3, 2 + 9)), CLEAR)

    def test_tapered_bleed_samples_nearest_pixel_to_cut_projection(self):
        # Before the 3 px margin, (0.5, 12.5) projects to (0.974, 13.567)
        # on the default taper. Pixel (1, 13) is closer than (0, 14).
        # On the steep tab (0.5, 14.5) projects to (0.853, 14.588).
        steep = {'glue_tab_width_m': .002, 'glue_tab_taper_m': .008}
        for options, width, sample_y, source_y in [({}, 9, 12, 13), (steep, 2, 14, 14)]:
            with self.subTest(options=options):
                spec = build_fefco_0201_spec(.030, .018, .016, .002, **options)
                image = Image.new('RGBA', (width, 20), RED)
                row = source_y - 10  # The tab bounds start 10 mm below the flap tips.
                image.putpixel((1, row), BLUE)
                image.putpixel((1, image.height - 1 - row), GOLD)
                sheet = compose_artwork(spec, {'glue_tab': image}, pixels_per_m=1000)
                y = 3 + sample_y
                self.assertEqual(sheet.getpixel((3, y)), BLUE)
                self.assertEqual(sheet.getpixel((3, sheet.height - 1 - y)), GOLD)
                # One row lower on the default taper, (0, 14) wins again.
                self.assertEqual(sheet.getpixel((3, y + 1)), RED)

    def test_nearest_slot_cut_wins_and_shared_folds_are_reserved(self):
        spec = blank(4)
        art = {'front_top_flap': Image.new('RGBA', (3, 5), RED),
               'right_top_flap': Image.new('RGBA', (4, 2), BLUE),
               'front': Image.new('RGBA', (1, 1), GOLD)}
        sheet = compose_artwork(spec, art, pixels_per_m=1000)

        def pixel(x, y):
            return sheet.getpixel((x + 4, y + 4))

        self.assertEqual([pixel(x, 4) for x in range(36, 44)], [RED] * 4 + [BLUE] * 4)
        self.assertEqual(pixel(38, 9), GOLD)  # exposed shoulder, near the slot floor
        self.assertEqual(pixel(41, 9), CLEAR)  # other half belongs to the blank wall
        self.assertEqual(pixel(15, 9), RED)
        self.assertEqual(pixel(15, 10), GOLD)
        self.assertEqual(pixel(40, 12), CLEAR)
        self.assertEqual(pixel(47, 10), CLEAR)
        self.assertEqual(pixel(15, 30), CLEAR)
        self.assertEqual(pixel(7, 16), CLEAR)
        art['right'] = Image.new('RGBA', (2, 2), (0, 0, 0, 0))
        art['right'].putpixel((0, 0), BLUE)
        other = compose_artwork(spec, art, pixels_per_m=1000)
        self.assertEqual(other.getpixel((44, 14)), BLUE)
        self.assertEqual(other.getpixel((44, 31)), CLEAR)
        self.assertEqual(other.getpixel((43, 14)), GOLD)

    def test_full_blank_has_no_seams_and_inputs_are_unchanged(self):
        spec = json.loads(json.dumps(blank(1.5)))
        before = json.dumps(spec)
        image = letter_f()
        image.putpixel((2, 2), (11, 23, 45, 128))
        source = image.tobytes()
        art = dict.fromkeys(spec['panels'], image)
        results = []
        for order in (art, dict(reversed(list(art.items())))):
            sheet = compose_artwork(spec, order, pixels_per_m=1000,
                                    rotations={'back': 180, 'front': 90}, side='inside')
            for name, points in spec['panels'].items():
                if name != 'glue_tab':
                    x, y = points[0]
                    w, h = points[2]
                    box = tuple(round(v * 1000) + 1 for v in (x, y, w, h))
                    self.assertEqual(sheet.crop(box).getchannel('A').getextrema(), (128, 255))
            png = io.BytesIO()
            sheet.save(png, format='PNG')
            results.append(png.getvalue())
        self.assertEqual(results[0], results[1])
        self.assertEqual(image.tobytes(), source)
        self.assertEqual(image.size, (5, 5))
        self.assertEqual(json.dumps(spec), before)


class ArtworkValidationTests(unittest.TestCase):
    def test_sheet_side_limit_applies_to_rounded_pixel_size(self):
        spec = build_fefco_0201_spec(.300, .030, .030, .002)
        width = spec['bleed_bounds_m']['width']
        # Inspect the allocation request without rasterizing 28 million pixels.
        with patch('PIL.Image.new') as allocate, patch('packaging_artwork._extend'):
            with self.assertRaises(ValueError):
                compose_artwork(spec, {}, pixels_per_m=16_384.001 / width)
            allocate.assert_not_called()
            compose_artwork(spec, {}, pixels_per_m=16_384 / width)
            allocate.assert_any_call('RGBA', (16_384, 1713))

    def test_refuse_missing_references_and_invalid_orientation(self):
        spec = blank()
        art = {'front': letter_f()}
        for images, options in [({'missing': letter_f()}, {}), (art, {'side': 'back'}),
                                (art, {'rotations': {'missing': 90}}),
                                (art, {'rotations': {'front': 45}}),
                                (art, {'rotations': {'front': False}}), ({'front': None}, {})]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                compose_artwork(spec, images, pixels_per_m=1000, **options)
        with self.assertRaises(ValueError):
            rotation_for_up(spec, 'missing', {}, (0, 1, 0))
        del spec['panel_tree']['front']
        with self.assertRaises(ValueError):
            compose_artwork(spec, art, pixels_per_m=1000)

    def test_limits_precede_canvas_and_image_conversion(self):
        spec = blank()
        art = {'front': letter_f()}
        with patch('PIL.Image.new') as allocate, patch.object(Image.Image, 'convert') as convert:
            for ppm, bleed in [(True, 0), (0, 0), (math.nan, 0), (math.inf, 0), (1e308, 10),
                               (100_000, 0), (1000, 100), (1000, -1), (1000, math.nan)]:
                with self.subTest(ppm=ppm, bleed=bleed), self.assertRaises(ValueError):
                    compose_artwork(spec, art, pixels_per_m=ppm, bleed_m=bleed)
            with patch.object(art['front'], '_size', (10_000, 10_000)), self.assertRaises(ValueError):
                compose_artwork(spec, art, pixels_per_m=1000)
            allocate.assert_not_called()
            convert.assert_not_called()


if __name__ == '__main__':
    unittest.main()
