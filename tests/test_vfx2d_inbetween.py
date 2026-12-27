"""Signed-distance inbetweens: endpoints, single outlines, travel, colors and hostile input."""
from array import array
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import random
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

import vfx2d_inbetween
from vfx2d_inbetween import Inbetweener, inbetween, main, write_inbetweens

RED, BLUE = (200, 60, 40), (40, 80, 200)
SQUARE = ('rectangle', (40, 40, 88, 88))


def circle(x, y, radius):
    return 'ellipse', (x - radius, y - radius, x + radius, y + radius)


def drawing(*shapes, color=RED, size=(128, 128), opacity=255, scale=4, holes=()):
    """Antialiased by default; scale=1 gives hard pixel-art edges."""
    mask = Image.new('L', (size[0] * scale, size[1] * scale))
    draw = ImageDraw.Draw(mask)
    for fill, group in ((255, shapes), (0, holes)):
        for kind, box in group:
            left, top, right, bottom = (value * scale for value in box)
            getattr(draw, kind)((left, top, right - 1, bottom - 1), fill=fill)
    result = Image.new('RGBA', size, (*color, 255))
    result.putalpha(mask.reduce(scale).point(lambda value: value * opacity // 255))
    blank = Image.new('RGBA', size)
    blank.paste(result, (0, 0), result.getchannel('A').point([0] + [255] * 255))
    return blank


def area(image):
    return sum(image.getchannel('A').tobytes()) / 255


def pieces(image, value=255):
    """Count four-connected regions that are visible (255) or clear (0) at half alpha."""
    mask = image.getchannel('A').point([255 * ((alpha >= 128) == (value == 255)) for alpha in range(256)])
    count = 0
    while (box := mask.getbbox()) is not None:
        row = mask.crop((0, box[1], mask.width, box[1] + 1)).tobytes()
        ImageDraw.floodfill(mask, (row.find(255), box[1]), 0)
        count += 1
    return count


def pixels(image):
    data = image.tobytes()
    return {tuple(data[at:at + 4]) for at in range(0, len(data), 4)}


def faint(image):
    """Partly covered pixels that do not touch a mostly covered one, as in a cross-dissolve."""
    solid = image.getchannel('A').point([255 * (alpha >= 128) for alpha in range(256)]).filter(ImageFilter.MaxFilter(3))
    return sum(alpha > 8 and not near for alpha, near in zip(image.getchannel('A').tobytes(), solid.tobytes()))


def chunk(kind, data=b''):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


def ihdr(size):
    return chunk(b'IHDR', struct.pack('>IIBBBBB', *size, 8, 6, 0, 0, 0))


def png(size, rows=b'', *, header=None, late=b''):
    data = chunk(b'IDAT', zlib.compress(rows)) + late
    return b'\x89PNG\r\n\x1a\n' + (header or ihdr(size)) + data + chunk(b'IEND')


class ShapeTests(unittest.TestCase):
    def test_endpoints_are_the_key_drawings_byte_for_byte(self):
        first, second = drawing(SQUARE), drawing(circle(64, 64, 30), color=BLUE)
        first.putpixel((0, 0), (9, 8, 7, 0))    # hidden color must survive too
        for t, key in ((0, first), (0.0, first), (1, second), (1.0, second)):
            self.assertEqual(inbetween(first, second, t).tobytes(), key.tobytes())

    def test_square_to_circle_is_one_crisp_outline(self):
        first, second = drawing(SQUARE), drawing(circle(64, 64, 30), color=BLUE)
        tween = Inbetweener(first, second)
        for step in range(1, 8):
            image, summary = tween.frame(step / 8)
            self.assertEqual((image.size, image.mode), (first.size, 'RGBA'))
            self.assertEqual((pieces(image), pieces(image, 0), faint(image)), (1, 1, 0))
            self.assertFalse(summary['area_floor_applied'])
            self.assertAlmostEqual(area(image), summary['area_px'], delta=1)
        middle = inbetween(first, second, .5).getchannel('A')
        # Halfway along the axis (24 to 30) and along the diagonal (24 * sqrt 2 to 30) from (64, 64).
        self.assertAlmostEqual(sum(middle.crop((64, 64, 128, 65)).tobytes()) / 255, 27, delta=.5)
        self.assertAlmostEqual(sum(middle.getpixel((at, at)) for at in range(64, 128)) / 255 * math.sqrt(2),
                               (24 * math.sqrt(2) + 30) / 2, delta=1)

    def test_a_cross_dissolve_would_fail_the_outline_checks(self):
        first, second = drawing(circle(40, 64, 20)), drawing(circle(76, 64, 20))
        self.assertGreater(faint(Image.blend(first, second, .3)), 100)
        self.assertEqual(faint(inbetween(first, second, .3)), 0)

    def test_scaled_shapes_grow_evenly(self):
        tween = Inbetweener(drawing(circle(40, 40, 10)), drawing(circle(80, 80, 30)))
        for step in range(1, 6):
            t = step / 6
            self.assertAlmostEqual(tween.frame(t)[1]['area_px'], math.pi * (10 + 20 * t) ** 2, delta=25)

    def test_drawings_that_do_not_overlap_keep_their_area_and_travel_straight(self):
        first, second = drawing(circle(24, 40, 18)), drawing(circle(104, 90, 18))
        tween = Inbetweener(first, second)
        for t in (1 / 3, .5, 2 / 3):
            image, summary = tween.frame(t)
            self.assertAlmostEqual(area(image) / area(first), 1, delta=.01)
            self.assertFalse(summary['area_floor_applied'])
            self.assertEqual(pieces(image), 1)
            left, top, right, bottom = image.getbbox()
            self.assertAlmostEqual((left + right) / 2, 24 + 80 * t, delta=.6)
            self.assertAlmostEqual((top + bottom) / 2, 40 + 50 * t, delta=.6)

    def test_canceling_outlines_keep_the_smaller_area(self):
        ring = drawing(('rectangle', (20, 20, 108, 108)), holes=[('rectangle', (40, 40, 88, 88))])
        pairs = {'crossed bars': (drawing(('rectangle', (10, 60, 118, 68))), drawing(('rectangle', (60, 10, 68, 118)))),
                 'split': (drawing(circle(64, 64, 14)), drawing(circle(30, 64, 12), circle(98, 64, 12))),
                 'ring to dot': (ring, drawing(('rectangle', (54, 54, 74, 74))))}
        for name, (first, second) in pairs.items():
            with self.subTest(name):
                tween = Inbetweener(first, second)
                frames = [tween.frame(step / 12) for step in range(1, 12)]
                self.assertTrue(any(summary['area_floor_applied'] for _, summary in frames))
                for image, _ in frames:
                    self.assertGreaterEqual(area(image), .85 * min(area(first), area(second)))
                    self.assertEqual(faint(image), 0)

    def test_without_alignment_overlapping_outlines_blend_in_place(self):
        first, second = drawing(circle(48, 64, 20)), drawing(circle(80, 64, 20))
        moved, summary = Inbetweener(first, second).frame(.5)
        self.assertEqual((moved.getbbox(), summary['area_floor_applied']), ((44, 44, 84, 84), False))
        blended, summary = Inbetweener(first, second, align_centroids=False).frame(.5)
        self.assertTrue(summary['area_floor_applied'])
        self.assertGreater(blended.getbbox()[2] - blended.getbbox()[0], 44)

    def test_alpha_near_an_endpoint_matches_the_drawing(self):
        for first in (drawing(circle(50, 60, 22)), drawing(circle(50, 60, 22), opacity=120),
                      drawing(('rectangle', (0, 0, 50, 128)))):
            near = inbetween(first, drawing(SQUARE, color=BLUE), 1e-6)
            difference = ImageChops.difference(near.getchannel('A'), first.getchannel('A'))
            self.assertLessEqual(difference.getextrema()[1], 1)

    def test_half_transparent_drawings_keep_their_opacity(self):
        image = inbetween(drawing(circle(40, 64, 20), opacity=100), drawing(circle(88, 64, 20), opacity=100), .5)
        self.assertEqual(image.getchannel('A').getextrema()[1], 100)
        self.assertEqual(image.getpixel((64, 64))[3], 100)

    def test_faint_parts_are_reported_and_kept_on_request(self):
        def soft(x):
            result = drawing(circle(x, 64, 40), opacity=10)
            result.alpha_composite(drawing(circle(x, 64, 16)))
            return result
        first, second = soft(50), soft(78)
        tween = Inbetweener(first, second)
        self.assertEqual(sum('faint' in warning for warning in tween.warnings()), 2)
        self.assertEqual(tween.frame(.5)[0].getpixel((64, 94))[3], 0)
        kept = Inbetweener(first, second, alpha_threshold=4)
        self.assertEqual(kept.warnings(), [])
        self.assertEqual(kept.frame(.5)[0].getpixel((64, 94))[3], 10)


class DistanceTests(unittest.TestCase):
    def test_nearest_seed_matches_brute_force(self):
        rng = random.Random(794)
        for _ in range(120):
            width, height = rng.randint(1, 12), rng.randint(1, 12)
            density = rng.choice((.03, .3, .9))
            seeds = bytes(rng.random() < density for _ in range(width * height))
            if not any(seeds):
                continue
            found = vfx2d_inbetween._nearest(seeds, width, height)

            def gap(a, b):
                return (a % width - b % width) ** 2 + (a // width - b // width) ** 2
            for at, seed in enumerate(found):
                self.assertTrue(seeds[seed])
                self.assertEqual(gap(at, seed), min(gap(at, other) for other in range(len(seeds)) if seeds[other]))

    def test_distances_match_a_circle(self):
        tween = Inbetweener(*[drawing(circle(64.25, 63.5, 30))] * 2)
        field = tween.fields[0]
        width = field.distance.width
        errors = [distance - (math.hypot(at % width + .5 - field.center[0], at // width + .5 - field.center[1]) - 30)
                  for at, distance in enumerate(array('f', field.distance.tobytes()))]
        self.assertLess(max(map(abs, errors)), .5)
        self.assertLess(math.sqrt(sum(error * error for error in errors) / len(errors)), .12)


class ColorTests(unittest.TestCase):
    def test_flat_colors_mix_without_a_dark_edge(self):
        for first, second in ((drawing(SQUARE), drawing(circle(64, 64, 30), color=BLUE)),
                              (drawing(circle(30, 30, 9)), drawing(circle(80, 80, 40), color=BLUE))):
            for t in (.25, .5, .75):
                image = inbetween(first, second, t)
                for red, green, blue, alpha in pixels(image):
                    if alpha:
                        for value, a, b in zip((red, green, blue), RED, BLUE):
                            self.assertAlmostEqual(value, a + (b - a) * t, delta=2)

    def test_markings_follow_the_moving_and_stretching_shape(self):
        def marked(box, dot):
            result = drawing(('rectangle', box))
            result.paste((*BLUE, 255), dot)
            return result
        first = marked((8, 80, 48, 100), (16, 85, 24, 90))
        second = marked((80, 20, 100, 60), (84, 30, 88, 40))
        image = inbetween(first, second, .5)
        blue = image.convert('RGB').getchannel('B').point([255 * (value > 150) for value in range(256)])
        for found, average in zip(blue.getbbox(), (50, 57.5, 56, 65)):    # of the two dots' bounds
            self.assertAlmostEqual(found, average, delta=.5)

    def test_pixel_art_stays_hard_edged(self):
        first, second = drawing(SQUARE, scale=1), drawing(circle(70, 60, 20), color=BLUE, scale=1)
        tween = Inbetweener(first, second)
        self.assertTrue(tween.hard)
        for t in (.3, .5, .9):
            image, summary = tween.frame(t)
            self.assertEqual(set(image.getchannel('A').tobytes()), {0, 255})
            self.assertEqual((pieces(image), summary['area_px']), (1, area(image)))

    def test_pixel_art_colors_are_not_blurred_together(self):
        def checkered(left):
            result = Image.new('RGBA', (32, 16))
            for x in range(9):
                for y in range(8):
                    result.putpixel((left + x, 4 + y), (*(RED if (x + y) % 2 else BLUE), 255))
            return result
        image = inbetween(checkered(2), checkered(19), .3)
        mixes = [[a + (b - a) * .3 for a, b in zip(first, second)] for first in (RED, BLUE) for second in (RED, BLUE)]
        for pixel in pixels(image):
            if pixel[3]:
                self.assertLess(min(math.dist(pixel[:3], mix) for mix in mixes), 2)

    def test_dirty_colors_of_faint_edge_pixels_do_not_spread(self):
        def matted(*shape):
            result = drawing(circle(*shape))
            result.paste((0, 0, 0, 0), mask=result.getchannel('A').point([255 * (alpha < 128) for alpha in range(256)]))
            result.putalpha(drawing(circle(*shape)).getchannel('A'))
            return result
        image = inbetween(matted(50.3, 60.2, 20), matted(70.1, 64.4, 26), .5)
        self.assertGreater(min(red for red, _, _, alpha in pixels(image) if alpha), 197)

    def test_clear_pixels_carry_no_hidden_color(self):
        image = inbetween(drawing(SQUARE), drawing(circle(64, 64, 30)), .5)
        self.assertEqual({pixel for pixel in pixels(image) if not pixel[3]}, {(0, 0, 0, 0)})


class InputTests(unittest.TestCase):
    def test_rejects_bad_arguments(self):
        good = drawing(SQUARE)
        for t in (-.01, 1.01, math.nan, math.inf, True, '0.5', None):
            with self.subTest(t=t), self.assertRaisesRegex(ValueError, 't must be'):
                inbetween(good, good, t)
        for threshold in (0, 256, 1.5, True, None):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, 'alpha_threshold'):
                inbetween(good, good, .5, alpha_threshold=threshold)
        with self.assertRaisesRegex(ValueError, 'align_centroids'):
            inbetween(good, good, .5, align_centroids=1)
        with self.assertRaisesRegex(ValueError, '128x128 and 64x128'):
            inbetween(good, good.crop((0, 0, 64, 128)), .5)
        empty = Image.new('RGBA', good.size)
        for pair, label in (((empty, good), 'first'), ((good, empty), 'second')):
            with self.assertRaisesRegex(ValueError, label + ' drawing has no silhouette'):
                inbetween(*pair, .5)

    def test_rejects_oversized_work_before_doing_it(self):
        wide = Image.new('RGBA', (2_000_001, 1), 'white')
        with mock.patch.object(vfx2d_inbetween, '_outline', side_effect=AssertionError('measured')):
            with self.assertRaisesRegex(ValueError, '2000000 pixels'):
                inbetween(wide, wide, .5)
        # Heavy corners put the centroids far apart, so the aligned field outgrows the canvas.
        first = drawing(('rectangle', (0, 0, 30, 30)), ('rectangle', (127, 127, 128, 128)))
        second = drawing(('rectangle', (98, 98, 128, 128)), ('rectangle', (0, 0, 1, 1)))
        with mock.patch.object(vfx2d_inbetween, 'MAX_FIELD_PIXELS', 40_000), \
                mock.patch.object(vfx2d_inbetween, '_field', side_effect=AssertionError('measured')):
            with self.assertRaisesRegex(ValueError, 'per distance field'):
                inbetween(first, second, .5)

    def test_random_sprites_never_vanish_or_leak(self):
        rng = random.Random(20794)
        for _ in range(150):
            size = rng.randint(1, 16), rng.randint(1, 16)
            keys = []
            for _ in range(2):
                levels = rng.choice(((0, 255), (0, 0, 0, 255), (0, 60, 140, 255), (17, 200)))
                data = bytes(value for _ in range(size[0] * size[1])
                             for value in (*rng.randbytes(3), rng.choice(levels)))
                keys.append(Image.frombytes('RGBA', size, data))
            if not all(key.getchannel('A').getbbox() for key in keys):
                continue
            tween = Inbetweener(*keys, align_centroids=rng.random() < .7)
            for t in (1e-9, rng.random(), 1 - 1e-9):
                image, summary = tween.frame(t)
                self.assertEqual(image.size, size)
                self.assertIsNotNone(image.getchannel('A').getbbox())
                self.assertGreater(summary['area_px'], 0)


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.first, self.second = self.root / 'a.png', self.root / 'b.webp'
        drawing(circle(30, 64, 20)).save(self.first)
        drawing(circle(90, 64, 20), color=BLUE).save(self.second, lossless=True)

    def run_command(self, *extra, first=None, output='out'):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(['--first', str(first or self.first), '--second', str(self.second),
                         '--output', str(self.root / output), *extra])
        return code, out.getvalue(), err.getvalue()

    def test_writes_evenly_spaced_frames_and_a_report(self):
        code, out, _ = self.run_command('--count', '3')
        report = json.loads(out)
        self.assertEqual((code, report['ok'], report['schema_version']), (0, True, 1))
        self.assertEqual([frame['t'] for frame in report['frames']], [.25, .5, .75])
        self.assertEqual(report['source_sha256'], [hashlib.sha256(path.read_bytes()).hexdigest()
                                                   for path in (self.first, self.second)])
        self.assertEqual((report['size'], report['edges'], report['warnings']), ([128, 128], 'antialiased', []))
        self.assertEqual(sorted(path.name for path in (self.root / 'out').iterdir()),
                         [frame['file'] for frame in report['frames']])
        with Image.open(self.first) as first, Image.open(self.second) as second, \
                Image.open(self.root / 'out/inbetween-02.png') as middle:
            self.assertEqual(middle.tobytes(), inbetween(first, second, .5).tobytes())

    def test_the_same_drawings_give_the_same_bytes(self):
        self.run_command(output='one')
        self.run_command(output='two')
        name = 'inbetween-01.png'
        self.assertEqual((self.root / 'one' / name).read_bytes(), (self.root / 'two' / name).read_bytes())

    def test_warns_about_opaque_and_unrelated_drawings(self):
        drawing(('rectangle', (0, 0, 128, 128))).save(self.first)
        self.assertIn('fully opaque', json.loads(self.run_command()[1])['warnings'][0])
        drawing(('rectangle', (10, 60, 118, 68))).save(self.first)
        drawing(('rectangle', (60, 10, 68, 118))).save(self.second, lossless=True)
        self.assertIn('hand-drawn key', json.loads(self.run_command(output='bars')[1])['warnings'][0])

    def test_never_replaces_an_existing_output(self):
        (self.root / 'out').mkdir()
        (self.root / 'out/keep.txt').write_text('mine')
        code, _, err = self.run_command()
        self.assertEqual((code, json.loads(err)['ok']), (1, False))
        self.assertIn('choose a new folder', err)
        self.assertEqual([path.name for path in (self.root / 'out').iterdir()], ['keep.txt'])

    def test_an_output_that_appears_during_the_run_is_kept(self):
        real = Inbetweener.frame

        def racing(tween, t):
            (self.root / 'out').mkdir()
            return real(tween, t)
        with mock.patch.object(Inbetweener, 'frame', racing):
            self.assertEqual(self.run_command()[0], 1)
        self.assertEqual(list((self.root / 'out').iterdir()), [])

    def test_a_failed_run_leaves_nothing_behind(self):
        before = sorted(self.root.iterdir())
        with mock.patch.object(Inbetweener, 'frame', side_effect=ValueError('boom')):
            self.assertEqual(self.run_command()[0], 1)
        for count in ('0', '65', '-1'):
            self.assertIn('count', self.run_command('--count', count)[2])
        with self.assertRaisesRegex(ValueError, 'count'):
            write_inbetweens(self.first, self.second, self.root / 'out', count=True)
        self.assertEqual(sorted(self.root.iterdir()), before)

    def test_rejects_hostile_files(self):
        good = self.first.read_bytes()
        animated = io.BytesIO()
        drawing(SQUARE).save(animated, 'WEBP', save_all=True, append_images=[drawing(circle(64, 64, 9))])
        jpeg = io.BytesIO()
        drawing(SQUARE).convert('RGB').save(jpeg, 'JPEG')
        cases = {'empty': b'', 'text': b'not an image', 'truncated': good[:len(good) // 2], 'jpeg': jpeg.getvalue(),
                 'animated': animated.getvalue(), 'huge': png((2_000_001, 1)), 'bomb': png((60_000, 60_000)),
                 'zero': png((0, 4)), 'bad header': png((4, 4), header=chunk(b'IHDR', b'\0' * 13)),
                 'missing rows': png((128, 128), b'\0' * 9)}
        for name, data in cases.items():
            with self.subTest(name):
                path = self.root / 'bad.png'
                path.write_bytes(data)
                code, out, err = self.run_command(first=path)
                self.assertEqual((code, out), (1, ''))
                self.assertTrue(json.loads(err)['error'].startswith('bad.png: '))
                self.assertNotIn(str(self.root), err)
                self.assertFalse((self.root / 'out').exists())
                if name in ('huge', 'animated'):
                    self.assertIn({'huge': '2000000 pixels', 'animated': 'single drawings'}[name], err)
        self.assertEqual(self.run_command(first=self.root / 'missing.png')[0], 1)
        with mock.patch.object(vfx2d_inbetween, 'MAX_SOURCE_BYTES', 10):
            self.assertIn('64 MiB', self.run_command()[2])

    def test_a_second_png_header_cannot_pass_the_pixel_limit(self):
        # Pillow believes the last header before the pixels.
        rows = (b'\0' + b'\xff' * 4 * 1500) * 1400
        path = self.root / 'bad.png'
        path.write_bytes(png(None, rows, header=ihdr((8, 8)) + ihdr((1500, 1400))))
        self.assertIn('2000000 pixels', self.run_command(first=path)[2])
        path.write_bytes(png((8, 8), rows, late=ihdr((1500, 1400))))
        with contextlib.suppress(ValueError):
            self.assertEqual(vfx2d_inbetween._load(path)[0].size, (8, 8))

    def test_runs_without_optional_packages(self):
        code = ('import sys\n'
                'for name in ("numpy", "scipy", "cv2", "jsonschema"): sys.modules[name] = None\n'
                'sys.path.insert(0, sys.argv.pop(1))\n'
                'from vfx2d_inbetween import main\n'
                'raise SystemExit(main())')
        result = subprocess.run([sys.executable, '-c', code, str(ROOT / 'scripts'), '--first', str(self.first),
                                 '--second', str(self.second), '--output', str(self.root / 'plain')],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
