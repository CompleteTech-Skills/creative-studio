"""Auto-tile and isometric packs: exact seams, exact coverage and hostile inputs."""
import contextlib
import io
import itertools
import json
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import sprite2d_isotiles as tiles2d

# Bit values written out here on purpose, so that a changed table fails.
N, NE, E, SE, S, SW, W, NW = 1, 2, 4, 8, 16, 32, 64, 128
AROUND = {(0, -1): N, (1, -1): NE, (1, 0): E, (1, 1): SE, (0, 1): S, (-1, 1): SW, (-1, 0): W, (-1, -1): NW}
SIDE_BITS = {(0, -1): 1, (1, 0): 2, (0, 1): 4, (-1, 0): 8}


def draw(mask, width=16, height=16, rim=3, wrap=True):
    """Draw one tile directly from its 8-bit mask, independently of the quarter composer.

    With wrap, opposite border lines are equal, as the identical seam rule requires.
    """
    image = Image.new('RGBA', (width, height))
    for y in range(height):
        for x in range(width):
            left, right, top, bottom = x < rim, x >= width - rim, y < rim, y >= height - rim
            outside = (top and not mask & N) or (right and not mask & E) or (bottom and not mask & S) or (left and not mask & W)
            inner = ((top and right and not mask & NE) or (bottom and right and not mask & SE)
                     or (bottom and left and not mask & SW) or (top and left and not mask & NW))
            u, v = (x % (width - 1), y % (height - 1)) if wrap else (x, y)
            if (outside or inner) and (u + v) % 7 == 0:
                continue
            color = (20 + 9 * u, 30 + 11 * v, 90, 255)
            if outside or inner:
                color = (200, 10 + 9 * u, 10 + 11 * v, 255)
            image.putpixel((x, y), color)
    return image


def template(**options):
    return {'isolated': draw(0, **options), 'vertical': draw(N | S, **options), 'horizontal': draw(E | W, **options),
            'cross': draw(N | E | S | W, **options), 'full': draw(255, **options)}


def neighbor_mask(cells, x, y, around=AROUND):
    return sum(bit for (dx, dy), bit in around.items() if (x + dx, y + dy) in cells)


def png(image):
    stream = io.BytesIO()
    image.save(stream, 'PNG')
    return stream.getvalue()


def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


class MaskChecks(unittest.TestCase):
    def test_complete_sets_and_corner_reduction(self):
        self.assertEqual(tiles2d.tile_masks(16), tuple(range(16)))
        masks = tiles2d.tile_masks(47)
        self.assertEqual((len(masks), masks[0], masks[-1]), (47, 0, 255))
        self.assertEqual(tiles2d.reduce_mask(NE | SE | SW | NW), 0)
        self.assertEqual(tiles2d.reduce_mask(N | E | NE | SE), N | E | NE)
        self.assertEqual({tiles2d.reduce_mask(mask) for mask in masks}, set(masks))
        for bad in (True, -1, 256, 1.0, '3'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tiles2d.reduce_mask(bad)
        for bad in (True, 0, 48, '16', [16]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tiles2d.tile_masks(bad)


class SeamChecks(unittest.TestCase):
    def test_every_composed_tile_equals_its_direct_drawing(self):
        for width, height in ((16, 16), (17, 13)):
            composed = tiles2d.compose_tiles(template(width=width, height=height), 47)
            for mask, tile in composed.items():
                with self.subTest(size=(width, height), mask=mask):
                    self.assertEqual(tile.tobytes(), draw(mask, width, height).tobytes())

    def test_every_possible_neighborhood_has_equal_facing_borders(self):
        """Exhaustive: all 1024 surroundings of a joined pair, in both directions and both sets."""
        packs = {47: (tiles2d.compose_tiles(template(), 47), AROUND), 16: (tiles2d.compose_tiles(template(), 16), SIDE_BITS)}
        for count, (tiles, around) in packs.items():
            for step in ((1, 0), (0, 1)):
                pair = {(0, 0), step}
                near = sorted({(x + dx, y + dy) for x, y in pair for dx, dy in AROUND} - pair)
                self.assertEqual(len(near), 10)
                met = set()
                for bits in itertools.product((False, True), repeat=10):
                    cells = pair | {cell for cell, present in zip(near, bits) if present}
                    masks = [neighbor_mask(cells, *cell, around) for cell in ((0, 0), step)]
                    met.add(tuple(tiles2d.reduce_mask(mask) if count == 47 else mask for mask in masks))
                for first, second in met:
                    a, b = tiles[first], tiles[second]
                    facing = ((a.crop((15, 0, 16, 16)), b.crop((0, 0, 1, 16))) if step == (1, 0)
                              else (a.crop((0, 15, 16, 16)), b.crop((0, 0, 16, 1))))
                    self.assertEqual(facing[0].tobytes(), facing[1].tobytes(), (count, step, first, second))

    def test_one_changed_pixel_on_any_connected_border_is_counted(self):
        places = {'top_side': (5, 0), 'right_side': (15, 5), 'bottom_side': (5, 15), 'left_side': (0, 5)}
        for rule in tiles2d.SEAM_RULES:
            for count in (16, 47):
                original = tiles2d.compose_tiles(template(), count)
                self.assertEqual(tiles2d.verify_seams(original, count, rule)['border_mismatch_px'], 0)
                last = max(original)
                for side, place in places.items():
                    with self.subTest(rule=rule, count=count, side=side):
                        changed = {**original, last: original[last].copy()}
                        changed[last].putpixel(place, (1, 2, 3, 255))
                        with self.assertRaisesRegex(ValueError, 'border_mismatch_px=[1-9]') as failure:
                            tiles2d.verify_seams(changed, count, rule)
                        if rule == 'interchangeable':
                            self.assertNotIn('--seam-rule interchangeable', str(failure.exception))
                # Pixels on an open side never meet another tile of the set.
                changed = {**original, 0: original[0].copy()}
                changed[0].putpixel((5, 0), (1, 2, 3, 255))
                tiles2d.verify_seams(changed, count, rule)

    def test_wrapping_art_needs_the_named_rule_and_reports_its_difference(self):
        tiles = tiles2d.compose_tiles(template(wrap=False), 47)
        with self.assertRaisesRegex(ValueError, 'identical rule.*--seam-rule interchangeable'):
            tiles2d.verify_seams(tiles, 47)
        report = tiles2d.verify_seams(tiles, 47, 'interchangeable')
        self.assertEqual(report['border_mismatch_px'], 0)
        self.assertGreater(report['facing_difference_px'], 0)
        self.assertEqual(tiles2d.verify_seams(tiles2d.compose_tiles(template(), 47), 47)['facing_difference_px'], 0)
        with self.assertRaisesRegex(ValueError, 'seam rule'):
            tiles2d.verify_seams(tiles, 47, 'none')

    def test_template_quarters_that_cannot_join_are_rejected(self):
        for name, place in (('horizontal', (8, 2)), ('cross', (7, 2)), ('vertical', (2, 7)), ('full', (2, 8))):
            with self.subTest(name=name):
                parts = template()
                parts[name].putpixel(place, (1, 2, 3, 255))
                with self.assertRaisesRegex(ValueError, 'center'):
                    tiles2d.compose_tiles(parts, 47)
        parts = template()
        del parts['full']
        self.assertEqual(len(tiles2d.compose_tiles(parts, 16)), 16)
        with self.assertRaisesRegex(ValueError, 'full'):
            tiles2d.compose_tiles(parts, 47)


class DiamondChecks(unittest.TestCase):
    def test_pixel_diamond_is_the_exact_center_test(self):
        for width in (4, 8, 64, 100):
            mask, height = tiles2d.diamond_mask(width), width // 2
            self.assertEqual(mask.size, (width, height))
            for y in range(height):
                for x in range(width):
                    inside = abs(2 * x + 1 - width) + 2 * abs(2 * y + 1 - height) < width
                    self.assertEqual(mask.getpixel((x, y)), 255 if inside else 0, (width, x, y))

    def test_antialiased_diamond_is_exact_area_coverage(self):
        width, height, fine = 16, 8, 32
        mask = tiles2d.diamond_mask(width, 'antialiased')
        for y in range(height):
            for x in range(width):
                hits = sum(abs(2 * (x * fine + i) + 1 - width * fine) + 2 * abs(2 * (y * fine + j) + 1 - height * fine)
                           < width * fine for i in range(fine) for j in range(fine))
                quarters = round(4 * hits / fine ** 2)
                self.assertAlmostEqual(4 * hits / fine ** 2, quarters, delta=.1)
                self.assertEqual(mask.getpixel((x, y)), (0, 64, None, 191, 255)[quarters], (x, y))

    def test_copies_cover_a_floor_exactly_once(self):
        for edge in tiles2d.EDGES:
            mask, total = tiles2d.diamond_mask(16, edge), {}
            for row, column in itertools.product(range(-8, 9), repeat=2):
                left, top = (column - row) * 8, (column + row) * 4
                for y in range(8):
                    for x in range(16):
                        total[left + x, top + y] = total.get((left + x, top + y), 0) + mask.getpixel((x, y))
            self.assertEqual({total[x, y] for x in range(-16, 16) for y in range(-8, 8)}, {255})
            tile = Image.new('RGBA', (16, 8), 'red')
            tile.putalpha(mask)
            self.assertEqual(tiles2d.verify_diamond(tile), 0)
            tile.putpixel((8, 4), (255, 0, 0, 0))
            with self.assertRaisesRegex(ValueError, 'gaps or overlaps'):
                tiles2d.verify_diamond(tile)

    def test_crop_keeps_source_pixels_and_clears_the_outside(self):
        source = Image.new('RGBA', (40, 30))
        source.putdata([(x, y, 7, 255) for y in range(30) for x in range(40)])
        tile = tiles2d.isometric_tile(source, 16, origin=(3, 5))
        self.assertEqual(tile.size, (16, 8))
        for y in range(8):
            for x in range(16):
                pixel = tile.getpixel((x, y))
                self.assertEqual(pixel, (x + 3, y + 5, 7, 255) if pixel[3] else (0, 0, 0, 0))

    def test_invalid_geometry_and_holes_are_rejected(self):
        for bad in (True, 0, 2, 6, 1028, 16.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tiles2d.diamond_mask(bad)
        with self.assertRaisesRegex(ValueError, 'edge'):
            tiles2d.diamond_mask(16, 'soft')
        image = Image.new('RGBA', (16, 8), 'green')
        with self.assertRaisesRegex(ValueError, 'exactly 32x16'):
            tiles2d.isometric_tile(image, 32)
        for origin in ((-1, 0), (1, 0), (0, 1), (0,), (0.0, 0), (True, 0)):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                tiles2d.isometric_tile(image, 16, origin=origin)
        image.putpixel((0, 0), (0, 0, 0, 0))
        tiles2d.isometric_tile(image, 16)
        image.putpixel((8, 4), (0, 128, 0, 254))
        with self.assertRaisesRegex(ValueError, '1 pixels inside the diamond'):
            tiles2d.isometric_tile(image, 16)


class PackChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = tiles2d.main([str(value) for value in arguments])
        return code, json.loads(out.getvalue() or 'null'), json.loads(err.getvalue() or 'null')

    def strip(self, tiles=5, **options):
        parts = list(template(**options).values())[:tiles]
        strip = Image.new('RGBA', (parts[0].width * tiles, parts[0].height))
        for index, part in enumerate(parts):
            strip.paste(part, (index * part.width, 0))
        strip.save(self.root / 'strip.png')
        return self.root / 'strip.png'

    def auto(self, count, output='pack', **options):
        return self.run_cli('autotile', '--set', count, '--template', self.strip(**options), '--tile-width', 16,
                            '--tile-height', 16, '--output', self.root / output)

    def test_autotile_help_explains_both_seam_rules(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as stop:
            tiles2d.main(['autotile', '--help'])
        self.assertEqual(stop.exception.code, 0)
        help_text = ' '.join(out.getvalue().split())
        self.assertIn('identical requires equal facing borders', help_text)
        self.assertIn('interchangeable allows wrapping without a repeated pixel line', help_text)

    def test_map_drawn_from_the_published_pack_equals_direct_drawing(self):
        """Use only the files: index by the raw mask, crop, paste, then compare a whole map."""
        chooser = random.Random(765)
        cells = {(x, y) for x in range(12) for y in range(12) if chooser.random() < .7}
        for count, around in ((47, AROUND), (16, SIDE_BITS)):
            code, report, error = self.auto(count, f'pack{count}')
            self.assertEqual((code, error), (0, None))
            pack = self.root / f'pack{count}'
            self.assertEqual(sorted(path.name for path in pack.iterdir()), report['files'])
            metadata = json.loads((pack / 'tilepack.json').read_text(encoding='utf-8'))
            self.assertEqual(metadata, report['pack'])
            self.assertEqual(metadata['tile_count'], count)
            self.assertEqual(metadata['seams']['border_mismatch_px'], 0)
            self.assertNotIn(str(self.root), json.dumps(metadata))
            with Image.open(pack / 'tiles.png') as atlas:
                atlas.load()
                self.assertEqual(atlas.size, (metadata['image']['width'], metadata['image']['height']))
                self.assertEqual(atlas.size, {16: (64, 64), 47: (128, 96)}[count])
                for x, y in cells:
                    entry = metadata['tiles'][metadata['mask_to_index'][neighbor_mask(cells, x, y, around)]]
                    tile = atlas.crop((entry['x'], entry['y'], entry['x'] + 16, entry['y'] + 16))
                    mask = neighbor_mask(cells, x, y)
                    # A side-only set cannot see diagonals, so it draws every inner corner.
                    wanted = tiles2d.reduce_mask(mask) if count == 47 else mask & (N | E | S | W)
                    self.assertEqual(tile.tobytes(), draw(wanted).tobytes(), (count, x, y))

    def test_editor_metadata_matches_every_mask(self):
        for count, columns, cells, kind in ((16, 4, 16, 'edge'), (47, 8, 48, 'mixed')):
            self.assertEqual(self.auto(count, f'pack{count}')[0], 0)
            metadata, tiled = (json.loads((self.root / f'pack{count}' / name).read_text(encoding='utf-8'))
                               for name in ('tilepack.json', 'tiles.tsj'))
            modes = {16: 'TERRAIN_MODE_MATCH_SIDES', 47: 'TERRAIN_MODE_MATCH_CORNERS_AND_SIDES'}
            self.assertEqual(metadata['godot'], {'tile_shape': 'TILE_SHAPE_SQUARE', 'terrain_mode': modes[count]})
            self.assertEqual((tiled['type'], tiled['columns'], tiled['tilecount']), ('tileset', columns, cells))
            wang = tiled['wangsets'][0]
            self.assertEqual((wang['type'], len(wang['wangtiles'])), (kind, count - 1))
            order = ('top_side', 'top_right_corner', 'right_side', 'bottom_right_corner',
                     'bottom_side', 'bottom_left_corner', 'left_side', 'top_left_corner')
            for tile in wang['wangtiles']:
                entry = metadata['tiles'][tile['tileid']]
                self.assertEqual([name for name, color in zip(order, tile['wangid']) if color], entry['godot_peering_bits'])
                self.assertEqual(sum(metadata['bit_values'][name] for name in entry['godot_peering_bits']), entry['mask'])
        self.assertEqual(metadata['bit_values'], dict(zip(order, (N, NE, E, SE, S, SW, W, NW))))

    def test_finished_tiles_directory_round_trips_and_must_be_complete(self):
        source = self.root / 'tiles'
        source.mkdir()
        for mask, tile in tiles2d.compose_tiles(template(), 47).items():
            tile.save(source / f'{mask}.png')
        command = ['autotile', '--set', 47, '--tiles', source, '--output']
        self.assertEqual(self.run_cli(*command, self.root / 'a')[0], 0)
        self.assertEqual(self.auto(47, 'b')[0], 0)
        self.assertEqual((self.root / 'a/tiles.png').read_bytes(), (self.root / 'b/tiles.png').read_bytes())
        draw(1).resize((15, 16)).save(source / '1.png')
        self.assertIn('mask 1 is 15x16', self.run_cli(*command, self.root / 'c')[2]['error'])
        Image.new('RGBA', (16, 16)).save(source / '1.png')
        self.assertIn('fully transparent', self.run_cli(*command, self.root / 'c')[2]['error'])
        (source / '1.png').rename(source / '2.png')
        code, _, error = self.run_cli(*command, self.root / 'c')
        self.assertEqual(code, 2)
        self.assertIn("1 missing ['1.png'], 1 unexpected ['2.png']", error['error'])
        draw(1).save(source / '1.png')
        self.assertIn('0 missing [], 1 unexpected', self.run_cli(*command, self.root / 'c')[2]['error'])
        (source / '2.png').unlink()
        Image.new('RGBA', (16, 513), 'red').save(source / '1.png')
        self.assertIn('1.png exceeds the 512-pixel', self.run_cli(*command, self.root / 'c')[2]['error'])
        for extra in (['--tile-width', 16], ['--tile-height', 16]):
            self.assertIn('neither with --tiles', self.run_cli(*command, self.root / 'c', *extra)[2]['error'])
        self.assertFalse((self.root / 'c').exists())

    def test_isometric_pack_is_deterministic_and_describes_its_grid(self):
        sources = []
        for index, color in enumerate(('green', 'blue', 'red')):
            path = self.root / f'{index}.png'
            Image.new('RGB', (64, 32), color).save(path)
            sources += ['--source', path]
        for edge in tiles2d.EDGES:
            command = ['isometric', *sources, '--tile-width', 64, '--edge', edge, '--output']
            code, report, _ = self.run_cli(*command, self.root / f'{edge}1')
            self.assertEqual(code, 0)
            self.assertEqual(self.run_cli(*command, self.root / f'{edge}2')[0], 0)
            for name in report['files']:
                self.assertEqual((self.root / f'{edge}1' / name).read_bytes(), (self.root / f'{edge}2' / name).read_bytes())
            self.assertEqual(report['pack']['diamond'], {'edge': edge, 'coverage_error_px': 0, 'step': [32, 16]})
            self.assertEqual(report['pack']['godot'], {'tile_shape': 'TILE_SHAPE_ISOMETRIC',
                                                       'tile_layout': 'TILE_LAYOUT_DIAMOND_DOWN'})
            self.assertEqual((report['pack']['tile_width'], report['pack']['tile_height']), (64, 32))
            with Image.open(self.root / f'{edge}1/tiles.png') as atlas:
                self.assertEqual(atlas.size, (192, 32))
                self.assertEqual(atlas.crop((64, 0, 128, 32)).getchannel('A').tobytes(),
                                 tiles2d.diamond_mask(64, edge).tobytes())
                self.assertEqual(atlas.getpixel((64, 0)), (0, 0, 0, 0))
        tiled = json.loads((self.root / 'pixel1/tiles.tsj').read_text(encoding='utf-8'))
        self.assertEqual(tiled['grid'], {'orientation': 'isometric', 'width': 64, 'height': 32})

    def test_existing_output_is_kept_and_failures_leave_nothing(self):
        self.assertEqual(self.auto(16)[0], 0)
        before = (self.root / 'pack/tiles.png').read_bytes()
        code, _, error = self.auto(47)
        self.assertEqual(code, 2)
        self.assertIn('must not exist', error['error'])
        self.assertEqual((self.root / 'pack/tiles.png').read_bytes(), before)
        self.assertEqual(self.auto(47, 'wrapped', wrap=False)[0], 2)
        self.assertEqual(self.auto(47, 'short', tiles=4)[0], 2)
        self.assertEqual(self.auto(16, 'four', tiles=4)[0], 0)
        with patch.object(tiles2d, '_rename_no_replace', side_effect=FileExistsError('another writer won')):
            self.assertEqual(self.auto(16, 'raced')[0], 2)
        self.assertEqual({path.name for path in self.root.iterdir()}, {'strip.png', 'pack', 'four'})

    def test_hostile_sources_fail_with_a_plain_error(self):
        good = png(Image.new('RGBA', (16, 8), 'green'))
        sixteen_bit = png(Image.new('I;16', (16, 8), 65535))
        header = struct.pack('>IIBBBBB', 16, 8, 8, 6, 0, 0, 0)
        animated = io.BytesIO()
        Image.new('RGBA', (16, 8), 'red').save(animated, 'PNG', save_all=True, append_images=[Image.new('RGBA', (16, 8), 'blue')])
        huge = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 2 ** 31 - 1, 2 ** 31 - 1, 8, 6, 0, 0, 0))
        text = chunk(b'zTXt', b'note\0\0' + zlib.compress(b'a' * 80_000_000))
        jpeg = io.BytesIO()
        Image.new('RGB', (16, 8)).save(jpeg, 'JPEG')
        zero = chunk(b'IHDR', struct.pack('>IIBBBBB', 0, 8, 8, 6, 0, 0, 0))
        cases = {'empty': (b'', 'not a PNG'), 'jpeg': (jpeg.getvalue(), 'not a PNG'),
                 'huge': (huge, 'between 1 and'), 'zero-size': (good[:8] + zero, 'between 1 and'),
                 'text-bomb': (good[:33] + text + good[33:], 'not a readable'), 'truncated': (good[:-30], 'not a readable'),
                 'no-pixels': (good[:8] + chunk(b'IHDR', header) + chunk(b'IEND', b''), 'not a readable'),
                 'animated': (animated.getvalue(), 'animated PNG'),
                 'sixteen-bit': (sixteen_bit, '16-bit')}
        path = self.root / 'source.png'
        for name, (data, message) in cases.items():
            with self.subTest(name=name):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, 'tile A .*' + message):
                    tiles2d.read_png(path, 'tile A')
        # Keep both fixtures small and lower the pixel limit to match the first header.
        larger = png(Image.new('RGBA', (16, 16), 'green'))
        note = chunk(b'tEXt', b'note\0IHDR is only text here')
        for name, duplicate, intervening in (('larger', larger, b''), ('sixteen-bit', sixteen_bit, note)):
            with self.subTest(duplicate=name):
                path.write_bytes(good[:33] + intervening + duplicate[8:])
                with (
                    patch.object(tiles2d, 'MAX_SOURCE_PIXELS', 16 * 8),
                    patch.object(Image, 'open', side_effect=AssertionError('duplicate header reached Pillow')),
                    self.assertRaisesRegex(ValueError, 'tile A has more than one PNG header'),
                ):
                    tiles2d.read_png(path, 'tile A')
        path.write_bytes(good[:33] + note + good[33:])
        image, record = tiles2d.read_png(path)
        self.assertEqual(image.size, (16, 8))
        self.assertEqual((record['width'], record['height']), image.size)
        for missing in (self.root, self.root / 'absent.png'):
            with self.assertRaisesRegex(ValueError, 'regular PNG file'):
                tiles2d.read_png(missing)
        chooser = random.Random(765)
        for _ in range(300):
            data = bytearray(good)
            for _ in range(chooser.randint(1, 4)):
                data[chooser.randrange(len(data))] = chooser.randrange(256)
            path.write_bytes(data[:chooser.randint(1, len(data))] if chooser.random() < .3 else data)
            try:
                image, _ = tiles2d.read_png(path)
            except ValueError:
                continue
            self.assertLessEqual(image.width * image.height, tiles2d.MAX_SOURCE_PIXELS)

    def test_encoded_file_limit_includes_the_exact_bound(self):
        data = png(Image.new('RGBA', (16, 8), 'green'))
        path = self.root / 'source.png'
        path.write_bytes(data)
        with patch.object(tiles2d, 'MAX_SOURCE_BYTES', len(data)):
            self.assertEqual(tiles2d.read_png(path)[1]['bytes'], len(data))
            path.write_bytes(data + b'\0')
            with self.assertRaisesRegex(ValueError, 'encoded-file bound'):
                tiles2d.read_png(path)

    def test_hidden_color_under_transparent_pixels_never_counts(self):
        path = self.root / 'source.png'
        Image.new('RGBA', (4, 4), (9, 8, 7, 0)).save(path)
        self.assertEqual(tiles2d.read_png(path)[0].tobytes(), bytes(64))
        tiles = tiles2d.compose_tiles(template(), 16)
        tiles[0].putpixel((7, 0), (9, 8, 7, 0))
        with Image.open(io.BytesIO(tiles2d.build_autotiles(tiles, 16)['tiles.png'])) as atlas:
            self.assertEqual(atlas.getpixel((7, 0)), (0, 0, 0, 0))

    def test_resource_bounds(self):
        images = (Image.new('RGBA', (16, 8), 'green') for _ in range(tiles2d.MAX_ISO_TILES + 1))
        with self.assertRaisesRegex(ValueError, 'at most 64'):
            tiles2d.build_isometric(images, 16)
        with self.assertRaisesRegex(ValueError, 'at least one'):
            tiles2d.build_isometric([], 16)
        large = Image.new('RGBA', (1024, 512), 'green')
        with self.assertRaisesRegex(ValueError, 'atlas exceeds'):
            tiles2d.build_isometric([large] * 40, 1024)
        for size in ((1, 16), (513, 16), (16, 513)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                tiles2d.build_autotiles({mask: Image.new('RGBA', size, 'red') for mask in range(16)}, 16)
            with self.subTest(size=size), self.assertRaises(ValueError):
                tiles2d.compose_tiles({name: Image.new('RGBA', size, 'red') for name in tiles2d.TEMPLATE}, 16)


if __name__ == '__main__':
    unittest.main()
