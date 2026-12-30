"""Integer tile planning and overlap reconstruction controls."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import png
from render3d_tiler import MAX_PIXELS, MAX_TILES, decode_png, plan_tiles, stitch_tiles


def rgba_pattern(width, height):
    """Distinctive RGBA bytes, including transparent pixels and edge corners."""
    result = bytearray()
    for y in range(height):
        for x in range(width):
            checker = 255 if (x + y) % 2 else 0
            result.extend((checker, (x * 13 + y) % 256, (y * 17 + x) % 256,
                           0 if (x + 2 * y) % 7 == 0 else 255))
    return bytes(result)


def tile_pixels(image, width, spec):
    x0, y0, x1, y1 = spec['bounds']
    return b''.join(image[(y * width + x0) * 4:(y * width + x1) * 4]
                    for y in range(y0, y1))


def add_margin_variation(tile, width, spec):
    """Perturb only pixels outside the exact core to exercise feathering."""
    result = bytearray(tile)
    bx0, by0, bx1, by1 = spec['bounds']
    cx0, cy0, cx1, cy1 = spec['core']
    for y in range(by0, by1):
        for x in range(bx0, bx1):
            if not (cx0 <= x < cx1 and cy0 <= y < cy1):
                i = ((y - by0) * (bx1 - bx0) + x - bx0) * 4
                result[i:i + 3] = bytes((255 - result[i], 255 - result[i + 1], 255 - result[i + 2]))
    return bytes(result)


class Render3DTilerTests(unittest.TestCase):
    def test_checkerboard_gradient_round_trip_has_zero_byte_error(self):
        width = height = 256
        original = rgba_pattern(width, height)
        plan = plan_tiles(width, height, columns=2, rows=2, overlap_px=11)
        tiles = [{'tile_id': spec['tile_id'], 'rgba': tile_pixels(original, width, spec)}
                 for spec in plan]
        rebuilt = stitch_tiles(width, height, plan, list(reversed(tiles)))
        self.assertEqual(rebuilt, original)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'stitched.png'
            rows = [list(rebuilt[y * width * 4:(y + 1) * width * 4]) for y in range(height)]
            with path.open('wb') as output:
                png.Writer(width, height, greyscale=False, alpha=True, bitdepth=8).write(output, rows)
            decoded = decode_png(path, width=width, height=height)
        self.assertEqual(decoded, original)

    def test_odd_extent_asymmetric_edges_crop_origin_and_transparency(self):
        width, height = 13, 9
        plan = plan_tiles(width, height, columns=3, rows=2, overlap_px=2)
        self.assertEqual([item['core'] for item in plan], [
            (0, 0, 5, 5), (5, 0, 9, 5), (9, 0, 13, 5),
            (0, 5, 5, 9), (5, 5, 9, 9), (9, 5, 13, 9),
        ])
        # Blender border y coordinates are bottom-origin; pixel rectangles are top-origin.
        top_left = plan[0]
        self.assertEqual(top_left['crop'], (0.0, 7 / 13, 2 / 9, 1.0))
        original = rgba_pattern(width, height)
        tiles = [{'tile_id': spec['tile_id'], 'rgba': tile_pixels(original, width, spec)}
                 for spec in plan]
        self.assertEqual(stitch_tiles(width, height, plan, tiles), original)

    def test_zero_overlap_and_different_shared_margins_are_reconstructed(self):
        width, height = 15, 11
        original = rgba_pattern(width, height)
        plan = plan_tiles(width, height, columns=3, rows=2, overlap_px=0)
        tiles = [{'tile_id': spec['tile_id'], 'rgba': tile_pixels(original, width, spec)}
                 for spec in plan]
        self.assertEqual(stitch_tiles(width, height, plan, tiles), original)

        plan = plan_tiles(width, height, columns=3, rows=2, overlap_px=3)
        tiles = [{'tile_id': spec['tile_id'],
                  'rgba': add_margin_variation(tile_pixels(original, width, spec), width, spec)}
                 for spec in plan]
        rebuilt = stitch_tiles(width, height, plan, tiles)
        self.assertEqual(len(rebuilt), len(original))
        # Noisy shared margins are feathered into a bounded, deterministic result.
        self.assertNotEqual(rebuilt, original)
        self.assertTrue(all(0 <= value <= 255 for value in rebuilt))

    def test_rejects_invalid_geometry_and_incomplete_or_foreign_tiles(self):
        for args in ((0, 8, 2, 2, 1), (8, 8, 0, 2, 1), (8, 8, 2, 2, -1),
                     (8, 8, 9, 1, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan_tiles(args[0], args[1], columns=args[2], rows=args[3], overlap_px=args[4])
        plan = plan_tiles(8, 8, columns=2, rows=2, overlap_px=1)
        original = rgba_pattern(8, 8)
        tiles = [{'tile_id': spec['tile_id'], 'rgba': tile_pixels(original, 8, spec)} for spec in plan]
        with self.assertRaises(ValueError):
            stitch_tiles(8, 8, plan, tiles[:-1])
        with self.assertRaises(ValueError):
            stitch_tiles(8, 8, plan, tiles + [tiles[0]])
        with self.assertRaises(ValueError):
            stitch_tiles(8, 8, plan, tiles[:-1] + [{'tile_id': 'foreign', 'rgba': tiles[-1]['rgba']}])
        malformed = list(tiles)
        malformed[0] = {'tile_id': malformed[0]['tile_id'], 'rgba': b'not a full tile'}
        with self.assertRaises(ValueError):
            stitch_tiles(8, 8, plan, malformed)

    def test_planning_limits_pixel_and_tile_counts(self):
        with self.assertRaises(ValueError):
            plan_tiles(MAX_PIXELS + 1, 1, columns=1, rows=1)
        with self.assertRaises(ValueError):
            plan_tiles(MAX_TILES + 1, MAX_TILES + 1, columns=MAX_TILES + 1, rows=1)


if __name__ == '__main__':
    unittest.main()
