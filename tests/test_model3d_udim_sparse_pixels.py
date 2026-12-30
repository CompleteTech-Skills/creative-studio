"""Pixel-level coverage for verified sparse UDIM tiles packed into an atlas."""
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest

sys_path = Path(__file__).resolve().parents[1] / 'scripts'
import sys
sys.path.insert(0, str(sys_path))

from PIL import Image
import lookdev_textures as textures
import lookdev_udim as udim


CAN_READ_TILES = (os.name == 'posix' and os.open in os.supports_dir_fd and
                  hasattr(os, 'O_NOFOLLOW') and hasattr(os, 'O_DIRECTORY'))
requires_tile_reads = unittest.skipUnless(
    CAN_READ_TILES, 'descriptor-relative no-follow open unavailable')


def rgba_png(rows):
    image = Image.new('RGBA', (3, 2))
    image.putdata([pixel for row in rows for pixel in row])
    output = io.BytesIO()
    image.save(output, format='PNG')
    return output.getvalue()


class SparseUdimPixelsTests(unittest.TestCase):
    @requires_tile_reads
    def test_verified_sparse_tiles_keep_pixels_and_transparent_holes_in_atlas(self):
        payloads = {
            1012: rgba_png([
                [(9, 31, 71, 255), (19, 41, 81, 192), (29, 51, 91, 64)],
                [(39, 61, 101, 128), (49, 71, 111, 255), (59, 81, 121, 0)],
            ]),
            1003: rgba_png([
                [(131, 17, 23, 255), (141, 27, 33, 192), (151, 37, 43, 64)],
                [(161, 47, 53, 128), (171, 57, 63, 255), (181, 67, 73, 0)],
            ]),
            1001: rgba_png([
                [(201, 101, 11, 255), (211, 111, 21, 192), (221, 121, 31, 64)],
                [(231, 131, 41, 128), (241, 141, 51, 255), (251, 151, 61, 0)],
            ]),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'maps').mkdir()
            manifest_tiles = []
            for number in (1012, 1003, 1001):
                data = payloads[number]
                (root / 'maps' / f'tile.{number}.png').write_bytes(data)
                manifest_tiles.append({
                    'id': number,
                    'bytes': len(data),
                    'sha256': hashlib.sha256(data).hexdigest(),
                })
            manifest = {
                'pattern': 'maps/tile.<UDIM>.png',
                'tiles': manifest_tiles,
                'role': 'roughness',
                'encoding': 'data',
            }
            verified = udim.verify_udim_set(root, manifest)

        self.assertEqual(list(verified), [1001, 1003, 1012])
        packed = textures.atlas_udim(verified)
        self.assertEqual((packed['columns'], packed['rows']), (3, 2))
        self.assertEqual(packed['tiles'], [1001, 1003, 1012])
        self.assertEqual(packed['missing_tiles'], [1002, 1011, 1013])

        # Assemble the answer independently by placing each original PNG at its
        # explicit canvas coordinate; the absent cells retain transparent black.
        expected = Image.new('RGBA', (9, 4), (0, 0, 0, 0))
        for number, position in ((1012, (3, 0)), (1001, (0, 2)), (1003, (6, 2))):
            with Image.open(io.BytesIO(payloads[number])) as tile:
                expected.paste(tile.convert('RGBA'), position)
        with Image.open(io.BytesIO(packed['png'])) as result:
            actual = result.convert('RGBA')
        self.assertEqual(actual.size, expected.size)

        def assert_pixels_equal(left, right):
            self.assertEqual(left.tobytes(), right.tobytes())

        assert_pixels_equal(actual, expected)
        self.assertEqual(actual.getpixel((4, 0)), (19, 41, 81, 192))
        self.assertEqual(actual.getpixel((0, 2)), (201, 101, 11, 255))
        self.assertEqual(actual.getpixel((8, 3)), (181, 67, 73, 0))
        self.assertEqual(actual.getpixel((4, 3)), (0, 0, 0, 0))

        corrupted = expected.copy()
        corrupted.putpixel((4, 0), (0, 0, 0, 0))
        with self.assertRaises(AssertionError):
            assert_pixels_equal(actual, corrupted)
