"""Offline sprite review integration; no artistic or production approval is implied."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import puppet2d_onionskin as onion
import sprite2d_isotiles as tiles
import sprite2d_relight as lighting


class Studio2DProAcceptance(unittest.TestCase):
    def test_sprite_review_pipeline(self):
        # An asymmetric silhouette, including a half-alpha pixel, moves without
        # changing its alpha weights. Pixel centers use the documented +0.5 offset.
        shape = [(0, 0, 255), (1, 0, 255), (2, 0, 128), (0, 1, 255)]
        positions = [(8, 12), (20, 12), (32, 12)]
        size = (64, 32)
        options = onion.OnionSkinOptions(1, 1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def produce(folder):
                folder.mkdir()
                frames, sources, records = [], [], []
                for index, (left, top) in enumerate(positions):
                    sprite = Image.new('RGBA', size)
                    normals = Image.new('RGBA', size, (128, 128, 255, 0))
                    for x, y, alpha in shape:
                        sprite.putpixel((left + x, top + y), (160, 100, 60, alpha))
                        normals.putpixel((left + x, top + y), (218, 128, 218, alpha))
                    frame = lighting.relight(sprite, normals, (1, 0, 0), highlight=0)
                    self.assertEqual(frame.getchannel('A').tobytes(), sprite.getchannel('A').tobytes())
                    self.assertNotEqual(frame.getpixel((left, top))[:3], sprite.getpixel((left, top))[:3])
                    frames.append(frame)
                    frame.save(folder / f'frame-{index}.png')
                    floor = Image.new('RGBA', size, (30, 80, 50, 255))
                    floor.alpha_composite(frame)
                    floor_path = folder / f'floor-{index}.png'
                    floor.save(floor_path)
                    image, record = tiles.read_png(floor_path)
                    sources.append(image)
                    records.append(record)

                total = sum(alpha for _, _, alpha in shape)
                expected = [[left + sum((x + .5) * a for x, y, a in shape) / total,
                             top + sum((y + .5) * a for x, y, a in shape) / total]
                            for left, top in positions]
                centers = [onion.center_of_mass(frame) for frame in frames]
                for actual, wanted in zip(centers, expected):
                    for a, b in zip(actual, wanted):
                        self.assertAlmostEqual(a, b)
                preview = onion.onion_skin(frames, 1, options)
                self.assertGreater(preview.getpixel(positions[0])[3], 0)
                self.assertEqual(preview.getpixel(positions[1]), frames[1].getpixel(positions[1]))
                self.assertGreater(preview.getpixel(positions[2])[3], 0)
                preview.save(folder / 'preview.png')
                arc = onion.draw_motion_arc(preview.copy(), centers, 1, options)
                self.assertNotEqual(arc.tobytes(), preview.tobytes())
                self.assertEqual(arc.getpixel((15, 12)), (*options.before_tint, 255))
                self.assertEqual(arc.getpixel((27, 12)), (*options.after_tint, 255))
                arc.save(folder / 'arc.png')
                with self.assertRaisesRegex(ValueError, 'not fully opaque'):
                    tiles.build_isometric([frames[0]], 64)
                result = tiles.build_isometric(sources, 64, sources=records)
                for name, data in result.items():
                    (folder / name).write_bytes(data)
                return records

            records = produce(root / 'first')
            self.assertEqual(records, produce(root / 'second'))
            first, second = root / 'first', root / 'second'
            self.assertEqual(sorted(p.name for p in first.iterdir()), sorted(p.name for p in second.iterdir()))
            for path in first.iterdir():
                self.assertEqual(path.read_bytes(), (second / path.name).read_bytes(), path.name)

            metadata = json.loads((first / 'tilepack.json').read_text(encoding='utf-8'))
            tiled = json.loads((first / 'tiles.tsj').read_text(encoding='utf-8'))
            self.assertEqual(metadata['sources'], records)
            self.assertEqual((metadata['layout'], metadata['tile_width'], metadata['tile_height'],
                              metadata['columns'], metadata['tile_count']), ('isometric', 64, 32, 3, 3))
            self.assertEqual(metadata['diamond'], {'edge': 'pixel', 'coverage_error_px': 0, 'step': [32, 16]})
            self.assertFalse(metadata['visually_reviewed'])
            self.assertEqual(tiled['grid'], {'orientation': 'isometric', 'width': 64, 'height': 32})
            self.assertEqual((tiled['columns'], tiled['tilecount'], tiled['tilewidth'], tiled['tileheight']), (3, 3, 64, 32))
            atlas_path = first / metadata['image']['path']
            self.assertEqual(metadata['image']['sha256'], hashlib.sha256(atlas_path.read_bytes()).hexdigest())
            with Image.open(atlas_path) as atlas:
                self.assertEqual(atlas.size, (192, 32))
                self.assertEqual((metadata['image']['width'], metadata['image']['height']), atlas.size)
                for index, entry in enumerate(metadata['tiles']):
                    self.assertEqual(entry, {'index': index, 'x': index * 64, 'y': 0})
                    with Image.open(first / f'floor-{index}.png') as source:
                        for y in range(32):
                            for x in range(64):
                                inside = abs(2*x + 1 - 64) + 2*abs(2*y + 1 - 32) < 64
                                expected_pixel = source.getpixel((x, y)) if inside else (0, 0, 0, 0)
                                self.assertEqual(atlas.getpixel((index * 64 + x, y)), expected_pixel)
