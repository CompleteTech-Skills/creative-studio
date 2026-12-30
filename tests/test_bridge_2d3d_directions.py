"""Offline packing of supplied directional cells against shared turntable framing."""
import unittest
import io
import math
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from bridge_2d3d_turntable import frame_turntable
from bridge_2d3d_directions import pack_directional_sheet


DIRECTIONS = {
    4: ('N', 'E', 'S', 'W'),
    8: ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'),
}


class DirectionalSheetTests(unittest.TestCase):
    def fixtures(self, count):
        # Deliberately asymmetric, off-center poses make direction or pivot
        # mistakes visible. All clips share the same supplied turntable result.
        poses = [
            [(-1.2, 0, -0.4), (0.8, 2.6, 0.2), (1.7, 0.3, 0.9)],
            [(-0.7, 0.2, -0.9), (1.1, 1.8, 0.4), (0.2, 0.6, 1.4)],
        ]
        framing = frame_turntable(poses, directions=count, width=37, height=29)
        directions = DIRECTIONS[count]
        clips = {'short': 2, 'long': 3}
        cells, metadata = {}, {}
        for clip_i, (clip, frame_count) in enumerate(clips.items()):
            for frame in range(frame_count):
                for direction_i, direction in enumerate(directions):
                    key = (clip, frame, direction)
                    color = (20 + clip_i * 90, 10 + frame * 50,
                             15 + direction_i * 23, 255)
                    image = Image.new('RGBA', framing['cell_size'], color)
                    encoded = io.BytesIO()
                    image.save(encoded, format='PNG')
                    cells[key] = encoded.getvalue()
                    metadata[key] = {
                        'pixels_per_unit': framing['pixels_per_unit'],
                        'cell_size': framing['cell_size'],
                        'view_order': list(directions),
                        'pivot_world': (0.31, 0.0, -0.22),
                        'pivot_px': self.project_pivot(framing, direction, (0.31, 0.0, -0.22)),
                        'fixture_status': clip == 'short',
                    }
        return framing, clips, cells, metadata

    @staticmethod
    def project_pivot(framing, direction, world):
        view = next(v for v in framing['views'] if v['direction'] == direction)
        matrix = view['world_to_camera']
        point = (*world, 1.0)
        local_x = sum(matrix[0][i] * point[i] for i in range(4))
        local_y = sum(matrix[1][i] * point[i] for i in range(4))
        width, height = framing['cell_size']
        return [width / 2 + local_x * framing['pixels_per_unit'],
                height / 2 - local_y * framing['pixels_per_unit']]

    def test_four_and_eight_direction_pack_reopens_all_rects_and_pivots(self):
        for count in (4, 8):
            with self.subTest(directions=count):
                framing, clips, cells, metadata = self.fixtures(count)
                sheet, index = pack_directional_sheet(framing, clips, cells, metadata)
                self.assertEqual(index['directions'], list(DIRECTIONS[count]))
                self.assertEqual(index['pixels_per_unit'], framing['pixels_per_unit'])
                self.assertEqual(index['cell_size'], list(framing['cell_size']))
                self.assertEqual(len(index['frames']), sum(clips.values()) * count)
                self.assertEqual(len({tuple(record['rect']) for record in index['frames']}),
                                 len(index['frames']))

                # Save and reopen to validate the published raster, not just the
                # in-memory image returned by the packer.
                buffer = io.BytesIO()
                sheet.save(buffer, format='PNG')
                buffer.seek(0)
                with Image.open(buffer) as reopened:
                    reopened.load()
                    for record in index['frames']:
                        clip, frame, direction = (record['clip'], record['frame'], record['direction'])
                        x, y, width, height = record['rect']
                        self.assertEqual((width, height), framing['cell_size'])
                        with Image.open(io.BytesIO(cells[(clip, frame, direction)])) as source:
                            source.load()
                            self.assertEqual(reopened.crop((x, y, x + width, y + height)).tobytes(),
                                             source.convert('RGBA').tobytes())
                        view = next(v for v in framing['views'] if v['direction'] == direction)
                        matrix = view['world_to_camera']
                        world = (0.31, 0.0, -0.22, 1.0)
                        local_x = sum(matrix[0][i] * world[i] for i in range(4))
                        local_y = sum(matrix[1][i] * world[i] for i in range(4))
                        independently_projected = [
                            width / 2 + local_x * framing['pixels_per_unit'],
                            height / 2 - local_y * framing['pixels_per_unit'],
                        ]
                        for actual, expected in zip(record['pivot_px'], independently_projected):
                            self.assertTrue(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9))
                        self.assertEqual(record['cell_size'], list(framing['cell_size']))
                        self.assertEqual(record['fixture_status'], clip == 'short')

    def test_rejects_missing_duplicate_and_inconsistent_or_oversized_cells(self):
        framing, clips, cells, metadata = self.fixtures(4)
        missing = cells.copy()
        del missing[('short', 0, 'N')]
        with self.assertRaises(ValueError):
            pack_directional_sheet(framing, clips, missing, metadata)

        duplicate = cells.copy()
        duplicate[('extra', 0, 'N')] = cells[('short', 0, 'N')]
        with self.assertRaises(ValueError):
            pack_directional_sheet(framing, clips, duplicate, metadata)

        wrong_scale = metadata.copy()
        wrong_scale[('short', 0, 'N')] = dict(metadata[('short', 0, 'N')], pixels_per_unit=999)
        with self.assertRaises(ValueError):
            pack_directional_sheet(framing, clips, cells, wrong_scale)

        wrong_order = metadata.copy()
        wrong_order[('short', 0, 'N')] = dict(metadata[('short', 0, 'N')],
                                               view_order=['E', 'N', 'W', 'S'])
        with self.assertRaises(ValueError):
            pack_directional_sheet(framing, clips, cells, wrong_order)

        wrong_size = cells.copy()
        wrong_image = Image.new('RGBA', (38, 29), (1, 2, 3, 255))
        encoded = io.BytesIO()
        wrong_image.save(encoded, format='PNG')
        wrong_size[('short', 0, 'N')] = encoded.getvalue()
        with self.assertRaises(ValueError):
            pack_directional_sheet(framing, clips, wrong_size, metadata)

        # The sheet edge guard rejects a valid, complete inventory before it
        # allocates the full directional atlas.
        wide_framing = frame_turntable([[(0, 0, 0), (1, 1, 1)]], directions=8,
                                       width=2049, height=1)
        too_large, too_large_meta = {}, {}
        for view in wide_framing['views']:
            key = ('wide', 0, view['direction'])
            image = Image.new('RGBA', wide_framing['cell_size'], (1, 2, 3, 255))
            encoded = io.BytesIO()
            image.save(encoded, format='PNG')
            too_large[key] = encoded.getvalue()
            too_large_meta[key] = {'pixels_per_unit': wide_framing['pixels_per_unit'],
                'cell_size': wide_framing['cell_size'],
                'view_order': [v['direction'] for v in wide_framing['views']],
                'pivot_world': (0, 0, 0), 'fixture_status': True}
        with self.assertRaises(ValueError):
            pack_directional_sheet(wide_framing, {'wide': 1}, too_large, too_large_meta)

    def test_rejects_metadata_pivot_that_disagrees_with_projection(self):
        framing, clips, cells, metadata = self.fixtures(4)
        key = ('long', 2, 'W')
        metadata[key] = dict(metadata[key], pivot_px=[0, 0])
        with self.assertRaises(ValueError):
            pack_directional_sheet(framing, clips, cells, metadata)


if __name__ == '__main__':
    unittest.main()
