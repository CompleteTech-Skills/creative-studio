"""Synthetic acceptance tests for silent-video stills and contact sheets."""
import sys
from pathlib import Path
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video
import silent_video_stills as stills


class SilentVideoStillsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='silent-stills-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'frames'
        self.root.mkdir()
        self.colors = [(230, 20, 30), (20, 210, 40), (30, 40, 220)]
        self.paths = []
        for index, color in enumerate(self.colors):
            name = f'frame-{index}.png'
            Image.new('RGB', (32, 20), color).save(self.root / name)
            self.paths.append(name)
        self.source = silent_video.build_source(
            self.root, self.paths,
            fps={'numerator': 30000, 'denominator': 1001}, origin='synthetic')

    def generate(self, **kwargs):
        destination = Path(self.temp.name) / 'stills'
        result = stills.generate_stills(self.source, self.root, destination, **kwargs)
        return destination, result

    def test_poster_and_bounded_sheet_preserve_source_order_and_exact_timing(self):
        destination, result = self.generate(poster_index=1,
                                            shot_boundary_indices=(0, 2),
                                            max_sheet_frames=3)
        self.assertEqual(set(path.name for path in destination.iterdir()),
                         {'poster.png', 'contact-sheet.png'})
        with Image.open(destination / 'poster.png') as poster:
            poster.load()
            self.assertEqual(poster.size, (32, 20))
            self.assertEqual(poster.getpixel((10, 10)), self.colors[1])
        with Image.open(destination / 'contact-sheet.png') as sheet:
            sheet.load()
            self.assertGreaterEqual(sheet.width, 32)
            self.assertGreaterEqual(sheet.height, 20)
            # The first source thumbnail keeps its 32:20 image ratio inside
            # the grid cell; the contact sheet itself has its own grid ratio.
            self.assertEqual(sheet.getpixel((10, 4)), self.colors[0])
            self.assertEqual(sheet.getpixel((249, 153)), self.colors[0])
        self.assertEqual(result['labels'], [
            {'index': 0, 'time': '0 s'},
            {'index': 2, 'time': '1001/15000 s'},
        ])
        self.assertEqual(result['frame_count'], 2)

    def test_single_frame_produces_real_poster_and_sheet(self):
        one = silent_video.build_source(
            self.root, [self.paths[0]],
            fps={'numerator': 24000, 'denominator': 1001}, origin='synthetic')
        destination = Path(self.temp.name) / 'one'
        result = stills.generate_stills(one, self.root, destination)
        with Image.open(destination / 'poster.png') as poster:
            poster.load()
            self.assertEqual(poster.getpixel((10, 10)), self.colors[0])
        with Image.open(destination / 'contact-sheet.png') as sheet:
            sheet.load()
            self.assertGreaterEqual(sheet.width, 32)
            self.assertGreaterEqual(sheet.height, 20)
        self.assertEqual(result['labels'], [{'index': 0, 'time': '0 s'}])
        self.assertEqual(result['frame_count'], 1)

    def test_changed_or_swapped_frame_bytes_are_rejected_before_publication(self):
        # Keep each PNG valid and the same byte length so hash verification is
        # the decisive check rather than a decoder or size failure.
        original = (self.root / self.paths[0]).read_bytes()
        replacement = (self.root / self.paths[1]).read_bytes()
        self.assertEqual(len(original), len(replacement))
        (self.root / self.paths[0]).write_bytes(replacement)
        destination = Path(self.temp.name) / 'tampered'
        with self.assertRaisesRegex(ValueError, 'stale|changed|hash'):
            stills.generate_stills(self.source, self.root, destination)
        self.assertFalse(destination.exists())

    def test_invalid_poster_and_shot_boundary_indices_are_rejected(self):
        for kwargs in ({'poster_index': -1}, {'poster_index': 3},
                       {'shot_boundary_indices': (-1,)},
                       {'shot_boundary_indices': (3,)},
                       {'shot_boundary_indices': (2, 0)}):
            with self.subTest(kwargs=kwargs):
                destination = Path(self.temp.name) / ('bad-' + str(len(list(Path(self.temp.name).iterdir()))))
                with self.assertRaises(ValueError):
                    stills.generate_stills(self.source, self.root, destination, **kwargs)
                self.assertFalse(destination.exists())

    def test_sheet_limit_and_existing_destination_fail_before_publication(self):
        destination = Path(self.temp.name) / 'too-small'
        with self.assertRaises(ValueError):
            stills.generate_stills(self.source, self.root, destination,
                                   max_sheet_frames=2)
        self.assertFalse(destination.exists())

        occupied = Path(self.temp.name) / 'occupied'
        occupied.mkdir()
        marker = occupied / 'keep.txt'
        marker.write_text('keep', encoding='utf-8')
        with self.assertRaises(ValueError):
            stills.generate_stills(self.source, self.root, occupied)
        self.assertEqual(marker.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
