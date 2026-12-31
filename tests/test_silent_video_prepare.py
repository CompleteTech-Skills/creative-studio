"""End-to-end contracts for bounded silent-frame preparation."""
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video
import silent_video_prepare as prepare


class SilentVideoPrepareTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='silent-prepare-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'input'
        self.root.mkdir()
        self.destination = Path(self.temp.name) / 'prepared'
        self.paths = ['first.png', 'second.png']
        for name, base in zip(self.paths, ((10, 10, 10), (20, 20, 20))):
            image = Image.new('RGB', (8, 6), base)
            image.paste((240, 20, 30), (0, 0, 2, 6))
            image.paste((20, 230, 40), (2, 0, 6, 6))
            image.paste((30, 40, 240), (6, 0, 8, 6))
            image.putpixel((3, 3), base)
            image.save(self.root / name)
        self.source = silent_video.build_source(
            self.root, self.paths,
            fps={'numerator': 24, 'denominator': 1}, origin='synthetic')

    def test_crop_and_rate_conversion_keep_markers_and_mapping(self):
        result = prepare.prepare_source(
            self.source, self.root, self.destination, output_size=(6, 6),
            operation='fill', output_fps={'numerator': 48, 'denominator': 1},
            policy='floor')
        self.assertEqual(result['source_indices'], [0, 0, 1, 1])
        self.assertEqual(result['output_count'], 4)
        self.assertEqual(result['geometry'][0]['resize']['source_rect'], [1, 0, 7, 6])
        frame = result['source']['frames'][0]
        with Image.open(self.destination / frame['path']) as output:
            output.load()
            self.assertEqual(output.size, (6, 6))
            self.assertEqual(output.getpixel((2, 3)), (10, 10, 10))
            self.assertEqual(output.getpixel((0, 3)), (240, 20, 30))
            self.assertEqual(output.getpixel((5, 3)), (30, 40, 240))

    def test_repeated_frames_get_distinct_contiguous_inventory_paths(self):
        result = prepare.prepare_source(
            self.source, self.root, self.destination, output_size=(6, 6),
            operation='fill', output_fps={'numerator': 48, 'denominator': 1},
            policy='floor')
        frames = result['source']['frames']
        self.assertEqual([frame['index'] for frame in frames], list(range(4)))
        self.assertEqual(len({frame['path'] for frame in frames}), 4)
        self.assertEqual([Path(frame['path']).name for frame in frames],
                         [f'frame-{index:06d}.png' for index in range(4)])
        self.assertEqual([frame['sha256'] for frame in frames[:2]],
                         [frames[0]['sha256']] * 2)
        self.assertIs(silent_video.validate_source(result['source']), result['source'])

    def test_stale_source_bytes_are_rejected_without_publication(self):
        original = (self.root / self.paths[0]).read_bytes()
        stale = original[:-1] + bytes((original[-1] ^ 1,))
        self.assertEqual(len(original), len(stale))
        (self.root / self.paths[0]).write_bytes(stale)
        with self.assertRaisesRegex(ValueError, 'stale|changed|hash'):
            prepare.prepare_source(self.source, self.root, self.destination,
                                   output_size=(6, 6), operation='fill')
        self.assertFalse(self.destination.exists())

    def test_cancellation_leaves_no_published_destination(self):
        calls = 0

        def cancel():
            nonlocal calls
            calls += 1
            return calls >= 2

        with self.assertRaisesRegex(ValueError, 'cancel'):
            prepare.prepare_source(self.source, self.root, self.destination,
                                   output_size=(6, 6), operation='fill', cancel=cancel)
        self.assertFalse(self.destination.exists())

    def test_existing_destination_is_never_replaced(self):
        self.destination.mkdir()
        sentinel = self.destination / 'keep.txt'
        sentinel.write_text('existing', encoding='utf-8')
        with self.assertRaises((FileExistsError, ValueError)):
            prepare.prepare_source(self.source, self.root, self.destination,
                                   output_size=(6, 6), operation='fill')
        self.assertEqual(sentinel.read_text(encoding='utf-8'), 'existing')
        self.assertEqual(list(self.destination.iterdir()), [sentinel])


if __name__ == '__main__':
    unittest.main()
