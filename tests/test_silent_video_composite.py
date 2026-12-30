"""Opt-in preparation of transparent PNG frames for silent video."""
import hashlib
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video
import silent_video_composite as composite

FPS = {'numerator': 30000, 'denominator': 1001}


def png(mode, pixels, size=(2, 2)):
    image = Image.new(mode, size)
    image.putdata(pixels)
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


def chunk(kind, value):
    return (struct.pack('>I', len(value)) + kind + value +
            struct.pack('>I', zlib.crc32(kind + value)))


def with_chunk(data, kind, value):
    return data[:33] + chunk(kind, value) + data[33:]


class SilentVideoCompositeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / 'source'
        self.source.mkdir()
        self.destination = self.root / 'prepared'

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, name, data):
        (self.source / name).write_bytes(data)
        return name

    def prepare(self, names, background=(0, 0, 0)):
        return composite.prepare_transparent_frames(
            self.source, names, self.destination, background)

    def output_pixels(self, record, index=0):
        path = self.destination / record['frames'][index]['output_path']
        with Image.open(path) as image:
            self.assertEqual(image.mode, 'RGB')
            return list(image.getdata())

    def test_zero_alpha_hidden_rgb_uses_background(self):
        source_bytes = png('RGBA', [(255, 17, 99, 0)] * 4)
        name = self.write('in.png', source_bytes)
        record = self.prepare([name], (12, 34, 56))
        self.assertEqual(self.output_pixels(record), [(12, 34, 56)] * 4)
        frame = record['frames'][0]
        self.assertEqual(frame['source_sha256'], hashlib.sha256(source_bytes).hexdigest())
        output = (self.destination / frame['output_path']).read_bytes()
        self.assertEqual(frame['output_sha256'], hashlib.sha256(output).hexdigest())
        self.assertEqual(record['background_srgb'], [12, 34, 56])
        self.assertEqual(record['alpha_convention'], 'straight')
        self.assertEqual(record['conversion'], 'srgb-to-linear-composite-to-srgb')

    def test_half_white_over_black_is_composited_in_linear_light(self):
        name = self.write('in.png', png('RGBA', [(255, 255, 255, 128)] * 4))
        record = self.prepare([name])
        self.assertEqual(self.output_pixels(record), [(188, 188, 188)] * 4)

    def test_fully_opaque_pixels_are_preserved_and_result_builds_at_original_rate(self):
        pixels = [(230, 17, 80, 255)] * 4
        name = self.write('in.png', png('RGBA', pixels))
        record = self.prepare([name], (2, 3, 4))
        self.assertEqual(self.output_pixels(record), [(230, 17, 80)] * 4)
        paths = [frame['output_path'] for frame in record['frames']]
        source = silent_video.build_source(self.destination, paths, FPS)
        self.assertEqual(source['fps'], FPS)
        self.assertEqual(source['alpha'], 'opaque')

    def test_conflicting_color_metadata_is_rejected_before_publication(self):
        data = with_chunk(png('RGBA', [(1, 2, 3, 255)] * 4), b'sRGB', b'\x04')
        name = self.write('in.png', data)
        with self.assertRaisesRegex(ValueError, 'sRGB'):
            self.prepare([name])
        self.assertFalse(self.destination.exists())

    def test_background_is_required(self):
        name = self.write('in.png', png('RGBA', [(1, 2, 3, 0)] * 4))
        with self.assertRaises(TypeError):
            composite.prepare_transparent_frames(self.source, [name], self.destination)
        self.assertFalse(self.destination.exists())

    def test_failure_after_a_valid_frame_removes_the_partial_destination(self):
        good = self.write('good.png', png('RGBA', [(255, 255, 255, 128)] * 4))
        bad = self.write('bad.png', b'not a png')
        with self.assertRaises(ValueError):
            self.prepare([good, bad])
        self.assertFalse(self.destination.exists())

    def test_duplicate_ihdr_is_rejected_and_staged_frames_are_removed(self):
        good = self.write('good.png', png('RGBA', [(255, 255, 255, 128)] * 4))
        for depth in (8, 16):
            with self.subTest(depth=depth):
                self.destination = self.root / f'prepared-{depth}'
                header = struct.pack('>IIBBBBB', 2, 2, depth, 6, 0, 0, 0)
                row = b'\0' + (b'\xff' * (2 * 4 * (depth // 8)))
                data = (b'\x89PNG\r\n\x1a\n' +
                        chunk(b'IHDR', struct.pack('>IIBBBBB', 2, 2, 8, 6, 0, 0, 0)) +
                        chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(row * 2)) +
                        chunk(b'IEND', b''))
                bad = self.write('bad.png', data)
                with self.assertRaisesRegex(ValueError, 'more than one IHDR'):
                    self.prepare([good, bad])
                self.assertFalse(self.destination.exists())
                self.assertEqual(list(self.root.glob('.silent-composite-*')), [])

    def test_normal_source_builder_still_rejects_transparent_input(self):
        name = self.write('in.png', png('RGBA', [(1, 2, 3, 127)] * 4))
        with self.assertRaisesRegex(ValueError, 'transparency|nonopaque'):
            silent_video.build_source(self.source, [name], FPS)

    def test_transparent_preparation_guide_is_linked_from_silent_video_docs(self):
        repository = Path(__file__).resolve().parents[1]
        skill = (repository / 'SKILL.md').read_text(encoding='utf-8')
        silent_video_guide = (repository / 'references' / 'silent-video.md').read_text(encoding='utf-8')
        link = 'references/silent-video-composite.md'
        self.assertIn(link, skill)
        self.assertIn('(silent-video-composite.md)', silent_video_guide)


if __name__ == '__main__':
    unittest.main()
