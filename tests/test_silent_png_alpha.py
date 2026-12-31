"""Acceptance tests for byte-preserving straight-alpha PNG masters."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

from PIL import Image
from PIL import ImageCms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video as video
import silent_png_sequence as sequence


class SilentPngAlphaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='silent-png-alpha-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'source'
        self.root.mkdir()
        self.destination = Path(self.temp.name) / 'published'
        # Distinct frame values include RGB under zero alpha. Those bytes are
        # meaningful source data and must survive publication unchanged.
        self.pixels = [
            [(240, 20, 10, 0), (10, 220, 30, 127), (30, 40, 230, 255),
             (80, 10, 240, 0), (120, 50, 80, 128), (90, 200, 11, 255)],
            [(210, 80, 5, 0), (90, 170, 40, 64), (5, 60, 210, 255),
             (21, 191, 77, 0), (44, 22, 189, 129), (190, 30, 110, 255)],
            [(190, 30, 90, 0), (20, 140, 180, 200), (220, 210, 10, 255),
             (70, 33, 155, 0), (55, 99, 222, 33), (17, 18, 19, 255)],
        ]
        self.paths, self.payloads = [], []
        for index, pixels in enumerate(self.pixels):
            relative = f'ordered/frame-{index}.png'
            path = self.root / relative
            path.parent.mkdir(exist_ok=True)
            image = Image.new('RGBA', (3, 2))
            image.putdata(pixels)
            image.save(path, format='PNG')
            self.paths.append(relative)
            self.payloads.append(path.read_bytes())

    def source(self):
        return sequence.build_rgba_source(
            self.root, self.paths, {'numerator': 24000, 'denominator': 1001},
            'synthetic', color='untagged-sdr')

    def test_reopens_three_frames_and_preserves_every_rgba_channel(self):
        source = self.source()
        manifest = sequence.publish_sequence(self.root, source, self.destination)

        self.assertEqual(manifest['source']['alpha'], 'straight')
        self.assertEqual(manifest['source']['precision'], 8)
        self.assertEqual(manifest['fps'], {'numerator': 24000, 'denominator': 1001})
        self.assertEqual([row['source_path'] for row in manifest['frames']], self.paths)
        self.assertEqual(manifest['frames'][2]['time'], {'numerator': 1001, 'denominator': 12000})
        for index, expected in enumerate(self.pixels):
            output = self.destination / 'frames' / f'{index:06d}.png'
            self.assertEqual(output.read_bytes(), self.payloads[index])
            with Image.open(output) as image:
                image.load()
                self.assertEqual(image.mode, 'RGBA')
                self.assertEqual(list(image.get_flattened_data()), expected)
            self.assertEqual(manifest['frames'][index]['sha256'],
                             hashlib.sha256(self.payloads[index]).hexdigest())
        self.assertEqual(json.loads((self.destination / 'manifest.json').read_text()), manifest)

    def test_video_source_builder_keeps_opaque_contract(self):
        with self.assertRaises(ValueError):
            video.build_source(self.root, self.paths,
                               {'numerator': 24, 'denominator': 1}, 'synthetic')

    def test_rejects_changed_bytes_after_admission(self):
        source = self.source()
        (self.root / self.paths[1]).write_bytes(self.payloads[0])
        with self.assertRaises(ValueError):
            sequence.publish_sequence(self.root, source, self.destination)
        self.assertFalse(self.destination.exists())

    def test_rejects_frame_changed_during_publication(self):
        source = self.source()
        original_write = sequence._write_bytes
        calls = 0

        def mutate_after_first_copy(directory, name, payload):
            nonlocal calls
            calls += 1
            result = original_write(directory, name, payload)
            if calls == 1:
                (self.root / self.paths[1]).write_bytes(self.payloads[0])
            return result

        with patch.object(sequence, '_write_bytes', side_effect=mutate_after_first_copy):
            with self.assertRaises(ValueError):
                sequence.publish_sequence(self.root, source, self.destination)
        self.assertFalse(self.destination.exists())

    def test_rejects_mislabeled_precision_and_unsupported_color(self):
        source = self.source()
        source['precision'] = 16
        with self.assertRaises(ValueError):
            sequence.publish_sequence(self.root, source, self.destination)

        with self.assertRaises(ValueError):
            sequence.build_rgba_source(
                self.root, self.paths, {'numerator': 24, 'denominator': 1},
                'synthetic', color='scene-linear-hdr')

    def test_rejects_actual_sixteen_bit_ihdr_precision(self):
        path = self.root / self.paths[0]
        data = bytearray(path.read_bytes())
        self.assertEqual(data[12:16], b'IHDR')
        data[24] = 16
        data[29:33] = struct.pack('>I', zlib.crc32(data[12:29]) & 0xffffffff)
        path.write_bytes(data)
        with self.assertRaises(ValueError):
            self.source()

    def test_rejects_unsupported_hdr_png_color_declaration(self):
        path = self.root / self.paths[0]
        data = path.read_bytes()
        # cICP declares Rec. 2020 / PQ transfer characteristics, outside this
        # sequence path's explicitly SDR, byte-preserving color contract.
        payload = bytes((9, 16, 0, 1))
        chunk = (struct.pack('>I', len(payload)) + b'cICP' + payload +
                 struct.pack('>I', zlib.crc32(b'cICP' + payload) & 0xffffffff))
        idat = data.index(b'IDAT') - 4
        path.write_bytes(data[:idat] + chunk + data[idat:])
        with self.assertRaises(ValueError):
            self.source()

    def test_icc_profile_is_checked_against_rgba_pixels_between_probes(self):
        path = self.root / self.paths[0]
        image = Image.new('RGBA', (3, 2), (15, 30, 45, 255))
        # The value 8 is between the profile check's 15-step grid values.
        # Keep it under zero alpha to cover straight-alpha RGB preservation.
        image.putpixel((1, 1), (8, 8, 8, 0))
        image.save(path, format='PNG')
        data = path.read_bytes()
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        payload = b'sRGB profile\x00\x00' + zlib.compress(profile)
        body = b'iCCP' + payload
        chunk = struct.pack('>I', len(payload)) + body + struct.pack(
            '>I', zlib.crc32(body) & 0xffffffff)
        idat = data.index(b'IDAT') - 4
        path.write_bytes(data[:idat] + chunk + data[idat:])

        def matches(colors, transform):
            return all(pixel != (8, 8, 8) for pixel in colors.get_flattened_data())

        with patch.object(video, '_colors_match', side_effect=matches):
            with self.assertRaisesRegex(ValueError, 'not sRGB'):
                sequence.build_rgba_source(
                    self.root, [self.paths[0]], {'numerator': 24, 'denominator': 1},
                    'synthetic', color='srgb')

    def test_rejects_inconsistent_dimensions(self):
        image = Image.new('RGBA', (4, 2), (1, 2, 3, 4))
        image.save(self.root / self.paths[1])
        with self.assertRaises(ValueError):
            self.source()

    def test_rejects_palette_transparency_and_multiple_images(self):
        path = self.root / self.paths[0]
        palette = Image.new('P', (3, 2))
        palette.putpalette([0, 0, 0] * 256)
        palette.info['transparency'] = 0
        palette.save(path)
        with self.assertRaises(ValueError):
            self.source()

        animated = Image.new('RGBA', (3, 2), (1, 2, 3, 4))
        second = Image.new('RGBA', (3, 2), (5, 6, 7, 8))
        animated.save(path, save_all=True, append_images=[second], duration=10, loop=0)
        with self.assertRaises(ValueError):
            self.source()

    def test_requires_explicit_ordered_paths_and_rational_timing(self):
        with self.assertRaises(ValueError):
            sequence.build_rgba_source(self.root, set(self.paths),
                                       {'numerator': 24, 'denominator': 1}, 'origin')
        with self.assertRaises(ValueError):
            sequence.build_rgba_source(self.root, self.paths,
                                       {'numerator': 24, 'denominator': 0}, 'origin')


if __name__ == '__main__':
    unittest.main()
