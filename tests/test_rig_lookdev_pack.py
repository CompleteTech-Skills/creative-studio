import argparse
import builtins
import errno
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / 'scripts'
SCRIPT = SCRIPTS_DIR / 'lookdev_pack.py'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import lookdev_pack
from lookdev_textures import Limits
from rig_errors import RigError


def png(path, values, mode=None):
    Image.fromarray(np.array(values, dtype=np.uint8), mode=mode).save(path)


def chunk(kind, payload):
    return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', zlib.crc32(kind + payload) & 0xffffffff)


def png16(path, values, color_type):
    array = np.array(values, dtype='>u2')
    height, width = array.shape[:2]
    raw = b''.join(b'\x00' + row.tobytes() for row in array)
    header = struct.pack('>IIBBBBB', width, height, 16, color_type, 0, 0, 0)
    data = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')
    Path(path).write_bytes(data)


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


class PackTests(unittest.TestCase):
    def test_compressed_png_metadata_rejected_before_decoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); src = root/'source.png'; out = root/'out.png'
            png(src, [[[10, 20, 30]]], mode='RGB')
            original = src.read_bytes()
            compressed = zlib.compress(b'x' * (512 * 1024))
            chunks = (chunk(b'zTXt', b'comment\0\0' + compressed),
                      chunk(b'iCCP', b'profile\0\0' + compressed),
                      chunk(b'iTXt', b'comment\0\1\0\0\0' + compressed))
            for metadata in chunks:
                for position in (33, len(original) - 12):
                    with self.subTest(kind=metadata[4:8], position=position):
                        src.write_bytes(original[:position] + metadata + original[position:])
                        for command in (('pack-orm', '--occlusion', src),
                                        ('convert-normal', '--input', src, '--direction', 'directx-to-opengl')):
                            result = run(*command, '--max-working-bytes', '65536', '--output', out)
                            self.assertNotEqual(result.returncode, 0)
                            self.assertEqual(json.loads(result.stderr)['error']['code'], 'TEXTURE_LIMIT')
                            self.assertFalse(out.exists())
            text = chunk(b'iTXt', b'comment\0\0\0\0\0hello')
            src.write_bytes(original[:33] + text + original[33:])
            result = run('convert-normal', '--input', src, '--direction', 'directx-to-opengl', '--output', out)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_text_budget_before_image_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.png'
            png(src, [[[10, 20, 30]]])
            original = src.read_bytes()
            mixed = b'x' * (256 * 1024) + '😀'.encode()
            for metadata in (chunk(b'iTXt', b'comment\0\0\0\0\0' + mixed),
                             chunk(b'tEXt', b'comment\0' + b'x' * (256 * 1024))):
                for position in (33, len(original) - 12):
                    src.write_bytes(original[:position] + metadata + original[position:])
                    with (self.subTest(kind=metadata[4:8], position=position),
                          mock.patch.object(Image, 'open', wraps=Image.open) as opened):
                        with self.assertRaises(RigError) as caught:
                            lookdev_pack.read_inputs({'roughness': src}, Limits(working_bytes=600 * 1024), 16384)
                        self.assertEqual(caught.exception.report['code'], 'TEXTURE_LIMIT')
                        opened.assert_not_called()

    def assert_metadata_limit(self, src, budget):
        self.assertLess(288 + 2 * src.stat().st_size, budget)
        with mock.patch.object(Image, 'open', wraps=Image.open) as opened:
            with self.assertRaises(RigError) as caught:
                lookdev_pack.read_inputs({'normal': src}, Limits(working_bytes=budget), 16384)
            self.assertEqual(caught.exception.report['code'], 'TEXTURE_LIMIT')
            opened.assert_not_called()

    def test_exif_before_image_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.png'
            png(src, [[[10, 20, 30]]])
            original = src.read_bytes()
            metadata = chunk(b'eXIf', bytes(1024 * 1024))
            for position in (33, len(original) - 12):
                with self.subTest(position=position):
                    src.write_bytes(original[:position] + metadata + original[position:])
                    self.assert_metadata_limit(src, 2560 * 1024)
                    self.assert_metadata_limit(src, 3584 * 1024)

    def test_webp_before_image_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.webp'
            for kind, options in ((b'VP8 ', {}), (b'VP8L', {'lossless': True}),
                                  (b'VP8X', {'xmp': b'metadata'})):
                with self.subTest(kind=kind):
                    Image.new('RGB', (128, 64)).save(src, **options)
                    self.assertEqual(src.read_bytes()[12:16], kind)
                    self.assert_metadata_limit(src, 1024 * 1024)
                    self.assertEqual(lookdev_pack.read_inputs({'normal': src}, Limits(), 128)[1:], (128, 64))
            for limits, resolution in ((Limits(pixels=8000), 128), (Limits(), 127),
                                       (Limits(working_bytes=3 * 1024 * 1024), 128)):
                with (self.subTest(limits=limits, resolution=resolution),
                      mock.patch.object(Image, 'open', wraps=Image.open) as opened):
                    with self.assertRaises(RigError) as caught:
                        lookdev_pack.read_inputs({'roughness': src, 'metallic': src}, limits, resolution)
                    self.assertEqual(caught.exception.report['code'], 'TEXTURE_LIMIT')
                    opened.assert_not_called()

    def test_webp_metadata_budget_and_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.webp'
            out = Path(tmp) / 'out.png'
            Image.new('RGB', (1, 1), (10, 20, 30)).save(src, lossless=True, xmp=b'x' * 65536)
            self.assert_metadata_limit(src, 160 * 1024)
            result = run('convert-normal', '--input', src, '--direction', 'directx-to-opengl',
                         '--output', out)
            self.assertEqual(result.returncode, 0, result.stderr)
            with Image.open(out) as image:
                self.assertEqual(image.getpixel((0, 0)), (10, 235, 30, 255))

    def test_unsupported_format_before_image_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.png'
            Image.new('RGB', (1, 1)).save(src, format='BMP')
            with mock.patch.object(Image, 'open', wraps=Image.open) as opened:
                with self.assertRaises(RigError) as caught:
                    lookdev_pack.read_inputs({'normal': src}, Limits(), 128)
                self.assertEqual(caught.exception.report['code'], 'TEXTURE_FORMAT')
                opened.assert_not_called()

    def test_png_verification_ids_before_image_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.png'
            png(src, [[[10, 20, 30]]])
            original = src.read_bytes()
            for kind, position in ((b'IDAT', 33), (b'aAAa', len(original) - 12)):
                with self.subTest(kind=kind):
                    src.write_bytes(original[:position] + chunk(kind, b'') * 10000 + original[position:])
                    self.assert_metadata_limit(src, 256 * 1024)

    def test_png_join_buffer_before_image_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.png'
            png(src, [[[10, 20, 30]]])
            original = src.read_bytes()
            mib = 1024 * 1024
            for kind, budget in ((b'aaAa', 7 * mib), (b'aAAa', 5 * mib)):
                with self.subTest(kind=kind):
                    src.write_bytes(original[:33] + chunk(kind, bytes(2 * mib)) + original[33:])
                    self.assert_metadata_limit(src, budget)

    def test_private_png_chunks_before_image_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.png'
            png(src, [[[10, 20, 30]]])
            original = src.read_bytes()
            for position in (33, len(original) - 12):
                with self.subTest(position=position):
                    src.write_bytes(original[:position] + chunk(b'aaAa', b'') * 10000 + original[position:])
                    self.assert_metadata_limit(src, 256 * 1024)

    def test_jpeg_with_aggregate_encoded_limit_above_one_gib(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.jpg'
            Image.new('RGB', (1, 1), (60, 90, 120)).save(src)
            with Image.open(src) as image:
                red, green, blue = image.getpixel((0, 0))
            for command, expected in (
                (('pack-orm', '--roughness', src), (255, red, 0, 255)),
                (('convert-normal', '--input', src, '--direction', 'directx-to-opengl'),
                 (red, 255 - green, blue, 255)),
            ):
                with self.subTest(command=command[0]):
                    out = Path(tmp) / (command[0] + '.png')
                    result = run(*command, '--max-encoded-bytes', '1073741825', '--output', out)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    with Image.open(out) as image:
                        self.assertEqual(image.getpixel((0, 0)), expected)

    def test_jpeg_segments_before_image_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.jpg'
            Image.new('RGB', (1, 1)).save(src)
            original = src.read_bytes()
            for marker in (b'\xff\xfe', b'\xff\xe3', b'\xff\xef'):
                with self.subTest(marker=marker):
                    segment = marker + b'\x00\x03x'
                    src.write_bytes(original[:2] + segment * 10000 + original[2:])
                    self.assert_metadata_limit(src, 128 * 1024)

    def test_jpeg_frame_components_before_image_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.jpg'
            Image.new('RGB', (1, 1)).save(src)
            original = src.read_bytes()
            start = original.index(b'\xff\xc0')
            end = start + 2 + int.from_bytes(original[start + 2:start + 4], 'big')
            frame = original[start:end]
            src.write_bytes(original[:start] + frame * 1000 + original[end:])
            self.assert_metadata_limit(src, 64 * 1024)

    def test_jpeg_metadata_follows_segment_lengths(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.jpg'
            Image.new('RGB', (1, 1)).save(src)
            original = src.read_bytes()
            payload = b'\xff\xfe\x00\x03x' * 100
            comment = b'\xff\xff\xfe' + struct.pack('>H', len(payload) + 2) + payload
            src.write_bytes(original[:2] + comment + original[2:])
            limits = Limits(working_bytes=16 * 1024)
            self.assertEqual(lookdev_pack.read_inputs({'normal': src}, limits, 16384)[1:], (1, 1))

    def test_text_budget_accumulates_across_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.png'
            png(src, [[42]])
            original = src.read_bytes()
            text = chunk(b'iTXt', b'comment\0\0\0\0\0' + b'x' * 4096)
            src.write_bytes(original[:33] + text + original[33:])
            limits = Limits(working_bytes=96 * 1024)
            lookdev_pack.read_inputs({'roughness': src}, limits, 16384)
            with self.assertRaises(RigError) as caught:
                lookdev_pack.read_inputs({'roughness': src, 'metallic': src}, limits, 16384)
            self.assertEqual(caught.exception.report['code'], 'TEXTURE_LIMIT')

    def test_orm_rejects_low_depth_grayscale(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'gray.png'
            for depth in (1, 2, 4):
                with self.subTest(depth=depth):
                    out = Path(tmp) / f'out-{depth}.png'
                    header = struct.pack('>IIBBBBB', 1, 1, depth, 0, 0, 0, 0)
                    raw = bytes([0, 1 << (8 - depth)])
                    src.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
                                    + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))
                    result = run('pack-orm', '--roughness', src, '--output', out)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(json.loads(result.stderr)['error']['code'], 'TEXTURE_FORMAT')
                    self.assertFalse(out.exists())

    def test_orm_requires_red_or_grayscale(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.jpg'
            out = Path(tmp) / 'out.png'
            Image.new('CMYK', (1, 1), (10, 20, 30, 40)).save(src)
            result = run('pack-orm', '--roughness', src, '--output', out)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(json.loads(result.stderr)['error']['code'], 'TEXTURE_FORMAT')
            self.assertFalse(out.exists())

            rgb = Path(tmp) / 'rgb.png'
            png(rgb, [[[19, 83, 201]]])
            result = run('pack-orm', '--roughness', rgb, '--output', out)
            self.assertEqual(result.returncode, 0, result.stderr)
            with Image.open(out) as image:
                self.assertEqual(image.getpixel((0, 0)), (255, 19, 0, 255))

    def test_normal_rejects_cmyk_jpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); src = root/'source.jpg'; out = root/'out.png'
            Image.new('CMYK', (1, 1), (10, 20, 30, 40)).save(src)
            result = run('convert-normal', '--input', src, '--direction', 'directx-to-opengl', '--output', out)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(json.loads(result.stderr)['error']['code'], 'TEXTURE_FORMAT')
            self.assertFalse(out.exists())

    def test_orm_channels_defaults_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); a = root/'a.png'; b = root/'b.png'; out = root/'out.png'
            png(a, [[0, 128], [255, 31]]); png(b, [[5, 7], [9, 11]])
            result = run('pack-orm', '--occlusion', a, '--metallic', b, '--output', out)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(np.array(Image.open(out)).tolist(), [[[0,255,5,255],[128,255,7,255]],[[255,255,9,255],[31,255,11,255]]])
            receipt = json.loads(result.stdout)
            self.assertEqual(receipt['sources']['occlusion']['sha256'], hashlib.sha256(a.read_bytes()).hexdigest())
            self.assertEqual(receipt['sha256'], hashlib.sha256(out.read_bytes()).hexdigest())
            self.assertEqual(receipt['sources']['roughness']['default'], 1.0)

    def test_aggregate_budget_and_remaining_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); a = root/'a.png'; b = root/'b.png'; out = root/'out.png'
            png(a, [[10, 20], [30, 40]]); png(b, [[50, 60], [70, 80]])
            single = run('pack-orm', '--roughness', a, '--max-working-bytes', '1500', '--output', out)
            self.assertEqual(single.returncode, 0, single.stderr)
            self.assertEqual(np.array(Image.open(out)).tolist(), [[[255,10,0,255],[255,20,0,255]],[[255,30,0,255],[255,40,0,255]]])
            out.unlink()
            combined = run('pack-orm', '--roughness', a, '--metallic', b, '--max-working-bytes', '1500', '--output', out)
            self.assertNotEqual(combined.returncode, 0)
            self.assertIn('Aggregate working-set', combined.stderr)
            self.assertFalse(out.exists())
            too_large = run('pack-orm', '--roughness', a, '--max-resolution', '1', '--output', out)
            self.assertNotEqual(too_large.returncode, 0)
            self.assertFalse(out.exists())

    def test_normal_round_trip_and_orientation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); src = root/'src.png'; mid = root/'mid.png'; out = root/'out.png'
            values = [[[1, 0, 3, 4], [250, 127, 99, 8]], [[23, 255, 123, 64], [0, 128, 255, 255]]]
            png(src, values)
            first = run('convert-normal', '--input', src, '--direction', 'directx-to-opengl', '--output', mid)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(json.loads(first.stdout)['orientation'], 'opengl-positive-y')
            expected = np.array(values, dtype=np.uint8); expected[:,:,1] = 255 - expected[:,:,1]
            np.testing.assert_array_equal(np.array(Image.open(mid)), expected)
            second = run('convert-normal', '--input', mid, '--direction', 'opengl-to-directx', '--output', out)
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(json.loads(second.stdout)['orientation'], 'directx-negative-y')
            np.testing.assert_array_equal(np.array(Image.open(out)), np.array(values, dtype=np.uint8))

    def test_failures_do_not_write_or_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); a = root/'a.png'; b = root/'b.png'; normal = root/'n.png'; out = root/'out.png'
            png(a, [[1,2],[3,4]]); png(b, [[1]])
            png(normal, [[[128, 128, 255], [128, 200, 255]], [[128, 50, 255], [128, 0, 255]]], mode='RGB')
            for args in [('pack-orm','--occlusion',a,'--roughness',b), ('pack-orm','--occlusion',a,'--max-working-bytes','100'), ('pack-orm',)]:
                result = run(*args, '--output', out)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(out.exists())
            output_limit = run('convert-normal', '--input', normal, '--direction', 'directx-to-opengl',
                               '--max-output-bytes', '1', '--output', out)
            self.assertNotEqual(output_limit.returncode, 0)
            self.assertEqual(json.loads(output_limit.stderr)['error']['code'], 'TEXTURE_LIMIT')
            self.assertIn('output budget', output_limit.stderr)
            self.assertFalse(out.exists())
            out.write_bytes(b'keep')
            result = run('pack-orm', '--occlusion', a, '--output', out)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(out.read_bytes(), b'keep')

    def test_pack_orm_rejects_16bit_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); gray16 = root/'gray16.png'; rgb16 = root/'rgb16.png'
            # Adjacent 16-bit samples 0 and 1 differ only in the low bit and would collapse to 0 in 8-bit PNG.
            png16(gray16, [[0, 1]], color_type=0)
            png16(rgb16, [[[0, 0, 0], [1, 0, 0]]], color_type=2)
            for idx, (flag, path) in enumerate((('--roughness', gray16), ('--occlusion', gray16), ('--metallic', rgb16))):
                out = root / f'out-{idx}.png'
                with self.subTest(flag=flag, path=path.name):
                    result = run('pack-orm', flag, path, '--output', out)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(json.loads(result.stderr)['error']['code'], 'TEXTURE_FORMAT')
                    self.assertFalse(out.exists())

    def test_convert_normal_requires_at_least_rgb_channels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); gray = root/'gray.png'; gray_alpha = root/'gray_alpha.png'; rgb = root/'rgb.png'
            png(gray, [[10, 10], [10, 10]], mode='L')
            png(gray_alpha, [[[10, 255], [10, 128]], [[10, 64], [10, 0]]], mode='LA')
            for idx, path in enumerate((gray, gray_alpha)):
                out = root / f'bad-{idx}.png'
                with self.subTest(path=path.name):
                    result = run('convert-normal', '--input', path, '--direction', 'directx-to-opengl', '--output', out)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(json.loads(result.stderr)['error']['code'], 'TEXTURE_FORMAT')
                    self.assertFalse(out.exists())
            out = root / 'rgb-out.png'
            rgb_values = [[[10, 20, 255], [30, 128, 255]], [[50, 255, 255], [70, 0, 255]]]
            png(rgb, rgb_values, mode='RGB')
            ok = run('convert-normal', '--input', rgb, '--direction', 'directx-to-opengl', '--output', out)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            expected = np.full((2, 2, 4), 255, dtype=np.uint8)
            expected[:, :, :3] = np.array(rgb_values, dtype=np.uint8)
            expected[:, :, 1] = 255 - expected[:, :, 1]
            np.testing.assert_array_equal(np.array(Image.open(out)), expected)

    def test_read_inputs_caps_reads_to_remaining_budgets(self):
        class CountingStream:
            def __init__(self, size, prefix=b''):
                self.size = size
                self.prefix = prefix
                self.offset = 0
                self.read_calls = []

            def read(self, amount=-1):
                self.read_calls.append(amount)
                remaining = self.size - self.offset
                take = remaining if amount is None or amount < 0 else min(amount, remaining)
                start, end = self.offset, self.offset + take
                self.offset = end
                chunk = self.prefix[start:end]
                if len(chunk) < take:
                    chunk += b'\x00' * (take - len(chunk))
                return chunk

            def __enter__(self): return self
            def __exit__(self, *exc): return False

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            small_2x2 = root/'small.png'
            small_4x4 = root/'four.png'
            png(small_2x2, [[10, 20], [30, 40]], mode='L')
            png(small_4x4, np.arange(16, dtype=np.uint8).reshape(4, 4), mode='L')
            small_2x2_bytes = small_2x2.read_bytes()
            small_4x4_bytes = small_4x4.read_bytes()

            # 1) 20 MiB input with 1 MiB working budget and default 64 MiB encoded limit must stop near 512 KiB.
            huge = CountingStream(20 * 1024 * 1024)
            with mock.patch.object(builtins, 'open', return_value=huge):
                with self.assertRaises(RigError) as caught:
                    lookdev_pack.read_inputs({'normal': 'huge.png'}, Limits(working_bytes=1048576), 16384)
            self.assertEqual(caught.exception.report['code'], 'TEXTURE_LIMIT')
            self.assertLessEqual(huge.offset, 1048576 // 2 + 1)

            # 2) Second input read is capped to the remaining aggregate encoded allowance + 1.
            first_stream = CountingStream(len(small_2x2_bytes), small_2x2_bytes)
            second_stream = CountingStream(10000)
            streams = {'first.png': first_stream, 'second.png': second_stream}
            encoded_cap = len(small_2x2_bytes) + 50
            with mock.patch.object(builtins, 'open', side_effect=lambda p, m='r': streams[p]):
                with self.assertRaises(RigError) as caught:
                    lookdev_pack.read_inputs({'occlusion': 'first.png', 'roughness': 'second.png'},
                                             Limits(encoded_bytes=encoded_cap), 16384)
            self.assertEqual(caught.exception.report['code'], 'TEXTURE_LIMIT')
            self.assertEqual(second_stream.offset, 51)

            # 3) Once first input dimensions are known, second input read is capped by remaining working budget.
            first_4x4 = CountingStream(len(small_4x4_bytes), small_4x4_bytes)
            second_4x4 = CountingStream(10000)
            streams_4x4 = {'a.png': first_4x4, 'b.png': second_4x4}
            # 4x4 with 2 inputs -> pixel_cost = 16 * (160*2 + 128) = 7168; leave 80 working bytes (= 40 encoded bytes).
            working_cap = (16 * (160 * 2 + 128) + 2 * len(small_4x4_bytes)
                           + lookdev_pack.metadata_cost(small_4x4_bytes) + 80)
            with mock.patch.object(builtins, 'open', side_effect=lambda p, m='r': streams_4x4[p]):
                with self.assertRaises(RigError) as caught:
                    lookdev_pack.read_inputs({'occlusion': 'a.png', 'roughness': 'b.png'},
                                             Limits(working_bytes=working_cap), 16384)
            self.assertEqual(caught.exception.report['code'], 'TEXTURE_LIMIT')
            self.assertEqual(second_4x4.offset, 41)

            # 4) If first input's dimensions already blow the 2-input working budget, second input is never opened.
            opened = []
            def open_only_first(p, m='r'):
                opened.append(p)
                return CountingStream(len(small_2x2_bytes), small_2x2_bytes)
            with mock.patch.object(builtins, 'open', side_effect=open_only_first):
                with self.assertRaises(RigError) as caught:
                    lookdev_pack.read_inputs({'occlusion': 'a.png', 'roughness': 'b.png'},
                                             Limits(working_bytes=1500), 16384)
            self.assertEqual(caught.exception.report['code'], 'TEXTURE_LIMIT')
            self.assertEqual(opened, ['a.png'])

    def test_output_flush_and_close_failures_remove_new_file_and_preserve_existing(self):
        real_open = builtins.open

        class FailingFlushRaw(io.RawIOBase):
            def __init__(self, real_file):
                self._real = real_file
            def writable(self): return True
            def write(self, data):
                raise OSError(errno.ENOSPC, 'No space left on device')
            def close(self):
                self._real.close()
                super().close()

        class FailingWriteAndClose:
            def __init__(self, real_file):
                self._real = real_file
                self.closed = False
            def __enter__(self): return self
            def __exit__(self, *exc):
                self.close()
                return False
            def write(self, data):
                raise OSError(errno.ENOSPC, 'No space left on device')
            def close(self):
                self._real.close()
                self.closed = True
                raise OSError(errno.EIO, 'Close failed after write error')

        def make_args(src, out):
            return argparse.Namespace(
                command='pack-orm', occlusion=str(src), roughness=None, metallic=None,
                output=str(out), max_resolution=16384, max_pixels=Limits.pixels,
                max_encoded_bytes=Limits.encoded_bytes, max_working_bytes=Limits.working_bytes,
                max_output_bytes=Limits.output_bytes,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); src = root/'src.png'; out = root/'out.png'
            png(src, [[10, 20], [30, 40]], mode='L')

            # 1) Buffered write succeeds, then flush fails on context exit (ENOSPC).
            def open_failing_flush(path, mode='r', *args, **kwargs):
                if mode == 'xb':
                    raw = real_open(path, 'xb', buffering=0)
                    return io.BufferedWriter(FailingFlushRaw(raw), buffer_size=65536)
                return real_open(path, mode, *args, **kwargs)

            with mock.patch.object(builtins, 'open', side_effect=open_failing_flush):
                with self.assertRaises(OSError):
                    lookdev_pack.execute(make_args(src, out))
            self.assertFalse(out.exists(), 'Failed flush left a partial output file behind')

            # A retry to the same path must now succeed.
            receipt = lookdev_pack.execute(make_args(src, out))
            self.assertTrue(out.exists())
            self.assertEqual(receipt['operation'], 'pack-orm')

            # 2) Pre-existing output is never removed when exclusive open fails.
            existing = root/'existing.png'
            existing.write_bytes(b'preserve-me')
            with self.assertRaises(FileExistsError):
                lookdev_pack.execute(make_args(src, existing))
            self.assertEqual(existing.read_bytes(), b'preserve-me')

            # 3) Write failure followed by close failure still removes the newly created file.
            out2 = root/'out2.png'
            def open_failing_both(path, mode='r', *args, **kwargs):
                if mode == 'xb':
                    return FailingWriteAndClose(real_open(path, 'xb'))
                return real_open(path, mode, *args, **kwargs)

            with mock.patch.object(builtins, 'open', side_effect=open_failing_both):
                with self.assertRaises(OSError):
                    lookdev_pack.execute(make_args(src, out2))
            self.assertFalse(out2.exists(), 'Close failure prevented cleanup of newly created output')

    def test_orm_resize_mixed_sizes_receipt_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            small = root / 'small.png'
            large = root / 'large.png'
            first = root / 'first.png'
            second = root / 'second.png'
            # Asymmetric ramps make channel swaps, gamma conversion and
            # incorrect resampling coordinates visible after reopening PNG.
            png(small, [[0, 64], [192, 255]], mode='L')
            png(large, [[9, 40, 80, 130], [20, 70, 120, 180],
                        [35, 90, 150, 210], [55, 110, 190, 240]], mode='L')
            args = ('pack-orm', '--occlusion', small, '--metallic', large,
                    '--width', '4', '--height', '4')
            a = run(*args, '--output', first)
            b = run(*args, '--output', second)
            self.assertEqual(a.returncode, 0, a.stderr)
            self.assertEqual(b.returncode, 0, b.stderr)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            receipt = json.loads(a.stdout)
            self.assertEqual(receipt['width'], 4)
            self.assertEqual(receipt['height'], 4)
            self.assertEqual(receipt['target_size'], [4, 4])
            self.assertEqual(receipt['filter'], 'bilinear-data')
            self.assertEqual(receipt['sources']['occlusion']['size'], [2, 2])
            self.assertEqual(receipt['sources']['metallic']['size'], [4, 4])
            self.assertEqual(receipt['sources']['occlusion']['sha256'], hashlib.sha256(small.read_bytes()).hexdigest())
            self.assertEqual(receipt['sources']['metallic']['sha256'], hashlib.sha256(large.read_bytes()).hexdigest())
            self.assertEqual(receipt['sources']['roughness']['default'], 1.0)
            with Image.open(first) as image:
                pixels = np.asarray(image).copy()
            self.assertEqual(pixels.shape, (4, 4, 4))
            np.testing.assert_array_equal(pixels[:, :, 1], np.full((4, 4), 255, dtype=np.uint8))
            np.testing.assert_array_equal(pixels[:, :, 2], np.array(Image.open(large)) )
            self.assertEqual(pixels[0, 0, 0], 0)
            self.assertEqual(pixels[-1, -1, 0], 255)
            self.assertEqual(pixels[1, 1, 0], 64)

    def test_orm_resize_downscale_and_invalid_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); src = root / 'source.png'; out = root / 'out.png'
            values = [[0, 20, 40, 60, 80, 100, 120, 140],
                      [15, 35, 55, 75, 95, 115, 135, 155],
                      [30, 50, 70, 90, 110, 130, 150, 170],
                      [45, 65, 85, 105, 125, 145, 165, 185]]
            png(src, values, mode='L')
            result = run('pack-orm', '--roughness', src, '--width', '2', '--height', '2', '--output', out)
            self.assertEqual(result.returncode, 0, result.stderr)
            with Image.open(out) as image:
                pixels = np.asarray(image).copy()
            self.assertEqual(pixels.shape, (2, 2, 4))
            self.assertEqual(pixels[0, 0, 1], 38)
            self.assertEqual(pixels[0, 1, 1], 118)
            self.assertEqual(pixels[1, 0, 1], 68)
            self.assertEqual(pixels[1, 1, 1], 148)
            for width, height in ((3, 2), (4, 0), (0, 4)):
                with self.subTest(width=width, height=height):
                    bad = root / f'bad-{width}-{height}.png'
                    result = run('pack-orm', '--roughness', src, '--width', str(width),
                                 '--height', str(height), '--output', bad)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(bad.exists())

    def test_orm_resize_working_set_refusal_precedes_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); src = root / 'source.png'; out = root / 'out.png'
            png(src, [[1, 2], [3, 4]], mode='L')
            args = argparse.Namespace(command='pack-orm', occlusion=str(src), roughness=None,
                metallic=None, width=8, height=8, output=str(out), max_resolution=16384,
                max_pixels=Limits.pixels, max_encoded_bytes=Limits.encoded_bytes,
                max_working_bytes=256, max_output_bytes=Limits.output_bytes)
            with mock.patch.object(lookdev_pack, 'decode_texture') as decoder:
                with self.assertRaises(RigError) as caught:
                    lookdev_pack.execute(args)
            self.assertEqual(caught.exception.report['code'], 'TEXTURE_LIMIT')
            decoder.assert_not_called()
            self.assertFalse(out.exists())


if __name__ == '__main__': unittest.main()
