"""Streamed GLB output and banded PNG/EXR checks against independent readers and hostile bytes."""
import binascii
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import tracemalloc
import unittest
from unittest import mock
import zlib

import numpy as np
from PIL import Image
from pygltflib import GLTF2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import streaming_media_io as module
from rig_errors import RigError
from rig_gltf import GltfBuilder, _export_geometry, read_gltf
from rig_import import load_character_model
from streaming_media_io import StreamingGlbBuilder, measure_array, verify_image
from test_rig_skinning import test_geometry as geometry_fixture

EXR_FIXTURES = ROOT / 'tests/fixtures/lookdev-textures'
MIB = 1024 ** 2


def peak_bytes(action):
    """Run action and return (result, peak traced allocation above the starting level)."""
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        result = action()
        return result, tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def refused(self, code, action, *args, **kwargs):
        with self.assertRaises(RigError) as caught:
            action(*args, **kwargs)
        self.assertEqual(caught.exception.report['code'], code, caught.exception)
        return caught.exception.report


class StreamingGlbTests(Case):
    def builder(self, **options):
        builder = StreamingGlbBuilder(**options)
        self.addCleanup(builder.close)
        return builder

    @staticmethod
    def fill(builder):
        """Odd-sized payloads force padding between views and at the end."""
        rng = np.random.default_rng(7)
        positions = rng.normal(size=(100_003, 3))
        builder.accessor(positions, 'VEC3', target=34962, bounds=True)
        builder.view(b'odd')
        builder.accessor(np.arange(300_009) % 65535, 'SCALAR', 5123, target=34963, bounds=True)
        builder.accessor(rng.normal(size=(5, 4, 4)), 'MAT4')
        builder.accessor([[1, 2, 3, 4]], 'VEC4', 5121)
        builder.view(b'tail!')

    def test_same_calls_write_the_same_bytes_as_the_in_memory_builder(self):
        plain, streamed = GltfBuilder(), self.builder()
        for name, builder in (('plain', plain), ('streamed', streamed)):
            self.fill(builder)
            builder.write(self.root / (name + '.glb'))
        payload = (self.root / 'streamed.glb').read_bytes()
        self.assertEqual(payload, (self.root / 'plain.glb').read_bytes())
        magic, version, total, json_length, json_kind = struct.unpack_from('<4sIIII', payload)
        binary_length, binary_kind = struct.unpack_from('<II', payload, 20 + json_length)
        self.assertEqual((magic, version, total), (b'glTF', 2, len(payload)))
        self.assertEqual((json_kind, binary_kind), (0x4E4F534A, 0x004E4942))
        self.assertEqual((json_length % 4, binary_length % 4), (0, 0))
        self.assertEqual(28 + json_length + binary_length, total)
        self.assertEqual({view['byteOffset'] % 4 for view in streamed.json['bufferViews']}, {0})

    def test_real_mesh_reads_back_through_rig_import_and_pygltflib(self):
        geometry = geometry_fixture()
        builder = self.builder()
        nodes = _export_geometry(builder, geometry)
        builder.json['scenes'] = [dict(nodes=list(nodes.values()))]
        path = self.root / 'mesh.glb'
        builder.write(path)
        imported = load_character_model(path).geometry
        self.assertEqual(len(imported.meshes), len(geometry.meshes))
        for actual, expected in zip(imported.meshes, geometry.meshes):
            np.testing.assert_allclose(actual.positions, expected.positions, atol=1e-6)
            np.testing.assert_array_equal(actual.triangles, expected.triangles)
        independent = GLTF2().load(str(path))
        accessor = independent.accessors[independent.meshes[0].primitives[0].attributes.POSITION]
        view = independent.bufferViews[accessor.bufferView]
        positions = np.frombuffer(independent.binary_blob(), '<f4', accessor.count * 3,
                                  view.byteOffset).reshape(-1, 3)
        np.testing.assert_array_equal(positions, geometry.meshes[0].positions.astype('<f4'))

    def test_block_iterables_match_whole_arrays(self):
        values = np.random.default_rng(3).normal(size=(1000, 3))
        whole, blocks = self.builder(), self.builder()
        whole.accessor(values, 'VEC3', bounds=True)
        whole.view(b'abcdefg')
        blocks.accessor_blocks((values[i:i + 7] for i in range(0, 1000, 7)), 'VEC3', bounds=True)
        blocks.view(iter([b'abc', bytearray(b'de'), memoryview(b'fg')]))
        for name, builder in (('whole', whole), ('blocks', blocks)):
            builder.write(self.root / (name + '.glb'))
        self.assertEqual((self.root / 'whole.glb').read_bytes(), (self.root / 'blocks.glb').read_bytes())

    def test_peak_memory_does_not_follow_payload_size_or_view_count(self):
        block = np.ones((MIB // 12, 3), '<f4')

        def build(views, blocks):
            with StreamingGlbBuilder() as builder:
                for _ in range(views):
                    builder.accessor_blocks((block for _ in range(blocks)), 'VEC3', bounds=True)
                builder.write(self.root / 'large.glb')

        # 96 MB each, as one view and as 96 views.
        for views, blocks in ((1, 96), (96, 1)):
            with self.subTest(views=views):
                _, peak = peak_bytes(lambda: build(views, blocks))
                self.assertGreater((self.root / 'large.glb').stat().st_size, 95 * MIB)
                self.assertLess(peak, 8 * MIB)
        document = read_gltf(self.root / 'large.glb')
        np.testing.assert_array_equal(document.accessor(95), block)

    def test_large_array_is_converted_in_blocks(self):
        values = np.ones((2 * MIB, 3), np.float64)  # 48 MiB in, 24 MiB out.
        with StreamingGlbBuilder() as builder:
            _, peak = peak_bytes(lambda: builder.accessor(values, 'VEC3', bounds=True))
        self.assertLess(peak, 6 * MIB)

    def test_refused_block_leaves_no_trace(self):
        clean, retried = self.builder(), self.builder()

        def broken():
            yield np.ones((4, 3))
            raise RuntimeError('source failed')

        for builder in (clean, retried):
            builder.view(b'first')
        good = np.ones((4, 3))
        self.refused('RIG_EXPORT_ACCESSOR', retried.accessor_blocks, [good, good * np.nan], 'VEC3')
        self.refused('RIG_EXPORT_ACCESSOR', retried.accessor_blocks, [good, good * 1e39], 'VEC3')
        self.refused('RIG_EXPORT_ACCESSOR', retried.accessor, np.array([1, 65536]), 'SCALAR', 5123)
        self.refused('RIG_EXPORT_ACCESSOR', retried.accessor, np.array([1, -1]), 'SCALAR', 5125)
        self.refused('RIG_EXPORT_ACCESSOR', retried.accessor, np.array([.5]), 'SCALAR', 5123)
        self.refused('STREAM_EMPTY', retried.accessor, np.empty((0, 3)), 'VEC3')
        self.refused('STREAM_EMPTY', retried.view, b'')
        with self.assertRaises(RuntimeError):
            retried.accessor_blocks(broken(), 'VEC3')
        for name, builder in (('clean', clean), ('retried', retried)):
            builder.view(b'second')
            builder.write(self.root / (name + '.glb'))
        self.assertEqual((self.root / 'clean.glb').read_bytes(), (self.root / 'retried.glb').read_bytes())

    def test_limits_and_failed_writes_keep_the_previous_file(self):
        path = self.root / 'model.glb'
        path.write_bytes(b'previous')
        builder = self.builder(max_bytes=1000)
        self.refused('STREAM_LIMIT', builder.view, iter([bytes(600), bytes(401)]))
        self.refused('STREAM_EMPTY', builder.write, path)
        builder.view(bytes(1000))  # The payload fits, but not with its header and JSON.
        self.refused('STREAM_LIMIT', builder.write, path)
        self.refused('RIG_EXPORT_FORMAT', builder.write, self.root / 'model.gltf')
        with mock.patch.object(module, 'MAX_JSON_BYTES', 64):
            self.refused('RIG_LIMIT_JSON', builder.write, path)
        other = self.builder()
        other.view(b'data')
        other._spool.truncate(1)
        self.refused('STREAM_SPOOL', other.write, path)
        other.close()
        self.refused('STREAM_CLOSED', other.view, b'data')
        self.refused('STREAM_CLOSED', other.write, path)
        for value in (0, 2 ** 32, True, 1.5):
            self.refused('STREAM_LIMIT', StreamingGlbBuilder, max_bytes=value)
        self.assertEqual([item.name for item in self.root.iterdir()], ['model.glb'])
        self.assertEqual(path.read_bytes(), b'previous')


# Test encoders, written from the published formats and independent of the module. --------

def exr(channels, *, compression=0, order=0, origin=(0, 0), version=2, attributes=()):
    """Encode {name: H x W array} as a scanline EXR (channels in the given order)."""
    height, width = next(iter(channels.values())).shape
    x, y = origin
    codes = {'u4': 0, 'f2': 1, 'f4': 2}

    def attribute(name, kind, data):
        return name + b'\0' + kind + b'\0' + struct.pack('<I', len(data)) + data

    listed = b''.join(name.encode() + b'\0' + struct.pack('<iIii', codes[a.dtype.str[1:]], 0, 1, 1)
                      for name, a in channels.items()) + b'\0'
    window = struct.pack('<4i', x, y, x + width - 1, y + height - 1)
    header = struct.pack('<II', 20000630, version) + b''.join([
        attribute(b'channels', b'chlist', listed), attribute(b'compression', b'compression', bytes([compression])),
        attribute(b'dataWindow', b'box2i', window), attribute(b'displayWindow', b'box2i', window),
        attribute(b'lineOrder', b'lineOrder', bytes([order])), *(attribute(*item) for item in attributes)]) + b'\0'
    rows_per_chunk = 16 if compression == 3 else 1
    chunks = []
    for start in range(0, height, rows_per_chunk):
        raw = b''.join(a[row].tobytes() for row in range(start, min(height, start + rows_per_chunk))
                       for a in channels.values())
        data = raw
        if compression:
            split = np.frombuffer(raw[::2] + raw[1::2], np.uint8).astype(int)
            split[1:] = (np.diff(split) + 128) % 256
            data = zlib.compress(split.astype(np.uint8).tobytes(), 1)
            data = data if len(data) < len(raw) else raw
        chunks.append(struct.pack('<iI', y + start, len(data)) + data)
    position, offsets = len(header) + 8 * len(chunks), [0] * len(chunks)
    stored = range(len(chunks)) if order == 0 else range(len(chunks) - 1, -1, -1)
    for index in stored:
        offsets[index] = position
        position += len(chunks[index])
    return header + struct.pack(f'<{len(offsets)}Q', *offsets) + b''.join(chunks[index] for index in stored)


def png_chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', binascii.crc32(kind + data))


def png(pixels, *, modes=(0,), raster=None, size=None, idat=None, extra=b'', interlace=0, depth=None, color=None):
    """Encode an H x W x C uint8/uint16 array, cycling through the given row filters."""
    height, width, count = pixels.shape
    wide = pixels.dtype.itemsize == 2
    bpp = count * pixels.dtype.itemsize
    data = np.frombuffer(pixels.astype('>u2' if wide else 'u1').tobytes(), np.uint8).reshape(height, -1).astype(int)
    if raster is None:
        lines, previous = [], np.zeros(width * bpp, int)
        for row, line in enumerate(data):
            left = np.concatenate([np.zeros(bpp, int), line[:-bpp]])
            corner = np.concatenate([np.zeros(bpp, int), previous[:-bpp]])
            estimate = left + previous - corner
            distances = np.abs(estimate - np.stack([left, previous, corner]))
            paeth = np.choose(distances.argmin(axis=0), [left, previous, corner])
            mode = modes[row % len(modes)]
            guess = [0, left, previous, (left + previous) // 2, paeth][mode]
            lines.append(bytes([mode]) + ((line - guess) % 256).astype(np.uint8).tobytes())
            previous = line
        raster = b''.join(lines)
    stream = zlib.compress(raster)
    stream = [stream[:40], b'', stream[40:]] if idat is None else idat
    declared = size or (width, height)
    header = struct.pack('>II5B', *declared, depth or (16 if wide else 8),
                         {1: 0, 2: 4, 3: 2, 4: 6}[count] if color is None else color, 0, 0, interlace)
    return (b'\x89PNG\r\n\x1a\n' + png_chunk(b'IHDR', header) + extra
            + b''.join(png_chunk(b'IDAT', part) for part in stream) + png_chunk(b'IEND', b''))


class ImageCase(Case):
    def file(self, payload, name='image'):
        path = self.root / name
        path.write_bytes(payload)
        return path

    def assert_measured(self, report, planes):
        """Compare a report with plain whole-frame NumPy results."""
        height, width = next(iter(planes.values())).shape
        self.assertEqual((report['width'], report['height']), (width, height))
        self.assertEqual([c['name'] for c in report['channels']], list(planes))
        for channel, plane in zip(report['channels'], planes.values()):
            values = plane.astype(np.float64)
            good = values[np.isfinite(values)]
            self.assertEqual(channel['finite'], good.size)
            self.assertEqual(channel['nan'], np.isnan(values).sum())
            self.assertEqual(channel['positive_infinity'], (values == np.inf).sum())
            self.assertEqual(channel['negative_infinity'], (values == -np.inf).sum())
            if good.size:
                self.assertEqual((channel['minimum'], channel['maximum']), (good.min(), good.max()))
                self.assertAlmostEqual(channel['mean'], good.mean(), delta=1e-9 * max(1, abs(good).max()))
            else:
                self.assertEqual((channel['minimum'], channel['maximum'], channel['mean']), (None,) * 3)
        json.dumps(report, allow_nan=False)


class ArrayMeasureTests(ImageCase):
    def test_one_nan_in_2048_square_float_buffer_within_bounded_memory(self):
        pixels = np.ones((2048, 2048), np.float32)
        pixels[1500, 77] = np.nan
        report, peak = peak_bytes(lambda: measure_array(pixels, band_rows=64))
        self.assertFalse(report['all_finite'])
        self.assertEqual(report['first_nonfinite'], dict(x=77, y=1500, channel='0'))
        self.assertEqual(report['channels'][0]['nan'], 1)
        self.assertEqual((report['bands'], report['band_rows']), (32, 64))
        # One float64 copy of this frame takes 32 MiB; one band takes 1 MiB.
        self.assertLess(peak, 4 * MIB)
        _, whole = peak_bytes(lambda: np.isfinite(pixels.astype(np.float64)).all())
        self.assertGreater(whole, 32 * MIB)

    def test_band_size_does_not_change_the_result(self):
        pixels = np.random.default_rng(5).normal(size=(70, 33, 3)).astype(np.float32)
        pixels[9, 4, 2], pixels[9, 4, 1], pixels[9, 3, 2], pixels[60, 0, 0] = np.nan, np.inf, -np.inf, np.nan
        for band_rows in (1, 7, 64, 70, 1000):
            with self.subTest(band_rows=band_rows):
                report = measure_array(pixels, band_rows=band_rows)
                self.assert_measured(report, {str(i): pixels[:, :, i] for i in range(3)})
                self.assertEqual(report['first_nonfinite'], dict(x=3, y=9, channel='2'))
        pixels[9, 3, 2] = 0
        self.assertEqual(measure_array(pixels)['first_nonfinite'], dict(x=4, y=9, channel='1'))

    def test_extreme_and_all_nonfinite_values_stay_json_safe(self):
        huge = np.full((40, 40), np.finfo(np.float64).max)
        report = measure_array(huge)
        self.assertEqual(report['channels'][0]['mean'], huge[0, 0])
        huge[:20] = 0
        self.assertEqual(measure_array(huge)['channels'][0]['mean'], huge[-1, 0] / 2)
        self.assert_measured(measure_array(np.full((3, 3), np.nan)), {'0': np.full((3, 3), np.nan)})
        self.assertEqual(measure_array(np.array([[0, 255]], np.uint8))['channels'][0]['mean'], 127.5)

    def test_invalid_arguments_are_refused(self):
        good = np.zeros((2, 2))
        for value in (0, -1, True, 2.5, 65537, None):
            self.refused('STREAM_LIMIT', measure_array, good, band_rows=value)
        for bad in ([[1.]], np.zeros(3), np.zeros((0, 3)), np.zeros((2, 2), complex), np.zeros((2, 2), np.int64)):
            self.refused('STREAM_IMAGE', measure_array, bad)


class ExrTests(ImageCase):
    @staticmethod
    def planes(height=37, width=29):
        rng = np.random.default_rng(11)
        return {'A': rng.random((height, width)).astype('<f2'), 'Layer.Depth.Z': rng.normal(size=(height, width)).astype('<f4'),
                'Object.ID': rng.integers(0, 2 ** 32, (height, width), dtype=np.uint32), 'Z': np.zeros((height, width), '<f4')}

    def test_files_from_the_openexr_library_match_the_whole_frame_decoder(self):
        from lookdev_textures import Limits, _exr
        files = sorted(EXR_FIXTURES.glob('*.exr'))
        self.assertEqual(len(files), 6)
        for path in files:
            with self.subTest(path.name):
                pixels, _, depth = _exr(path.read_bytes(), Limits())
                report = verify_image(path, band_rows=5)
                self.assertTrue(report['all_finite'])
                self.assertEqual({c['sample_type'] for c in report['channels']}, {'float' + str(depth)})
                self.assert_measured(report, {c['name']: pixels[:, :, 'RGBA'.index(c['name'])]
                                              for c in report['channels']})

    def test_layers_types_layouts_and_bands(self):
        planes = self.planes()
        planes['Z'][20, 5] = np.inf
        for compression, name in ((0, 'none'), (2, 'zips'), (3, 'zip')):
            for order in (0, 1):
                path = self.file(exr(planes, compression=compression, order=order, origin=(-3, 100)))
                for band_rows in (1, 16, 20, 64):
                    with self.subTest(compression=name, order=order, band_rows=band_rows):
                        report = verify_image(path, band_rows=band_rows)
                        self.assert_measured(report, planes)
                        self.assertEqual(report['first_nonfinite'], dict(x=5, y=20, channel='Z'))
                        self.assertEqual((report['format'], report['compression']), ('exr', name))

    def test_one_nan_in_2048_square_file_within_bounded_memory(self):
        pixels = np.tile(np.linspace(0, 1, 2048, dtype='<f4'), (2048, 1))
        pixels[2047, 2047] = np.nan
        for compression in (0, 3):
            path = self.file(exr({'Y': pixels}, compression=compression))
            report, peak = peak_bytes(lambda: verify_image(path))
            self.assertEqual(report['first_nonfinite'], dict(x=2047, y=2047, channel='Y'))
            self.assertEqual(report['channels'][0]['nan'], 1)
            self.assertLess(peak, 5 * MIB)

    def test_every_truncation_is_refused(self):
        planes = {'Y': np.arange(20 * 3, dtype='<f4').reshape(20, 3)}
        for compression in (0, 3):
            payload = exr(planes, compression=compression)
            verify_image(self.file(payload))
            for length in range(len(payload)):
                with self.subTest(compression=compression, length=length), self.assertRaises(RigError):
                    verify_image(self.file(payload[:length]))
            self.refused('STREAM_EXR', verify_image, self.file(payload + b'\0'))

    def test_lying_sizes_are_refused_before_allocation(self):
        planes = {'Y': np.zeros((4, 4), '<f4')}
        payload = exr(planes)
        window = payload.index(b'dataWindow\0box2i\0') + 21
        table = payload.index(b'lineOrder\0lineOrder\0') + 26

        def patched(offset, data):
            return self.file(payload[:offset] + data + payload[offset + len(data):])

        def check(code, path):
            report, peak = peak_bytes(lambda: self.refused(code, verify_image, path))
            self.assertLess(peak, MIB // 4)
            self.assertEqual(report['asset'], 'image')

        for right, bottom, code in ((2 ** 31 - 1, 3, 'STREAM_LIMIT'), (3, 2 ** 31 - 1, 'STREAM_LIMIT'),
                                    (-1, 3, 'STREAM_LIMIT'), (65535, 65535, 'STREAM_LIMIT'),
                                    (3, 65535, 'STREAM_TRUNCATED'), (65535, 3, 'STREAM_TRUNCATED'),
                                    (4, 3, 'STREAM_EXR'), (3, 2, 'STREAM_EXR')):
            with self.subTest(right=right, bottom=bottom):
                check(code, patched(window + 8, struct.pack('<ii', right, bottom)))
        check('STREAM_TRUNCATED', patched(window - 4, struct.pack('<I', 2 ** 32 - 1)))
        for offset in (0, 2 ** 64 - 1, len(payload), len(payload) - 8):
            with self.subTest(offset=offset):
                check('STREAM_TRUNCATED', patched(table, struct.pack('<Q', offset)))
        first = struct.unpack_from('<Q', payload, table)[0]
        check('STREAM_EXR', patched(first, struct.pack('<i', 1)))
        check('STREAM_EXR', patched(first + 4, struct.pack('<I', 2 ** 32 - 1)))

    def test_compressed_chunk_cannot_exceed_its_rows(self):
        planes = {'Y': np.zeros((16, 16), '<f4')}
        payload = exr(planes, compression=3)
        start = payload.index(struct.pack('<iI', 0, len(payload) - payload.rindex(b'\x78\x01')))
        for data in (zlib.compress(bytes(64 * MIB), 9)[:1000], zlib.compress(bytes(1023)), zlib.compress(bytes(1025)),
                     zlib.compress(bytes(1024)) + b'x',
                     zlib.compress(bytes(1024))[:-1], b'not zlib'):
            path = self.file(payload[:start] + struct.pack('<iI', 0, len(data)) + data)
            report, peak = peak_bytes(lambda: self.refused('STREAM_EXR', verify_image, path))
            self.assertLess(peak, MIB)

    def test_gaps_overlaps_and_unsupported_layouts_are_refused(self):
        planes = {'Y': np.zeros((2, 4), '<f4')}
        payload = exr(planes)
        table = payload.index(b'lineOrder\0lineOrder\0') + 26
        first = struct.unpack_from('<Q', payload, table)[0]
        gap = (payload[:table] + struct.pack('<QQ', first, first + 25) + payload[first:first + 24] + b'\0'
               + payload[first + 24:])
        self.refused('STREAM_EXR', verify_image, self.file(gap))
        leading = payload[:table] + struct.pack('<QQ', first + 1, first + 25) + b'\0' + payload[first:]
        self.refused('STREAM_EXR', verify_image, self.file(leading))
        self.refused('STREAM_EXR', verify_image, self.file(payload[:table - 2] + b'\2' + payload[table - 1:]))
        repeated = exr(dict(planes, X=planes['Y'])).replace(b'X\0' + struct.pack('<i', 2), b'Y\0' + struct.pack('<i', 2))
        self.refused('STREAM_EXR', verify_image, self.file(repeated))
        for version in (2 | 0x200, 2 | 0x800, 2 | 0x1000, 1):
            self.refused('STREAM_UNSUPPORTED', verify_image, self.file(exr(planes, version=version)))
        verify_image(self.file(exr(planes, version=2 | 0x400)))
        for compression in (1, 4, 9):
            code = payload.index(b'compression\0compression\0') + 28
            self.refused('STREAM_UNSUPPORTED', verify_image,
                         self.file(payload[:code] + bytes([compression]) + payload[code + 1:]))
        # A large unneeded attribute, such as an ID manifest, is skipped rather than read.
        manifest = self.file(exr(planes, attributes=[(b'manifest', b'string', bytes(8 * MIB))]))
        _, peak = peak_bytes(lambda: verify_image(manifest))
        self.assertLess(peak, MIB)
        self.refused('STREAM_EXR', verify_image, self.file(exr(planes, attributes=[(b'lineOrder', b'lineOrder', b'\0')])))
        self.refused('STREAM_EXR', verify_image, self.file(exr(
            planes, attributes=[(b'a%d' % i, b'int', b'') for i in range(1100)])))
        sampled = payload.index(b'Y\0', 12) + 2 + 8
        self.refused('STREAM_UNSUPPORTED', verify_image,
                     self.file(payload[:sampled] + struct.pack('<i', 2) + payload[sampled + 4:]))


class PngTests(ImageCase):
    @staticmethod
    def pixels(count, dtype, height=23, width=17):
        return np.random.default_rng(count).integers(0, np.iinfo(dtype).max, (height, width, count), dtype, endpoint=True)

    def test_every_filter_layout_and_band_size(self):
        for count, names in ((1, 'Y'), (2, 'YA'), (3, 'RGB'), (4, 'RGBA')):
            for dtype in (np.uint8, np.uint16):
                pixels = self.pixels(count, dtype)
                for modes in ((0,), (1,), (2,), (3,), (4,), (2, 1, 0), (4, 0, 3, 1, 2, 4, 3)):
                    path = self.file(png(pixels, modes=modes))
                    for band_rows in (1, 6, 64):
                        with self.subTest(count=count, dtype=dtype, modes=modes, band_rows=band_rows):
                            report = verify_image(path, band_rows=band_rows)
                            self.assert_measured(report, {name: pixels[:, :, i] for i, name in enumerate(names)})
                            self.assertTrue(report['all_finite'])
                            self.assertEqual(report['channels'][0]['sample_type'], 'uint' + str(8 * pixels.dtype.itemsize))

    def test_decoded_pixels_match_pillow(self):
        # Smooth content makes Pillow choose adaptive filters. Compare pixels, not only statistics.
        y, x = np.mgrid[:90, :130]
        rgb = np.stack([x + y, 2 * x, (x * y) // 40], axis=2).astype(np.uint8)
        stream = io.BytesIO()
        Image.fromarray(rgb).save(stream, 'PNG', optimize=True)
        path, bands = self.file(stream.getvalue()), []
        original = module._measure

        def capture(width, height, channels, source):
            def tee():
                for band in source:
                    bands.append(np.stack(band, axis=2))
                    yield band
            return original(width, height, channels, tee())

        with mock.patch.object(module, '_measure', capture):
            verify_image(path, band_rows=16)
        np.testing.assert_array_equal(np.concatenate(bands), rgb)

    def test_large_file_within_bounded_memory(self):
        pixels = np.full((2048, 2048, 4), 7, np.uint8)
        path = self.file(png(pixels, modes=(4,) * 64 + (2,) * 448))  # Every eighth band is slow to decode.
        report, peak = peak_bytes(lambda: verify_image(path))
        self.assertEqual({c['mean'] for c in report['channels']}, {7.})
        self.assertLess(peak, 12 * MIB)  # The decoded frame is 16 MiB; one float64 copy is 128 MiB.

    def test_every_truncation_is_refused(self):
        payload = png(self.pixels(3, np.uint8, 5, 4), modes=(4, 1))
        verify_image(self.file(payload))
        for length in range(len(payload)):
            with self.subTest(length=length), self.assertRaises(RigError):
                verify_image(self.file(payload[:length]))
        self.refused('STREAM_PNG', verify_image, self.file(payload + b'\0'))

    def test_lying_sizes_and_bombs_are_refused_without_allocation(self):
        pixels = np.zeros((4, 4, 1), np.uint8)
        bomb = zlib.compress(bytes(64 * MIB), 9)
        cases = [('STREAM_LIMIT', dict(size=(2 ** 32 - 1, 4))), ('STREAM_LIMIT', dict(size=(4, 0))),
                 ('STREAM_TRUNCATED', dict(size=(4, 5))), ('STREAM_TRUNCATED', dict(size=(4, 65535))),
                 ('STREAM_PNG', dict(size=(4, 3))), ('STREAM_PNG', dict(idat=[bomb])),
                 ('STREAM_TRUNCATED', dict(idat=[zlib.compress(bytes(20))[:-1]])),
                 ('STREAM_PNG', dict(idat=[zlib.compress(bytes(20)) + b'x'])),
                 ('STREAM_PNG', dict(idat=[zlib.compress(bytes(20)), b'x'])),
                 ('STREAM_PNG', dict(idat=[zlib.compress(bytes(20))[:-1] + b'x'])),
                 ('STREAM_PNG', dict(idat=[b'not zlib'])), ('STREAM_PNG', dict(idat=[])),
                 ('STREAM_PNG', dict(raster=bytes([5]) + bytes(19)))]
        for code, options in cases:
            with self.subTest(code=code, options=str(options)[:80]):
                path = self.file(png(pixels, **options))
                _, peak = peak_bytes(lambda: self.refused(code, verify_image, path))
                self.assertLess(peak, 2 * MIB)

    def test_framing_and_unsupported_layouts_are_refused(self):
        pixels = self.pixels(3, np.uint8, 4, 4)
        payload = png(pixels)
        second = png(np.zeros((9, 9, 3), np.uint8))[8:33]  # Another IHDR, with another size.
        for extra in (payload[8:33], second, png_chunk(b'ABCD', b''), png_chunk(b'\xff\xff\xff\xff', b'')):
            self.refused('STREAM_PNG', verify_image, self.file(png(pixels, extra=extra)))
        verify_image(self.file(png(pixels, extra=png_chunk(b'tEXt', b'note'))))
        damaged = bytearray(payload)
        damaged[-14] ^= 1  # The last IDAT checksum.
        self.refused('STREAM_PNG', verify_image, self.file(bytes(damaged)))
        ending = png_chunk(b'IEND', b'')
        split = payload[:-len(ending)] + png_chunk(b'tEXt', b'') + png_chunk(b'IDAT', b'') + ending
        self.refused('STREAM_PNG', verify_image, self.file(split))
        gray = pixels[:, :, :1]
        for options in (dict(interlace=1), dict(color=3), dict(depth=4)):
            self.refused('STREAM_UNSUPPORTED', verify_image, self.file(png(gray, **options)))
        self.refused('STREAM_UNSUPPORTED', verify_image, self.file(b'GIF89a'))
        self.refused('RIG_MISSING_ASSET', verify_image, self.root / 'missing.png')


if __name__ == '__main__':
    unittest.main()
