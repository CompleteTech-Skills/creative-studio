"""Tiny native writer fixtures and bounded pre-decoder consumption controls.

Refusal cases add at most a few bytes to a valid stream or its transformed
samples. They must be rejected before the native decoder is constructed.
Successful compatibility controls execute the real installed decoder.
"""
import hashlib
import io
import struct
import tempfile
from pathlib import Path
import tracemalloc
import unittest
from unittest import mock
import zlib

from test_render3d_verify import DEPENDENCIES, Render3DError, output, verify_image, decode_image
from exr_consumption import ZLIB_DECODER_STATE, _consume_dwa_ac
from render3d_snapshot import Scene3DAdapter, create_snapshot
from render3d_verify import _exr_envelope, verify_result
from rig_errors import object_hash
from scene3d_example import build_example

if DEPENDENCIES:
    import numpy as np
    import OpenEXR


def chunk(data):
    stream = io.BytesIO(data)
    stream.seek(8)
    def name():
        result = bytearray()
        while True:
            value = stream.read(1)
            if not value or value == b'\0':
                return bytes(result)
            result.extend(value)
    while name():
        name()
        stream.seek(struct.unpack('<I', stream.read(4))[0], 1)
    offset = struct.unpack('<Q', stream.read(8))[0]
    size = struct.unpack_from('<I', data, offset + 4)[0]
    assert offset + 8 + size == len(data), 'The fixture has exactly one chunk.'
    return offset, data[offset + 8:]


def replace_chunk(data, payload):
    offset, _ = chunk(data)
    return data[:offset + 4] + struct.pack('<I', len(payload)) + payload


def dwa_parts(payload):
    header = list(struct.unpack_from('<11Q', payload))
    offset = 88 + (struct.unpack_from('<H', payload, 88)[0] if header[0] == 2 else 0)
    prefix = payload[88:offset]
    parts = []
    for index in (2, 3, 4, 5):
        parts.append(payload[offset:offset + header[index]])
        offset += header[index]
    assert offset == len(payload)
    return header, prefix, parts


@unittest.skipUnless(DEPENDENCIES, 'optional OpenEXR/pypng decoder packages unavailable')
class CodecConsumption(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / 'synthetic.exr'
        self.resolution = [16, 8]

    def original(self, codec, depth=16, scalar=False):
        kind = np.float16 if depth == 16 else np.float32
        values = {name: np.full((8, 16), value, dtype=kind)
                  for name, value in (('R', .25), ('G', .5), ('B', .75), ('A', 1.))}
        if scalar:
            values = {'Z': values['R']}
        with OpenEXR.File({'compression': getattr(OpenEXR, codec + '_COMPRESSION')}, values) as writer:
            writer.write(str(self.path))
        data = self.path.read_bytes()
        _, payload = chunk(data)
        self.assertLess(len(payload) + 1, 16 * 8 * len(values) * (depth // 8))
        return data

    def refuse_before_native(self, data, depth=16):
        self.path.write_bytes(data)
        for decode in (verify_image, decode_image):
            with self.subTest(api=decode.__name__), mock.patch.object(OpenEXR, 'InputFile') as native:
                with self.assertRaises(Render3DError) as refused:
                    decode(self.path, output=output('exr', depth), resolution=self.resolution)
                self.assertEqual(refused.exception.report['category'], 'corrupt-output')
                native.assert_not_called()

    def test_optional_exr_chunk_count_must_agree_with_table(self):
        original = self.original('ZIP')
        offset, _ = chunk(original)
        def with_count(count):
            field = b'chunkCount\0int\0' + struct.pack('<ii', 4, count)
            return (original[:8] + field + original[8:offset-8] +
                    struct.pack('<Q', offset + len(field)) + original[offset:])
        self.path.write_bytes(with_count(1))
        verify_image(self.path, output=output('exr', 16), resolution=self.resolution)
        self.refuse_before_native(with_count(2))

    def test_one_padding_byte_in_declared_codec_payload_is_refused(self):
        for codec in ('PIZ', 'B44', 'B44A', 'DWAA', 'DWAB'):
            with self.subTest(codec=codec):
                data = self.original(codec)
                _, payload = chunk(data)
                self.refuse_before_native(replace_chunk(data, payload + b'\0'))

    def test_piz_huffman_segment_must_consume_its_declared_bytes(self):
        data = self.original('PIZ')
        _, payload = chunk(data)
        lower, upper = struct.unpack_from('<HH', payload)
        length_offset = 4 + (upper - lower + 1 if lower <= upper else 0)
        length = struct.unpack_from('<I', payload, length_offset)[0]
        expanded = (payload[:length_offset] + struct.pack('<I', length + 1)
                    + payload[length_offset + 4:] + b'\0')
        self.refuse_before_native(replace_chunk(data, expanded))

    def test_piz_advisory_huffman_table_length_remains_compatible(self):
        data = self.original('PIZ')
        _, payload = chunk(data)
        lower, upper = struct.unpack_from('<HH', payload)
        start = 8 + (upper - lower + 1 if lower <= upper else 0)
        revised = bytearray(payload)
        struct.pack_into('<I', revised, start + 8, 12345)
        self.path.write_bytes(replace_chunk(data, revised))
        for decode in (verify_image, decode_image):
            decode(self.path, output=output('exr', 16), resolution=self.resolution)

    def test_pxr24_transformed_sample_tail_is_refused(self):
        for depth in (16, 32):
            with self.subTest(depth=depth):
                data = self.original('PXR24', depth)
                _, payload = chunk(data)
                expanded = zlib.compress(zlib.decompress(payload) + b'\0')
                self.refuse_before_native(replace_chunk(data, expanded), depth)

    def test_dwa_unknown_component_requires_exact_deflate_input(self):
        data = self.original('DWAA', scalar=True)
        _, payload = chunk(data)
        header, prefix, parts = dwa_parts(payload)
        parts[0] += b'\0'
        header[2] += 1
        self.refuse_before_native(replace_chunk(data, struct.pack('<11Q', *header) + prefix + b''.join(parts)))

    def test_explicit_dwa_zero_runs_fit_the_ac_slots(self):
        _consume_dwa_ac(iter((0xff3f, 0xff00)), 2)
        _consume_dwa_ac(iter((1, 0xff3e)), 1)
        for words in ((0xff40,), (1, 0xff3f)):
            with self.subTest(words=words), self.assertRaises(Render3DError) as refused:
                _consume_dwa_ac(iter(words), 1)
            self.assertEqual(refused.exception.report['category'], 'corrupt-output')

    def test_wide_png_verification_at_minimum_budget(self):
        import png
        path = self.path.with_suffix('.png')
        width = 16384
        for depth in (8, 16):
            with self.subTest(depth=depth):
                with path.open('wb') as stream:
                    png.Writer(width, 1, greyscale=False, alpha=True, bitdepth=depth).write(
                        stream, [[12, 34, 56, (1 << depth) - 1] * width])
                options = dict(output=output('png', depth), resolution=[width, 1])
                low, high = 0, 8 * 1024**2
                while high - low > 1:
                    middle = (low + high) // 2
                    try:
                        verify_image(path, memory_bytes=middle, **options)
                    except Render3DError as error:
                        self.assertEqual(error.report['category'], 'system-memory')
                        low = middle
                    else:
                        high = middle
                tracemalloc.start()
                try:
                    report = verify_image(path, memory_bytes=high, **options)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertLessEqual(peak, high)
                self.assertEqual(report['channels']['A']['minimum'], 1)

    def test_png_reserves_inflate_state_and_output_before_construction(self):
        import png
        path = self.path.with_suffix('.png')
        with path.open('wb') as stream:
            png.Writer(1, 1, greyscale=False, alpha=True).write(stream, [[1, 2, 3, 255]])
        with mock.patch.object(zlib, 'decompressobj') as inflater:
            with self.assertRaisesRegex(Render3DError, 'inflate'):
                verify_image(path, output=output(), resolution=[1, 1],
                             memory_bytes=ZLIB_DECODER_STATE + 2 * (5 + 1) + 1)
            inflater.assert_not_called()

    def test_tall_png_preview_keeps_one_bounded_output_buffer(self):
        import png
        width, height, components = 1, 16384, (31, 63, 95, 255)
        path = self.path.with_suffix('.png')
        with path.open('wb') as fixture:
            png.Writer(width, height, greyscale=False, alpha=True).write(
                fixture, (components for _ in range(height)))
        budget = width * height * len(components) * 24
        options = dict(output=output('png', 8), resolution=[width, height], memory_bytes=budget)
        decode_image(path, **options)
        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            _, pixels = decode_image(path, **options)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(peak - baseline, budget)
        for name, component in zip('RGBA', components):
            self.assertEqual(pixels[name].shape, (height, width))
            self.assertTrue(np.all(pixels[name] == component / 255.0))

    def test_zip_chunk_peak_stays_within_the_minimum_admitted_budget(self):
        width, height = 16384, 16
        with OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION},
                          {'Z': np.zeros((height, width), np.float32)}) as writer:
            writer.write(str(self.path))
        data = self.path.read_bytes()

        def envelope(budget):
            return _exr_envelope(io.BytesIO(data), [width, height], budget, 32)

        low, high = 1, 1 << 26
        while low < high:
            middle = (low + high) // 2
            try:
                envelope(middle)
                high = middle
            except Render3DError:
                low = middle + 1
        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            envelope(low)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(peak - baseline, low)

    def test_narrow_exr_preflight_streams_scanlines_in_both_orders(self):
        height, budget = 1024, 8192
        values = np.arange(height, dtype=np.float32).reshape(height, 1)
        for order in (OpenEXR.INCREASING_Y, OpenEXR.DECREASING_Y):
            with self.subTest(order=order):
                with OpenEXR.File({'compression': OpenEXR.NO_COMPRESSION, 'lineOrder': order},
                                  {'Z': values}) as writer:
                    writer.write(str(self.path))
                stream = io.BytesIO(self.path.read_bytes())
                tracemalloc.start()
                try:
                    baseline, _ = tracemalloc.get_traced_memory()
                    _exr_envelope(stream, [1, height], budget, 32, pixels=True)
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                self.assertLessEqual(peak - baseline, budget)
                _, decoded = decode_image(self.path, output=output('exr', 32, passes=['depth']), resolution=[1, height],
                                          pass_name='depth', memory_bytes=budget)
                np.testing.assert_array_equal(decoded['Z'], values)

    def test_scalar_float_verify_at_decoded_channel_budget(self):
        width, height = self.resolution
        values = np.arange(width * height, dtype=np.float32).reshape(height, width)
        def write():
            with OpenEXR.File({'compression': OpenEXR.NO_COMPRESSION}, {'Z': values}) as writer:
                writer.write(str(self.path))

        write()
        options = dict(output=output('exr', 32, passes=['depth']), resolution=self.resolution,
                       pass_name='depth', memory_bytes=values.nbytes)
        # Observe the actual ufunc output while the real decoder owns the channel.
        # At this boundary only scalar statistics fit alongside the pixel buffer.
        isfinite = np.isfinite
        mask_sizes = []
        def observe_finiteness(samples):
            result = isfinite(samples)
            if isinstance(result, np.ndarray):
                mask_sizes.append(result.size)
            return result

        with mock.patch.object(np, 'isfinite', observe_finiteness):
            report = verify_image(self.path, **options)
        self.assertEqual(report['channels']['Z'], dict(type='float', minimum=0., maximum=127.))
        self.assertFalse(any(mask_sizes), mask_sizes)
        with self.assertRaises(Render3DError) as refused:
            verify_image(self.path, **dict(options, memory_bytes=values.nbytes - 1))
        self.assertEqual(refused.exception.report['category'], 'system-memory')

        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                values[2, 2] = value
                write()
                with self.assertRaisesRegex(Render3DError, 'nonfinite'):
                    verify_image(self.path, **options)

    def test_zip_inflate_working_budget_includes_input_suffix(self):
        from render3d_verify import _retained_channels_size
        data = self.original('ZIP', depth=32, scalar=True)
        _, payload = chunk(data)
        width, height = self.resolution
        # Retained channel metadata plus input and copied suffix, two output-sized buffers and zlib state.
        retained = _retained_channels_size(((b'Z', 2),))
        budget = retained + 2 * len(payload) + 2 * (width * height * 4 + 1) + ZLIB_DECODER_STATE
        options = dict(output=output('exr', 32, passes=['depth']), resolution=self.resolution,
                       pass_name='depth')
        report = verify_image(self.path, memory_bytes=budget, **options)
        self.assertEqual(report['channels']['Z'], dict(type='float', minimum=.25, maximum=.25))
        with self.assertRaises(Render3DError) as refused:
            verify_image(self.path, memory_bytes=budget - 1, **options)
        self.assertEqual(refused.exception.report['category'], 'system-memory')

    def test_dwa_decoded_ac_words_are_consumed_by_all_native_blocks(self):
        for codec in ('DWAA', 'DWAB'):
            with self.subTest(codec=codec):
                data = self.original(codec)
                _, payload = chunk(data)
                header, prefix, parts = dwa_parts(payload)
                # A constant 16x8 RGB fixture has two DCT blocks per channel.
                # Each block's 63 AC coefficients are zero: one end marker.
                blocks = 2 * 3
                self.assertEqual(header[9], blocks)
                header[8], header[10] = blocks, 1
                parts[1] = zlib.compress(struct.pack('<H', 0xff00) * blocks)
                header[3] = len(parts[1])
                compatible = struct.pack('<11Q', *header) + prefix + b''.join(parts)
                self.path.write_bytes(replace_chunk(data, compatible))
                for decode in (verify_image, decode_image):
                    decode(self.path, output=output('exr', 16), resolution=self.resolution)
                # One additional transformed word is bounded and still lies
                # inside the declared component, but belongs to no DCT block.
                header[8] += 1
                parts[1] = zlib.compress(struct.pack('<H', 0xff00) * (blocks + 1))
                header[3] = len(parts[1])
                expanded = struct.pack('<11Q', *header) + prefix + b''.join(parts)
                self.refuse_before_native(replace_chunk(data, expanded))

    def test_exr_header_many_short_names_stay_within_budget(self):
        # 500 distinct five-byte int attributes fit in ~9.3 KiB encoded but
        # require much more CPython memory for retained bytes and set storage.
        header = {'compression': OpenEXR.NO_COMPRESSION}
        for index in range(500):
            header[f'a{index:04x}'] = index
        with OpenEXR.File(header, {'Z': np.zeros((2, 3), np.float32)}) as writer:
            writer.write(str(self.path))
        data = self.path.read_bytes()
        self.assertLess(len(data), 16 * 1024)
        # Encoded bytes fit in 16 KiB, but retained Python header storage does not.
        with mock.patch.object(OpenEXR, 'InputFile') as native:
            with self.assertRaises(Render3DError) as refused:
                verify_image(self.path, output=output('exr', 32, passes=['depth']),
                             resolution=[3, 2], pass_name='depth', memory_bytes=16 * 1024)
            self.assertEqual(refused.exception.report['category'], 'system-memory')
            native.assert_not_called()

        def envelope(budget):
            return _exr_envelope(io.BytesIO(data), [3, 2], budget, 32)

        low, high = 1, 1024**2
        while low < high:
            middle = (low + high) // 2
            try:
                envelope(middle)
                high = middle
            except Render3DError as error:
                self.assertEqual(error.report['category'], 'system-memory')
                low = middle + 1
        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            envelope(low)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(peak - baseline, low)

        # 40,000 distinct five-byte attributes (~720 KiB encoded) must reject
        # before allocating beyond a 1 MiB budget.
        prefix = struct.pack('<II', 20000630, 2)
        flood = prefix + b''.join(
            f'a{index:04x}'.encode('ascii') + b'\x00int\x00' + struct.pack('<ii', 4, index)
            for index in range(40000)
        ) + b'\x00'
        self.assertLess(len(flood), 1024**2)
        self.path.write_bytes(flood)
        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            with mock.patch.object(OpenEXR, 'InputFile') as native:
                with self.assertRaises(Render3DError):
                    _exr_envelope(io.BytesIO(flood), [3, 2], 1024**2, 32)
                native.assert_not_called()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak - baseline, 256 * 1024)

    def test_exr_header_large_string_validates_incrementally_within_budget(self):
        # An 800 KiB string with multi-byte UTF-8 straddling 4 KiB block boundaries
        # must validate without holding both raw bytes and decoded text at once.
        text = ('a' * 4095 + 'é' + 'b' * 4092 + '\U0001f600') * 100
        self.assertGreater(len(text.encode('utf-8')), 800 * 1024)
        with OpenEXR.File({'compression': OpenEXR.NO_COMPRESSION, 'comment': text},
                          {'Z': np.zeros((2, 3), np.float32)}) as writer:
            writer.write(str(self.path))
        data = self.path.read_bytes()
        self.assertLess(len(data), 1024**2)

        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            _exr_envelope(io.BytesIO(data), [3, 2], 1024**2, 32)
            _, envelope_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(envelope_peak - baseline, 128 * 1024)

        options = dict(output=output('exr', 32, passes=['depth']), resolution=[3, 2],
                       pass_name='depth', memory_bytes=1024**2)
        verify_image(self.path, **options)
        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            report = verify_image(self.path, **options)
            _, full_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(set(report['channels']), {'Z'})
        self.assertLessEqual(full_peak - baseline, 1024**2)

        # Corrupt one byte inside the large string past the first 4 KiB block.
        marker = text.encode('utf-8')
        index = data.index(marker) + 4096
        damaged = data[:index] + b'\xff' + data[index + 1:]
        self.path.write_bytes(damaged)
        with mock.patch.object(OpenEXR, 'InputFile') as native:
            with self.assertRaisesRegex(Render3DError, 'UTF-8'):
                verify_image(self.path, **options)
            native.assert_not_called()

    def test_exr_wide_row_with_many_attributes_and_channels_stays_within_budget(self):
        # 500 five-byte integer attributes plus a 16384x1 uncompressed FLOAT Z
        # row (65,536 bytes): header-only state must be released before chunk
        # verification, and retained channel metadata must be deducted from the
        # remaining chunk budget so the combined peak stays within budget.
        header = {'compression': OpenEXR.NO_COMPRESSION}
        for index in range(500):
            header[f'a{index:04x}'] = index
        width, height = 16384, 1
        with OpenEXR.File(header, {'Z': np.zeros((height, width), np.float32)}) as writer:
            writer.write(str(self.path))
        data = self.path.read_bytes()
        options = dict(output=output('exr', 32, passes=['depth']), resolution=[width, height],
                       pass_name='depth')
        # 65,536 bytes leaves no room for retained channel descriptors alongside the row.
        with mock.patch.object(OpenEXR, 'InputFile') as native:
            with self.assertRaises(Render3DError) as refused:
                verify_image(self.path, memory_bytes=65536, **options)
            self.assertEqual(refused.exception.report['category'], 'system-memory')
            native.assert_not_called()

        def envelope(buf, res, budget):
            return _exr_envelope(io.BytesIO(buf), res, budget, 32)

        low, high = 1, 1024**2
        while low < high:
            middle = (low + high) // 2
            try:
                envelope(data, [width, height], middle)
                high = middle
            except Render3DError as error:
                self.assertEqual(error.report['category'], 'system-memory')
                low = middle + 1
        # Warm up once before measuring peak allocation.
        envelope(data, [width, height], low)
        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            envelope(data, [width, height], low)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(peak - baseline, low)
        report = verify_image(self.path, memory_bytes=low, **options)
        self.assertEqual(report['channels']['Z'], dict(type='float', minimum=0.0, maximum=0.0))

        # Compressible RLE chunk (length < raw) with the same 500 attributes
        # must also keep its combined peak within the minimum admitted budget.
        rng = np.random.default_rng(1)
        rle_values = np.repeat(
            (rng.integers(0, 100, size=(1, width // 4)) / 100.0).astype(np.float32), 4, axis=1)
        with OpenEXR.File(dict(header, compression=OpenEXR.RLE_COMPRESSION), {'Z': rle_values}) as writer:
            writer.write(str(self.path))
        rle_data = self.path.read_bytes()
        lo, hi = 1, 1024**2
        while lo < hi:
            mid = (lo + hi) // 2
            try:
                envelope(rle_data, [width, height], mid)
                hi = mid
            except Render3DError as error:
                self.assertEqual(error.report['category'], 'system-memory')
                lo = mid + 1
        envelope(rle_data, [width, height], lo)
        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            envelope(rle_data, [width, height], lo)
            _, rle_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(rle_peak - baseline, lo)

        # 64 long-named (255-byte) channels with a 256x1 row (65,536 raw bytes):
        # retained channel storage (~23 KiB) must be deducted from chunk workspace.
        long_channels = {f'c{i:02d}_' + 'x' * 251: np.zeros((1, 256), np.float32) for i in range(64)}
        with OpenEXR.File({'compression': OpenEXR.NO_COMPRESSION}, long_channels) as writer:
            writer.write(str(self.path))
        ch_data = self.path.read_bytes()
        with self.assertRaises(Render3DError) as refused:
            envelope(ch_data, [256, 1], 65536)
        self.assertEqual(refused.exception.report['category'], 'system-memory')
        lo, hi = 1, 1024**2
        while lo < hi:
            mid = (lo + hi) // 2
            try:
                envelope(ch_data, [256, 1], mid)
                hi = mid
            except Render3DError as error:
                self.assertEqual(error.report['category'], 'system-memory')
                lo = mid + 1
        self.assertGreater(lo, 65536 + 16384)
        envelope(ch_data, [256, 1], lo)
        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            envelope(ch_data, [256, 1], lo)
            _, ch_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(ch_peak - baseline, lo)

    def test_exr_channels_first_header_budget_enforced_before_insertion(self):
        # A 1x1 LONG_NAMES EXR with 64 distinct 100-byte channel names first fits
        # its encoded chlist (7,489 bytes) and decoded sample estimate (256 bytes)
        # under an 8,192-byte budget, but Python channel/set storage exceeds it.
        # Budget checks must run before each insertion regardless of attribute order.
        channels = {f'c{index:02d}_' + 'x' * 96: np.zeros((1, 1), np.float32) for index in range(64)}
        with OpenEXR.File({'compression': OpenEXR.NO_COMPRESSION}, channels) as writer:
            writer.write(str(self.path))
        genuine = self.path.read_bytes()
        self.assertTrue(genuine[8:].startswith(b'channels\x00chlist\x00'))

        def entry(name, precision=2):
            return name + b'\x00' + struct.pack('<iB3sii', precision, 0, b'\x00' * 3, 1, 1)

        chlist = b''.join(entry(name.encode('ascii')) for name in channels) + b'\x00'
        self.assertEqual(len(chlist), 7489)
        ch_first = (struct.pack('<II', 20000630, 2 | 0x400)
                    + b'channels\x00chlist\x00' + struct.pack('<i', len(chlist)) + chlist + b'\x00')
        custom_first = (struct.pack('<II', 20000630, 2 | 0x400)
                        + b'custom\x00int\x00' + struct.pack('<ii', 4, 1)
                        + b'channels\x00chlist\x00' + struct.pack('<i', len(chlist)) + chlist + b'\x00')

        budget = 8192
        for label, payload in (('genuine-channels-first', genuine),
                               ('minimal-channels-first', ch_first),
                               ('custom-before-channels', custom_first)):
            with self.subTest(case=label):
                try:
                    _exr_envelope(io.BytesIO(payload), [1, 1], budget, 32)
                except Render3DError:
                    pass
                stream = io.BytesIO(payload)
                with mock.patch.object(OpenEXR, 'InputFile') as native:
                    tracemalloc.start()
                    try:
                        baseline, _ = tracemalloc.get_traced_memory()
                        with self.assertRaises(Render3DError) as refused:
                            _exr_envelope(stream, [1, 1], budget, 32)
                        _, peak = tracemalloc.get_traced_memory()
                    finally:
                        tracemalloc.stop()
                    native.assert_not_called()
                self.assertEqual(refused.exception.report['category'], 'system-memory')
                self.assertLessEqual(peak - baseline, budget)

        # Public verify_image and decode_image also refuse before native construction.
        for decode in (verify_image, decode_image):
            with self.subTest(decode=decode.__name__):
                with mock.patch.object(OpenEXR, 'InputFile') as native:
                    with self.assertRaises(Render3DError) as refused:
                        decode(self.path, output=output('exr', 32), resolution=[1, 1], memory_bytes=budget)
                    self.assertEqual(refused.exception.report['category'], 'system-memory')
                    native.assert_not_called()

        # Binary search the minimum admitted budget for the genuine 1x1 64x100B EXR
        # and confirm its envelope peak stays within that admitted budget.
        lo, hi = 1, 1024**2
        while lo < hi:
            mid = (lo + hi) // 2
            try:
                _exr_envelope(io.BytesIO(genuine), [1, 1], mid, 32)
                hi = mid
            except Render3DError as error:
                self.assertEqual(error.report['category'], 'system-memory')
                lo = mid + 1
        self.assertGreater(lo, budget)
        _exr_envelope(io.BytesIO(genuine), [1, 1], lo, 32)
        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            _exr_envelope(io.BytesIO(genuine), [1, 1], lo, 32)
            _, admitted_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(admitted_peak - baseline, lo)


@unittest.skipUnless(DEPENDENCIES, 'optional OpenEXR/pypng decoder packages unavailable')
class EXRSequenceBinding(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / 'source'
        self.snapshot_root = root / 'snapshot'
        self.output_root = root / 'output'
        build_example(source)
        snapshot = create_snapshot(source, self.snapshot_root, Scene3DAdapter())

        self.request = dict(
            schema_version=1, kind='render3d-request', id='exr-sequence', mode='3d',
            project=dict(id='project', version='1.0.0'),
            scene=dict(id='example-scene', version='1.0.0'),
            shot=dict(id='example-shot', version='1.0.0'), camera='camera',
            snapshot=self.file_reference(self.snapshot_root, 'snapshot.json'),
            fps=dict(numerator=30000, denominator=1001), frame_range=dict(start=7, end=9),
            source_start=dict(numerator=2, denominator=7), playback_rate=dict(numerator=3, denominator=2),
            settings=dict(
                engine='cycles', device_policy='cpu', device=None, allow_cpu_fallback=False,
                resolution=[2, 2], samples=1, seed=0, denoise=False,
                output=output('exr', 32, passes=['combined', 'depth']), exposure=0, view_transform='standard',
                resources=dict(memory_bytes=1024**2, storage_bytes=1024**2, timeout_seconds=60,
                               workers=1, max_frames=2)),
            priority=0, max_attempts=1, cache_policy='verify-reuse',
            destination=dict(path='output', owner_token='test'))
        self.backend = dict(id='blender', adapter_version='1.0.0', application_version='fixture',
                            executable_sha256='0' * 64, worker_sha256='1' * 64,
                            platform='fixture', engine='cycles', device='cpu')

        self.fixtures = {
            (7, 'combined'): ('frames/000007.exr',
                              dict(R=(.25, 2.), G=(.5, 3.), B=(.75, 4.), A=(.5, 1.))),
            (7, 'depth'): ('passes/depth/000007.exr', dict(Z=(5., 9.))),
            (8, 'combined'): ('frames/000008.exr',
                              dict(R=(1., 6.), G=(1.25, 7.), B=(1.5, 8.), A=(.25, .75))),
            (8, 'depth'): ('passes/depth/000008.exr', dict(Z=(10., 18.))),
        }
        images = []
        for (frame, pass_name), (name, extrema) in self.fixtures.items():
            path = self.output_root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            channels = {channel: np.array([[low, high], [high, low]], dtype=np.float32)
                        for channel, (low, high) in extrema.items()}
            with OpenEXR.File({'compression': OpenEXR.NO_COMPRESSION}, channels) as writer:
                writer.write(str(path))
            images.append(dict(frame=frame, pass_name=pass_name, format='exr', bit_depth=32,
                               resolution=[2, 2], file=self.file_reference(self.output_root, name)))
        self.result = dict(
            schema_version=1, kind='render3d-result', job='exr-sequence', status='partial',
            request_sha256=object_hash(self.request), snapshot_sha256=snapshot['snapshot_sha256'],
            backend=self.backend, requested_frames=[7, 8], successful=[7, 8],
            failed=[], skipped=[], reused=[], images=images, diagnostics=[], logs=[], manifest=None,
            usage=dict(elapsed_seconds=0, peak_memory_bytes=None, output_bytes=None, measurement='unavailable'),
            verification=dict(status='not-run', verifier=None, evidence=None))

    @staticmethod
    def file_reference(root, name):
        data = (root / name).read_bytes()
        return dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    def verify(self):
        return verify_result(self.request, self.result, self.output_root,
                             snapshot_root=self.snapshot_root, expected_backend=self.backend)

    def test_decoded_exr_passes_bind_to_frame_and_exact_source_time(self):
        # Presentation time uses the output index. Source time uses the offset
        # from frame 7, scaled by the playback rate and added to 2/7 seconds.
        times = {
            7: (dict(numerator=7007, denominator=30000), dict(numerator=2, denominator=7)),
            8: (dict(numerator=1001, denominator=3750), dict(numerator=47007, denominator=140000)),
        }
        report = self.verify()
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['decoded_frames'], 2)
        self.assertEqual(report['decoded_images'], 4)
        self.assertEqual(report['snapshot_sha256'], self.result['snapshot_sha256'])
        self.assertEqual(report['request_sha256'], self.result['request_sha256'])
        self.assertCountEqual([(image['frame'], image['pass_name']) for image in report['images']],
                              self.fixtures.keys())
        self.assertEqual(report['output_bytes'], sum((self.output_root / name).stat().st_size
                                                    for name, _ in self.fixtures.values()))
        for image in report['images']:
            frame, pass_name = image['frame'], image['pass_name']
            with self.subTest(frame=frame, pass_name=pass_name):
                name, extrema = self.fixtures[frame, pass_name]
                presentation, source = times[frame]
                self.assertEqual(image['presentation_time'], presentation)
                self.assertEqual(image['source_time'], source)
                self.assertEqual(image['decoder'], 'OpenEXR')
                self.assertEqual(image['channels'], {
                    channel: dict(type='float', minimum=low, maximum=high)
                    for channel, (low, high) in extrema.items()})
                self.assertEqual({key: image[key] for key in ('path', 'bytes', 'sha256')},
                                 self.file_reference(self.output_root, name))

    def test_missing_depth_record_refuses_inventory_with_file_still_present(self):
        name, _ = self.fixtures[8, 'depth']
        self.result['images'] = [image for image in self.result['images'] if image['file']['path'] != name]
        self.assertTrue((self.output_root / name).is_file())
        with self.assertRaisesRegex(Render3DError, 'exact requested frame/pass inventory') as refused:
            self.verify()
        self.assertEqual(refused.exception.report['category'], 'incomplete-output')

    def test_swapped_depth_paths_refuse_frame_pass_identity(self):
        first, second = (image for image in self.result['images'] if image['pass_name'] == 'depth')
        expected_path = first['file']['path']
        # Move the digest and size with each path so both references still
        # describe actual files and only the frame/pass assignment is wrong.
        first['file'], second['file'] = second['file'], first['file']
        with self.assertRaisesRegex(Render3DError, 'path does not match frame/pass identity') as refused:
            self.verify()
        self.assertEqual(refused.exception.report['category'], 'corrupt-output')
        self.assertEqual(refused.exception.report['path'], expected_path)


if __name__ == '__main__':
    unittest.main()
