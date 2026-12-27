"""Streaming GLB layout, reader compatibility and bounded resource behavior."""
from contextlib import chdir
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from streaming_media_io import write_glb
from pygltflib import GLTF2
from rig_gltf import read_gltf


class StreamingGlbTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'sample.glb'

    def document(self, size):
        return {'asset': {'version': '2.0'}, 'buffers': [{'byteLength': size}]}

    def test_alignment_headers_and_real_decoders(self):
        doc = self.document(11)
        doc['bufferViews'] = [{'buffer': 0, 'byteOffset': 0, 'byteLength': 3},
                              {'buffer': 0, 'byteOffset': 4, 'byteLength': 4},
                              {'buffer': 0, 'byteOffset': 8, 'byteLength': 3}]
        doc['accessors'] = [{'bufferView': 0, 'componentType': 5121, 'count': 3, 'type': 'SCALAR'},
                            {'bufferView': 2, 'componentType': 5121, 'count': 3, 'type': 'SCALAR'}]
        offsets = []
        write_glb(self.path, doc, [b'abc', b'defg', b'hij'], on_segment=offsets.append)
        self.assertEqual(offsets, [0, 4, 8])
        raw = self.path.read_bytes()
        self.assertEqual(struct.unpack_from('<4sII', raw), (b'glTF', 2, len(raw)))
        size, kind = struct.unpack_from('<I4s', raw, 12)
        self.assertEqual(kind, b'JSON')
        self.assertEqual(size % 4, 0)
        encoded = json.dumps(doc, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
        self.assertEqual(raw[20:20+size], encoded + b' ' * (-len(encoded) % 4))
        self.assertEqual(struct.unpack_from('<I4s', raw, 20+size), (12, b'BIN\x00'))
        self.assertEqual(raw[28+size:], b'abc\0defghij\0')
        parsed = read_gltf(self.path)
        self.assertEqual(parsed.accessor(0).ravel().tolist(), [97, 98, 99])
        self.assertEqual(parsed.accessor(1).ravel().tolist(), [104, 105, 106])
        self.assertEqual(GLTF2().load_binary(str(self.path)).binary_blob(), b'abc\0defghij\0')

    def test_relative_destination_survives_producer_directory_change(self):
        source = self.path.parent / 'source' / self.path.name
        source.parent.mkdir()
        source.write_bytes(b'original source')
        self.path.write_bytes(b'old export')

        def segments():
            os.chdir(source.parent)
            yield b'data'

        with chdir(self.path.parent):
            write_glb(self.path.name, self.document(4), segments())

        self.assertEqual(source.read_bytes(), b'original source')
        self.assertEqual(GLTF2().load_binary(str(self.path)).binary_blob(), b'data')

    def test_failed_producer_preserves_destination_and_cleans_up(self):
        self.path.write_bytes(b'original')
        def broken():
            yield b'abc'
            raise RuntimeError('producer failed')
        with self.assertRaisesRegex(RuntimeError, 'producer failed'):
            write_glb(self.path, self.document(3), broken())
        self.assertEqual(self.path.read_bytes(), b'original')
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_callback_cannot_change_encoded_buffer_length(self):
        self.path.write_bytes(b'original')
        doc = self.document(8)
        def mutate(_offset):
            doc['buffers'][0]['byteLength'] = 4
        with self.assertRaises(ValueError):
            write_glb(self.path, doc, [b'abcd'], on_segment=mutate)
        self.assertEqual(self.path.read_bytes(), b'original')
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_generator_can_resize_reused_bytearray(self):
        def segments():
            data = bytearray(b'abcd')
            yield data
            data.clear()
            data.extend(b'e')
            yield data
        write_glb(self.path, self.document(5), segments())
        self.assertEqual(GLTF2().load_binary(str(self.path)).binary_blob(), b'abcde\0\0\0')

    def test_generator_can_resize_after_temporary_slice(self):
        def segments():
            data = bytearray(b'abcde')
            yield memoryview(data)[:4]
            data.clear()
            data.extend(b'e')
            yield memoryview(data)[:]
        write_glb(self.path, self.document(5), segments())
        self.assertEqual(GLTF2().load_binary(str(self.path)).binary_blob(), b'abcde\0\0\0')

    def test_caller_owned_view_survives_success_and_error(self):
        data = bytearray(b'abcd')
        view = memoryview(data)
        try:
            write_glb(self.path, self.document(4), [view])
            self.assertEqual(view.tobytes(), b'abcd')
            def fail(_offset):
                raise RuntimeError('callback failed')
            with self.assertRaisesRegex(RuntimeError, 'callback failed'):
                write_glb(self.path, self.document(4), [view], on_segment=fail)
            self.assertEqual(view.tobytes(), b'abcd')
        finally:
            view.release()

    def test_temporary_slice_is_dropped_on_callback_error(self):
        data = bytearray(b'abcd')
        def segments():
            yield memoryview(data)[:]
        def fail(_offset):
            raise RuntimeError('callback failed')
        try:
            write_glb(self.path, self.document(4), segments(), on_segment=fail)
        except RuntimeError:
            data.clear()  # The traceback still holds the writer's frame.
        else:
            self.fail('callback did not fail')

    def test_segment_views_are_released_on_callback_error(self):
        data = bytearray(b'abcd')
        def fail(_offset):
            raise RuntimeError('callback failed')
        try:
            write_glb(self.path, self.document(4), [data], on_segment=fail)
        except RuntimeError as error:
            self.assertEqual(str(error), 'callback failed')
            data.clear()  # The traceback still holds the writer's stack frame.
        else:
            self.fail('callback did not fail')

    def test_limits_and_invalid_lengths_leave_destination_untouched(self):
        self.path.write_bytes(b'old')
        cases = [({'max_segment_bytes': 2}, [b'abc'], 3),
                 ({'max_bin_bytes': 4}, [b'abc', b'd'], 5),
                 ({'max_total_bytes': 32}, [b'abc'], 3),
                 ({'max_json_bytes': 4}, [b'abc'], 3),
                 ({}, [b'abc'], 2)]
        for limits, segments, size in cases:
            with self.subTest(limits=limits, size=size), self.assertRaises(ValueError):
                write_glb(self.path, self.document(size), segments, **limits)
            self.assertEqual(self.path.read_bytes(), b'old')
        with patch('streaming_media_io.GLB_MAX', 64), self.assertRaises(ValueError):
            write_glb(self.path, self.document(3), [b'abc'])
        self.assertEqual(self.path.read_bytes(), b'old')

    def test_generated_segments_use_bounded_python_heap(self):
        chunk_size, count = 8192, 2048
        def segments():
            for _ in range(count):
                yield bytes(chunk_size)
        tracemalloc.start()
        try:
            write_glb(self.path, self.document(chunk_size * count), segments())
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 2 * 1024 * 1024)
        self.assertGreater(self.path.stat().st_size, 16 * 1024 * 1024)


if __name__ == '__main__':
    unittest.main()
