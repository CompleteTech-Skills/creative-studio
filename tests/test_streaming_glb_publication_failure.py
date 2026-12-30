"""Regression coverage for the final streaming GLB publication boundary."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import streaming_media_io


class StreamingGlbPublicationFailureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'asset.glb'
        self.document = {
            'asset': {'version': '2.0'},
            'buffers': [{'byteLength': 13}],
            'bufferViews': [
                {'buffer': 0, 'byteOffset': 0, 'byteLength': 3},
                {'buffer': 0, 'byteOffset': 4, 'byteLength': 2},
            ],
        }
        self.segments = [b'abc', b'de', b'fghij']

    def assert_valid_staged_glb(self, staged_path):
        staged = Path(staged_path).read_bytes()
        magic, version, total_length = struct.unpack_from('<4sII', staged)
        self.assertEqual((magic, version, total_length), (b'glTF', 2, len(staged)))
        json_length, json_type = struct.unpack_from('<I4s', staged, 12)
        self.assertEqual(json_type, b'JSON')
        json_end = 20 + json_length
        self.assertEqual(json_length % 4, 0)
        self.assertEqual(json.loads(staged[20:json_end].rstrip(b' ')), self.document)
        bin_length, bin_type = struct.unpack_from('<I4s', staged, json_end)
        self.assertEqual(bin_type, b'BIN\0')
        self.assertEqual(bin_length % 4, 0)
        self.assertEqual(staged[json_end + 8:], b'abc\0de\0\0fghij\0\0\0')
        self.assertEqual(len(staged), json_end + 8 + bin_length)

    def test_replace_error_preserves_existing_destination_and_removes_stage(self):
        old_bytes = b'previous published bytes\x00\xff'
        self.path.write_bytes(old_bytes)
        observed = []

        def fail_after_inspecting_stage(source, destination):
            self.assert_valid_staged_glb(source)
            self.assertEqual(Path(destination), self.path)
            observed.append(Path(source).name)
            raise OSError('injected replace failure')

        with patch.object(streaming_media_io.os, 'replace', side_effect=fail_after_inspecting_stage):
            with self.assertRaisesRegex(OSError, 'injected replace failure'):
                streaming_media_io.write_glb(self.path, self.document, self.segments)

        self.assertEqual(len(observed), 1)
        self.assertEqual(self.path.read_bytes(), old_bytes)
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()), ['asset.glb'])

    def test_success_replaces_old_file_with_independently_decoded_glb(self):
        self.path.write_bytes(b'old file')
        streaming_media_io.write_glb(self.path, self.document, self.segments)
        self.assert_valid_staged_glb(self.path)
        self.assertNotEqual(self.path.read_bytes(), b'old file')
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()), ['asset.glb'])

    def test_replace_error_for_missing_destination_leaves_no_output_or_stage(self):
        self.assertFalse(self.path.exists())
        with patch.object(streaming_media_io.os, 'replace', side_effect=OSError('missing target')):
            with self.assertRaisesRegex(OSError, 'missing target'):
                streaming_media_io.write_glb(self.path, self.document, self.segments)
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.path.parent.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
