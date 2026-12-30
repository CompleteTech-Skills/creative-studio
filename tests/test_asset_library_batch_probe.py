"""Focused offline contracts for bounded, read-only asset library batch probes."""
from pathlib import Path
import json
import struct
import tempfile
import unittest
from unittest.mock import patch

from asset_library import AssetLibrary
from asset_library_import import ImportPipeline, MAX_BATCH_PROBE_ITEMS, MAX_BATCH_PROBE_BYTES
from rig_errors import RigError


class AssetLibraryBatchProbeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.library.upgrade_storage()
        self.pipeline = ImportPipeline(self.library)

    def glb(self, name='triangle.glb', padding=0):
        # Valid minimal GLB with one static triangle and no external resources.
        json_bytes = json.dumps({
            'asset': {'version': '2.0', 'extras': {'padding': 'x' * padding}},
            'scene': 0, 'scenes': [{'nodes': [0]}],
            'nodes': [{'mesh': 0}], 'meshes': [{'primitives': [{'attributes': {'POSITION': 0}}]}],
            'buffers': [{'byteLength': 36}],
            'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': 36, 'target': 34962}],
            'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3',
                           'min': [0, 0, 0], 'max': [1, 1, 0]}],
        }, separators=(',', ':')).encode()
        json_bytes += b' ' * (-len(json_bytes) % 4)
        binary = struct.pack('<9f', 0, 0, 0, 1, 0, 0, 0, 1, 0)
        total = 12 + 8 + len(json_bytes) + 8 + len(binary)
        path = self.root / name
        path.write_bytes(struct.pack('<4sII', b'glTF', 2, total)
                         + struct.pack('<I4s', len(json_bytes), b'JSON') + json_bytes
                         + struct.pack('<I4s', len(binary), b'BIN\x00') + binary)
        return path

    def external_gltf(self, name='external.gltf'):
        (self.root / 'triangle.bin').write_bytes(struct.pack('<9f', 0, 0, 0, 1, 0, 0, 0, 1, 0))
        path = self.root / name
        path.write_text(json.dumps({
            'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}],
            'nodes': [{'mesh': 0}], 'meshes': [{'primitives': [{'attributes': {'POSITION': 0}}]}],
            'buffers': [{'uri': 'triangle.bin', 'byteLength': 36}],
            'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': 36, 'target': 34962}],
            'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3',
                           'min': [0, 0, 0], 'max': [1, 1, 0]}],
        }), encoding='utf-8')
        return path

    def obj(self, name='triangle.obj'):
        path = self.root / name
        path.write_text('o Triangle\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n', encoding='utf-8')
        return path

    def test_real_formats_are_probed_in_input_order_without_publication(self):
        sources = [self.glb(), self.external_gltf(), self.obj()]
        report = self.pipeline.probe_batch(sources)
        self.assertEqual([entry['index'] for entry in report['results']], [0, 1, 2])
        self.assertEqual([entry['probe']['format'] for entry in report['results']], ['glb', 'gltf', 'obj'])
        self.assertEqual([entry['probe']['geometry_validated'] for entry in report['results']],
                         [False, False, True])
        self.assertIsNone(report['stopped'])
        self.assertEqual(self.library.list_references(), [])

    def test_repeated_selection_remains_repeated_and_keeps_original_indices(self):
        source = self.glb()
        report = self.pipeline.probe_batch([source, source])
        self.assertEqual([entry['index'] for entry in report['results']], [0, 1])
        self.assertEqual([entry['probe']['files'][0]['sha256'] for entry in report['results']],
                         [report['results'][0]['probe']['files'][0]['sha256']] * 2)
        self.assertEqual(self.library.list_references(), [])

    def test_missing_dependency_is_indexed_and_neighbors_are_probed(self):
        valid = self.glb()
        missing = self.external_gltf()
        (self.root / 'triangle.bin').unlink()
        report = self.pipeline.probe_batch([valid, missing, valid])
        self.assertEqual([entry['index'] for entry in report['results']], [0, 1, 2])
        self.assertIn('probe', report['results'][0])
        self.assertIn('error', report['results'][1])
        self.assertIn('probe', report['results'][2])
        self.assertEqual(self.library.list_references(), [])

    def test_item_count_is_rejected_before_opening_any_source(self):
        sources = [self.root / 'does-not-exist.glb'] * (MAX_BATCH_PROBE_ITEMS + 1)
        with patch('asset_library_import.read_source_bytes') as opened:
            with self.assertRaises(RigError):
                self.pipeline.probe_batch(sources)
        opened.assert_not_called()

    def test_cumulative_inventory_budget_stops_at_index_and_does_not_publish(self):
        first, second, later = (self.glb('first.glb'), self.glb('second.glb', padding=16),
                                self.glb('later.glb'))
        first_bytes, second_bytes = first.stat().st_size, second.stat().st_size
        remaining = second_bytes - first_bytes - 1
        budget = first_bytes + remaining
        self.assertGreater(remaining, 0)
        self.assertGreater(second_bytes, first_bytes)
        report = self.pipeline.probe_batch([first, second, later], max_inventory_bytes=budget)
        self.assertEqual([entry['index'] for entry in report['results']], [0, 1])
        self.assertIn('probe', report['results'][0])
        self.assertIn('error', report['results'][1])
        self.assertEqual(report['stopped'], 'budget_exhausted')
        self.assertEqual(report['stop_index'], 1)
        self.assertEqual(report['inventory_bytes'], first_bytes)
        self.assertLessEqual(report['inventory_bytes'], MAX_BATCH_PROBE_BYTES)
        self.assertEqual(self.library.list_references(), [])

    def test_cancellation_is_indexed_and_stops_before_next_input(self):
        first, second = self.glb('first.glb'), self.glb('second.glb')
        calls = 0

        def cancel_on_second_item():
            nonlocal calls
            calls += 1
            return calls >= 4

        self.pipeline = ImportPipeline(self.library, cancelled=cancel_on_second_item)
        report = self.pipeline.probe_batch([first, second])
        self.assertEqual(report['stopped'], 'cancelled')
        self.assertEqual(report['stop_index'], 1)
        self.assertEqual([entry['index'] for entry in report['results']], [0, 1])
        self.assertIn('error', report['results'][1])
        self.assertEqual(self.library.list_references(), [])

    def test_batch_limits_are_positive_and_below_hard_ceilings(self):
        source = self.glb()
        for kwargs in ({'max_items': 0}, {'max_items': MAX_BATCH_PROBE_ITEMS + 1},
                       {'max_inventory_bytes': 0}, {'max_inventory_bytes': MAX_BATCH_PROBE_BYTES + 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(RigError):
                self.pipeline.probe_batch([source], **kwargs)


if __name__ == '__main__':
    unittest.main()
