import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_gltf_variants import attach_variants, read_variants
from lookdev_variant_glb import read_variant_glb, replace_variant_glb
from rig_gltf import GltfBuilder, read_gltf


class VariantGlbFilesTests(unittest.TestCase):
    def fixture(self, path):
        builder = GltfBuilder()
        positions = builder.accessor(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]], 'VEC3', target=34962,
            bounds=True)
        indices = builder.accessor([0, 1, 2], 'SCALAR', component=5123,
                                   target=34963)
        positions_2 = builder.accessor(
            [[0, 0, 1], [1, 0, 1], [0, 1, 1]], 'VEC3', target=34962,
            bounds=True)
        indices_2 = builder.accessor([0, 2, 1], 'SCALAR', component=5123,
                                     target=34963)
        builder.json.update({
            'materials': [{'name': 'shared-a'}, {'name': 'shared-b'}],
            'meshes': [{'name': 'two primitive mesh', 'primitives': [
                {'attributes': {'POSITION': positions}, 'indices': indices,
                 'material': 0, 'extras': {'primitive': 'first'},
                 'extensions': {'EXT_fixture_primitive': {'keep': [1, 2]}}},
                {'attributes': {'POSITION': positions_2}, 'indices': indices_2,
                 'material': 1, 'extras': {'primitive': 'second'}}]}],
            'nodes': [{'mesh': 0}], 'scenes': [{'nodes': [0]}], 'scene': 0,
            'extras': {'document': {'keep': True}},
            'extensions': {'EXT_fixture_root': {'opaque': {'bytes': [3, 4]}}},
            # Duplicate registration exercises normalization by the JSON helper.
            'extensionsUsed': ['EXT_fixture_root', 'KHR_materials_variants',
                               'KHR_materials_variants'],
        })
        entries = [
            {'name': 'paint', 'extras': {'catalog': 17}},
            {'name': 'metal', 'extras': {'catalog': 23}},
        ]
        assignments = [
            {'mesh': 0, 'primitive': 0,
             'mappings': [{'material': 1, 'variants': [0]},
                          {'material': 0, 'variants': [1]}]},
            {'mesh': 0, 'primitive': 1,
             'mappings': [{'material': 1, 'variants': [0]},
                          {'material': 0, 'variants': [1]}]},
        ]
        builder.json = attach_variants(builder.json, entries, assignments)
        builder.json['extensionsUsed'] = [
            'EXT_fixture_root', 'KHR_materials_variants',
            'KHR_materials_variants']
        builder.write(path)
        return entries, assignments

    def test_replace_reordered_variants_preserves_glb_payload_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.glb'
            destination = Path(directory) / 'reordered.glb'
            entries, assignments = self.fixture(source)
            original = read_gltf(source)
            before_json = copy.deepcopy(original.json)
            before_buffers = list(original.buffers)

            reordered = list(reversed(entries))
            remapped = copy.deepcopy(assignments)
            for assignment in remapped:
                for mapping in assignment['mappings']:
                    mapping['variants'] = [1 - index for index in mapping['variants']]

            self.assertEqual(read_variant_glb(source), (entries, assignments))
            self.assertEqual(replace_variant_glb(source, destination, reordered,
                                                  remapped), destination)

            reopened = read_gltf(destination)
            self.assertEqual(read_variant_glb(destination), (reordered, remapped))
            after_entries, after_assignments = read_variants(reopened.json)
            self.assertEqual(after_entries, reordered)
            self.assertEqual(after_assignments, remapped)
            self.assertEqual(reopened.buffers, before_buffers)
            self.assertEqual(reopened.json['accessors'], before_json['accessors'])
            self.assertEqual(reopened.json['bufferViews'], before_json['bufferViews'])
            self.assertEqual(reopened.json['materials'], before_json['materials'])
            self.assertEqual(reopened.json['extras'], before_json['extras'])
            self.assertEqual(reopened.json['extensions']['EXT_fixture_root'],
                             before_json['extensions']['EXT_fixture_root'])
            for mesh_index, mesh in enumerate(before_json['meshes']):
                for primitive_index, primitive in enumerate(mesh['primitives']):
                    changed_primitive = reopened.json['meshes'][mesh_index]['primitives'][primitive_index]
                    self.assertEqual(changed_primitive['attributes'], primitive['attributes'])
                    self.assertEqual(changed_primitive['indices'], primitive['indices'])
                    self.assertEqual(changed_primitive['material'], primitive['material'])
                    np.testing.assert_array_equal(
                        reopened.accessor(changed_primitive['attributes']['POSITION']),
                        original.accessor(primitive['attributes']['POSITION']))
                    np.testing.assert_array_equal(
                        reopened.accessor(changed_primitive['indices']),
                        original.accessor(primitive['indices']))
                    self.assertEqual(changed_primitive.get('extras'), primitive.get('extras'))
                    self.assertEqual(
                        changed_primitive.get('extensions', {}).get('EXT_fixture_primitive'),
                        primitive.get('extensions', {}).get('EXT_fixture_primitive'))
            self.assertEqual(reopened.json['extensionsUsed'].count(
                'KHR_materials_variants'), 1)
            self.assertEqual(reopened.json['extensionsUsed'].count(
                'EXT_fixture_root'), 1)

    def test_invalid_references_and_existing_destination_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.glb'
            destination = Path(directory) / 'existing.glb'
            entries, assignments = self.fixture(source)
            invalid = copy.deepcopy(assignments)
            invalid[1]['mappings'][0]['material'] = 99
            with self.assertRaises(ValueError):
                replace_variant_glb(source, Path(directory) / 'invalid.glb',
                                    entries, invalid)
            self.assertFalse((Path(directory) / 'invalid.glb').exists())

            sentinel = b'existing output must survive'
            destination.write_bytes(sentinel)
            with self.assertRaises((FileExistsError, ValueError)):
                replace_variant_glb(source, destination, entries, assignments)
            self.assertEqual(destination.read_bytes(), sentinel)

    def test_truncated_input_is_rejected_without_publishing(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'truncated.glb'
            destination = Path(directory) / 'output.glb'
            complete = Path(directory) / 'complete.glb'
            self.fixture(complete)
            source.write_bytes(complete.read_bytes()[:-5])
            with self.assertRaises(ValueError):
                read_variant_glb(source)
            with self.assertRaises(ValueError):
                replace_variant_glb(source, destination, [], [])
            self.assertFalse(destination.exists())


if __name__ == '__main__':
    unittest.main()
