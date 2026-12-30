"""Offline fixture provenance carried by the Blender worker and roundtrip GLB."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from rig_gltf import GltfBuilder, read_gltf
from rig_import import load_character_model


class TextBlock:
    def __init__(self, value):
        self.value = value

    def as_string(self):
        return self.value


class FixtureMetadataTests(unittest.TestCase):
    def setUp(self):
        self.texts = {}
        bpy = types.ModuleType('bpy')
        bpy.data = types.SimpleNamespace(texts=types.SimpleNamespace(get=self.texts.get))
        mathutils = types.ModuleType('mathutils')
        mathutils.Vector = lambda value: value
        mathutils.Matrix = types.SimpleNamespace(Identity=lambda size: None)
        self.modules = patch.dict(sys.modules, {'bpy': bpy, 'mathutils': mathutils})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        spec = importlib.util.spec_from_file_location('rig_blender_worker_fixture_test', ROOT / 'scripts/rig_blender_worker.py')
        self.worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.worker)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_manifest_mark_requires_true_boolean_and_damaged_text_is_ignored(self):
        class Object:
            def __init__(self, mark): self.mark = mark
            def get(self, key): return self.mark if key == 'hatchFixture' else None

        for text, expected in (
            (json.dumps({'source': {'fixture': True}}), True),
            (json.dumps({'source': {'fixture': False}}), False),
            (json.dumps({'source': {'fixture': 1}}), False),
            (json.dumps({'source': {'fixture': 'true'}}), False),
            ('{broken', False),
            (json.dumps({'source': []}), False),
            ('', False),
        ):
            with self.subTest(text=text):
                self.texts['HATCH_RIG_MANIFEST.json'] = TextBlock(text)
                self.assertIs(self.worker.source_fixture_mark(), expected)
                self.assertTrue(self.worker.scene_fixture_mark([Object(True)]))
        self.texts.clear()
        self.assertFalse(self.worker.source_fixture_mark())
        self.assertTrue(self.worker.scene_fixture_mark([Object(True)]))
        self.assertFalse(self.worker.scene_fixture_mark([Object(1)]))
        self.texts['HATCH_RIG_MANIFEST.json'] = TextBlock(json.dumps({'source': {'fixture': True}}))
        self.assertTrue(self.worker.scene_fixture_mark([Object(False)]))

    def make_glb(self, path):
        builder = GltfBuilder()
        # Locally produced, aligned binary payload and native importer-visible mesh.
        position = builder.accessor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], 'VEC3', bounds=True)
        times = builder.accessor([0., 1.], 'SCALAR', bounds=True)
        translations = builder.accessor([[0., 0., 0.], [1., 0., 0.]], 'VEC3')
        builder.json.update({
            'nodes': [{'mesh': 0, 'name': 'triangle'}],
            'meshes': [{'primitives': [{'attributes': {'POSITION': position}}]}],
            'scenes': [{'nodes': [0]}], 'scene': 0,
            'animations': [{'name': 'move', 'samplers': [{'input': times, 'output': translations}],
                           'channels': [{'sampler': 0, 'target': {'node': 0, 'path': 'translation'}}]}],
        })
        builder.json['asset']['extras'] = {'kept': {'source': 'local'}}
        builder.write(path)

    def test_marking_roundtrip_glb_preserves_payload_and_existing_extras(self):
        path = self.root / 'roundtrip.glb'
        self.make_glb(path)
        original = read_gltf(path)
        original_binary = original.buffers[0]
        original_doc = original.json
        self.worker.mark_glb_fixture(path)
        updated = read_gltf(path)
        self.assertIs(updated.json['asset']['extras']['hatchSource']['fixture'], True)
        self.assertEqual(updated.json['asset']['extras']['kept'], {'source': 'local'})
        self.assertEqual(updated.buffers[0], original_binary)
        self.assertEqual(updated.json['meshes'], original_doc['meshes'])
        self.assertEqual(updated.json['animations'], original_doc['animations'])
        self.assertEqual(updated.json['nodes'], original_doc['nodes'])
        self.assertEqual(updated.json['buffers'], original_doc['buffers'])
        self.assertEqual(updated.json['bufferViews'], original_doc['bufferViews'])
        self.assertTrue(load_character_model(path).report['fixture'])
        for view in updated.json['bufferViews']:
            self.assertEqual(view.get('byteOffset', 0) % 4, 0)

    def test_unmarked_roundtrip_is_byte_identical(self):
        path = self.root / 'ordinary.glb'
        self.make_glb(path)
        before = path.read_bytes()
        self.texts.clear()
        class OrdinaryObject:
            def get(self, key): return False
        fixture = self.worker.scene_fixture_mark([OrdinaryObject()])
        self.worker.mark_glb_fixture(path, fixture=fixture)
        self.assertEqual(path.read_bytes(), before)
        self.assertNotIn('hatchSource', read_gltf(path).json['asset'].get('extras', {}))
        self.assertFalse(load_character_model(path).report['fixture'])


if __name__ == '__main__':
    unittest.main()
