from copy import deepcopy
import io
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from rig_test_helpers import fixture
from rig_errors import RigError
from rig_gltf import GltfBuilder, _export_geometry, build_static_gltf, export_geometry, export_gltf, read_gltf
from rig_interop import validate_gltf
from rig_models import TextureImage


class ExportExtensionsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name, animated=False)
        self.geometry = self.rig.geometry
        png = io.BytesIO()
        Image.new('RGBA', (2, 2), (255, 30, 50, 255)).save(png, format='PNG')
        self.geometry.images = [TextureImage('texture.png', 'image/png', png.getvalue())]
        self.geometry.samplers = [{}]
        self.geometry.textures = [{'source': 0, 'sampler': 0}]
        self.geometry.meshes[0].attributes['TEXCOORD_0'] = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
        transform = {'KHR_texture_transform': {'offset': [0.1, 0.2]}}
        self.geometry.materials[0]['pbrMetallicRoughness'] = {
            'baseColorTexture': {'index': 0, 'extensions': deepcopy(transform)}}
        self.geometry.materials[0]['extensions'] = {
            'KHR_materials_clearcoat': {'clearcoatFactor': 0.5,
                'clearcoatTexture': {'index': 0, 'extensions': deepcopy(transform)}}}

    def test_both_exports_merge_extensions_and_do_not_mutate_geometry(self):
        for explicit, expected in [([], ['KHR_materials_clearcoat', 'KHR_texture_transform']),
                                   (['VENDOR_other', 'KHR_texture_transform', 'VENDOR_other'],
                                    ['VENDOR_other', 'KHR_texture_transform', 'KHR_materials_clearcoat'])]:
            for export, model in ((export_geometry, self.geometry), (export_gltf, self.rig)):
                with self.subTest(explicit=explicit, export=export.__name__):
                    self.geometry.extensions_used = explicit.copy()
                    before = deepcopy((self.geometry.materials, self.geometry.textures,
                                       self.geometry.samplers, self.geometry.extensions_used))
                    for iteration in range(2):
                        path = Path(self.temp.name) / f'{export.__name__}-{iteration}.glb'
                        export(model, path)
                        doc = read_gltf(path).json
                        self.assertEqual(doc['extensionsUsed'], expected)
                        self.assertNotIn('extensionsRequired', doc)
                    self.assertEqual((self.geometry.materials, self.geometry.textures,
                                      self.geometry.samplers, self.geometry.extensions_used), before)

    def test_nested_payloads_textures_and_samplers_and_material_exclusion(self):
        self.geometry.textures[0]['extensions'] = {'VENDOR_texture': {'nested': [
            {'extensions': {'VENDOR_nested': {}}}]}}
        self.geometry.samplers[0]['extensions'] = {'VENDOR_sampler': {}}
        expected = ['KHR_materials_clearcoat', 'KHR_texture_transform', 'VENDOR_nested',
                    'VENDOR_sampler', 'VENDOR_texture']
        self.assertEqual(build_static_gltf(self.geometry).json['extensionsUsed'], expected)
        builder = GltfBuilder()
        builder.json['extensionsRequired'] = ['VENDOR_required']
        _export_geometry(builder, self.geometry, include_materials=False)
        self.assertNotIn('materials', builder.json)
        self.assertEqual(builder.json['extensionsUsed'], ['VENDOR_nested', 'VENDOR_sampler', 'VENDOR_texture'])
        self.assertEqual(builder.json['extensionsRequired'], ['VENDOR_required'])

    def test_tuple_payload_extensions_survive_both_exports(self):
        self.geometry.textures[0]['extensions'] = {
            'VENDOR_texture': {'nested': ({'extensions': {'VENDOR_nested': {}}},)}}
        for export, model in ((export_geometry, self.geometry), (export_gltf, self.rig)):
            with self.subTest(export=export.__name__):
                path = Path(self.temp.name) / (export.__name__ + '-tuple.glb')
                export(model, path)
                doc = read_gltf(path).json
                self.assertIn('VENDOR_nested', doc['textures'][0]['extensions']
                              ['VENDOR_texture']['nested'][0]['extensions'])
                self.assertIn('VENDOR_nested', doc['extensionsUsed'])

    def test_extras_survive_export_without_declaring_metadata_as_extensions(self):
        metadata = {'extensions': {'editorSettings': {}},
                    'history': [{'extensions': {'previousSettings': {}}}]}
        self.geometry.materials = [{'extras': metadata}]
        self.geometry.textures[0]['extras'] = metadata
        self.geometry.samplers[0]['extras'] = metadata
        for export, model in ((export_geometry, self.geometry), (export_gltf, self.rig)):
            with self.subTest(export=export.__name__):
                path = Path(self.temp.name) / (export.__name__ + '-extras.glb')
                export(model, path)
                doc = read_gltf(path).json
                for key in ('materials', 'textures', 'samplers'):
                    self.assertEqual(doc[key][0]['extras'], metadata)
                self.assertNotIn('extensionsUsed', doc)

    def test_plain_material_omits_declaration_and_validation_still_runs(self):
        self.geometry.materials = [{}]
        self.geometry.textures = []
        self.geometry.samplers = []
        self.assertNotIn('extensionsUsed', build_static_gltf(self.geometry).json)
        self.geometry.meshes[0].material = 999
        with self.assertRaises(RigError):
            build_static_gltf(self.geometry)

    @unittest.skipUnless(os.environ.get('HATCH_RIG_INTEROP_TEST') == '1', 'Requires Khronos validator')
    def test_khronos_accepts_discovered_extensions_for_both_exports(self):
        for export, model in ((export_geometry, self.geometry), (export_gltf, self.rig)):
            with self.subTest(export=export.__name__):
                path = Path(self.temp.name) / (export.__name__ + '-validator.glb')
                export(model, path)
                self.assertEqual(read_gltf(path).json['extensionsUsed'],
                                 ['KHR_materials_clearcoat', 'KHR_texture_transform'])
                report = validate_gltf(path)
                self.assertEqual(report['issues']['numErrors'], 0, report)


if __name__ == '__main__':
    unittest.main()
