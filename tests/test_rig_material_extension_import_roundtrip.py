"""Material extension declarations and payloads survive a native GLB round trip."""
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from rig_gltf import export_geometry, read_gltf
from rig_import import load_character_model
from rig_models import Geometry, Mesh, TextureImage


class MaterialExtensionImportRoundtripTests(unittest.TestCase):
    def assert_arrays_equal(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for key, array in expected.items():
            np.testing.assert_array_equal(actual[key], array, strict=True, err_msg=key)

    def assert_export_preserves_geometry(self, geometry, path):
        original = deepcopy(geometry)
        export_geometry(geometry, path)

        self.assertEqual(len(geometry.meshes), len(original.meshes))
        for mesh, before in zip(geometry.meshes, original.meshes):
            self.assertEqual(mesh.id, before.id)
            self.assertEqual(mesh.material, before.material)
            self.assertEqual(mesh.name, before.name)
            self.assertEqual(mesh.region, before.region)
            self.assertEqual(mesh.source_node, before.source_node)
            self.assertEqual(mesh.morph_defaults, before.morph_defaults)
            np.testing.assert_array_equal(mesh.positions, before.positions, strict=True)
            np.testing.assert_array_equal(mesh.triangles, before.triangles, strict=True)
            self.assert_arrays_equal(mesh.attributes, before.attributes)
            self.assertEqual(mesh.morphs.keys(), before.morphs.keys())
            for target, attributes in before.morphs.items():
                self.assert_arrays_equal(mesh.morphs[target], attributes)

        self.assertEqual(geometry.materials, original.materials)
        self.assertEqual(geometry.images, original.images)
        self.assertEqual(geometry.textures, original.textures)
        self.assertEqual(geometry.samplers, original.samplers)
        self.assertEqual(geometry.extensions_used, original.extensions_used)

    def test_extensions_and_payloads_survive_import_and_reexport(self):
        clearcoat = {
            'clearcoatFactor': 0.63,
            'clearcoatRoughnessFactor': 0.27,
            'clearcoatTexture': {
                'index': 0,
                'extensions': {
                    'KHR_texture_transform': {
                        'offset': [0.17, 0.39],
                        'rotation': 0.61,
                        'scale': [1.23, 0.84],
                        'texCoord': 1,
                    },
                },
            },
        }
        materials = [{
            'name': 'extension fixture',
            'extensions': {'KHR_materials_clearcoat': clearcoat},
            'pbrMetallicRoughness': {
                'baseColorTexture': {'index': 0},
            },
        }]
        texture_stream = io.BytesIO()
        Image.new('RGBA', (2, 2), (45, 120, 210, 255)).save(texture_stream, format='PNG')
        geometry = Geometry(
            meshes=[Mesh(
                'textured-triangle',
                np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                np.array([[0, 1, 2]]),
                attributes={
                    'TEXCOORD_0': np.array([[0., 0.], [1., 0.], [0., 1.]]),
                    'TEXCOORD_1': np.array([[0.2, 0.1], [0.8, 0.3], [0.4, 0.9]]),
                },
            )],
            materials=materials,
            images=[TextureImage('blue.png', 'image/png', texture_stream.getvalue())],
            textures=[{'source': 0}],
            samplers=[{}],
        )
        expected_extensions = ['KHR_materials_clearcoat', 'KHR_texture_transform']

        with tempfile.TemporaryDirectory() as temporary:
            first_path = Path(temporary) / 'authored.glb'
            second_path = Path(temporary) / 'roundtrip.glb'
            self.assert_export_preserves_geometry(geometry, first_path)
            first = read_gltf(first_path).json
            self.assertEqual(first['extensionsUsed'], expected_extensions)
            self.assertEqual(first['materials'][0]['extensions']['KHR_materials_clearcoat'], clearcoat)
            self.assertEqual(
                first['materials'][0]['extensions']['KHR_materials_clearcoat']['clearcoatTexture']
                ['extensions']['KHR_texture_transform'],
                {'offset': [0.17, 0.39], 'rotation': 0.61, 'scale': [1.23, 0.84], 'texCoord': 1},
            )

            imported = load_character_model(first_path)
            self.assertEqual(imported.geometry.extensions_used, expected_extensions)
            self.assert_export_preserves_geometry(imported.geometry, second_path)
            second = read_gltf(second_path).json
            self.assertEqual(second['extensionsUsed'], expected_extensions)
            roundtrip_clearcoat = second['materials'][0]['extensions']['KHR_materials_clearcoat']
            self.assertEqual(roundtrip_clearcoat, clearcoat)
            transform = roundtrip_clearcoat['clearcoatTexture']['extensions']['KHR_texture_transform']
            self.assertEqual(transform['offset'], [0.17, 0.39])
            self.assertEqual(transform['rotation'], 0.61)
            self.assertEqual(transform['scale'], [1.23, 0.84])
            self.assertEqual(transform['texCoord'], 1)


if __name__ == '__main__':
    unittest.main()
