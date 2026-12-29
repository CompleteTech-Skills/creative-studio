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
        original = deepcopy((geometry.meshes[0].positions, geometry.meshes[0].triangles,
                             geometry.meshes[0].attributes, geometry.materials, geometry.images,
                             geometry.textures, geometry.samplers, geometry.extensions_used))
        expected_extensions = ['KHR_materials_clearcoat', 'KHR_texture_transform']

        with tempfile.TemporaryDirectory() as temporary:
            first_path = Path(temporary) / 'authored.glb'
            second_path = Path(temporary) / 'roundtrip.glb'
            export_geometry(geometry, first_path)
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
            export_geometry(imported.geometry, second_path)
            second = read_gltf(second_path).json
            self.assertEqual(second['extensionsUsed'], expected_extensions)
            roundtrip_clearcoat = second['materials'][0]['extensions']['KHR_materials_clearcoat']
            self.assertEqual(roundtrip_clearcoat, clearcoat)
            transform = roundtrip_clearcoat['clearcoatTexture']['extensions']['KHR_texture_transform']
            self.assertEqual(transform['offset'], [0.17, 0.39])
            self.assertEqual(transform['rotation'], 0.61)
            self.assertEqual(transform['scale'], [1.23, 0.84])
            self.assertEqual(transform['texCoord'], 1)

        current = (geometry.meshes[0].positions, geometry.meshes[0].triangles,
                   geometry.meshes[0].attributes, geometry.materials, geometry.images,
                   geometry.textures, geometry.samplers, geometry.extensions_used)
        for before, after in zip(original, current):
            if isinstance(before, np.ndarray):
                np.testing.assert_array_equal(after, before)
            elif isinstance(before, dict) and any(isinstance(value, np.ndarray) for value in before.values()):
                self.assertEqual(after.keys(), before.keys())
                for key in before:
                    np.testing.assert_array_equal(after[key], before[key])
            else:
                self.assertEqual(after, before)


if __name__ == '__main__':
    unittest.main()
