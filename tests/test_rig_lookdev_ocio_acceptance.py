"""Offline acceptance of the shared constant MaterialX and glTF factors."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from lookdev_contracts import Registry, canonical_bytes
from lookdev_gltf_pbr import translate_material
from lookdev_materialx import export_material, import_material
from test_lookdev_contracts import material


def resolved(value):
    data = canonical_bytes(value)
    registry = Registry([('material.json', data)])
    return registry.effective_material(registry.reference(value['id'], value['version']))


class MaterialXGltfAcceptanceTests(unittest.TestCase):
    def test_shared_factors_roundtrip(self):
        for coat in ({'weight': 0.73, 'roughness': 0.21},
                     {'weight': 0.0, 'roughness': 0.0}):
            with self.subTest(coat=coat):
                source = material()
                source['surface'].update(base_color=[0.13, 0.42, 0.91, 1.0],
                                         metallic=0.37, roughness=0.19,
                                         clearcoat=copy.deepcopy(coat))
                original = copy.deepcopy(source)
                direct_effective = resolved(source)
                direct_before = copy.deepcopy(direct_effective)
                direct = translate_material(direct_effective)

                xml = export_material(source)
                self.assertIsInstance(xml, bytes)
                self.assertEqual(xml, export_material(copy.deepcopy(source)))
                imported = import_material(xml)
                imported_before = copy.deepcopy(imported)
                self.assertEqual(xml, export_material(imported))
                effective = resolved(imported)
                effective_before = copy.deepcopy(effective)
                actual, names = translate_material(effective)

                expected = {
                    'pbrMetallicRoughness': {'baseColorFactor': [0.13, 0.42, 0.91, 1.0],
                                             'metallicFactor': 0.37, 'roughnessFactor': 0.19},
                    'alphaMode': 'OPAQUE', 'doubleSided': False,
                }
                expected_names = []
                if coat['weight']:
                    expected['extensions'] = {'KHR_materials_clearcoat': {
                        'clearcoatFactor': 0.73, 'clearcoatRoughnessFactor': 0.21}}
                    expected_names = ['KHR_materials_clearcoat']
                self.assertEqual(actual, expected)
                self.assertEqual(names, expected_names)
                self.assertEqual((actual, names), direct)
                self.assertEqual(source, original)
                self.assertEqual(imported, imported_before)
                self.assertEqual(effective, effective_before)
                self.assertEqual(direct_effective, direct_before)


if __name__ == '__main__':
    unittest.main()
