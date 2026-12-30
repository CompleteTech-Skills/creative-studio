"""Regression for combined resolved LookDev factors translated to glTF."""
import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_contracts import default_surface
from lookdev_gltf_pbr import translate_material
from rig_errors import RigError
from test_rig_lookdev_gltf_pbr import effective


class CombinedFactorsTests(unittest.TestCase):
    def test_combined_surface_factors_are_translated_independently(self):
        surface = default_surface()
        surface.update(base_color=[0.2, 0.4, 0.8, 0.75], opacity=0.5,
                       alpha_mode='BLEND',
                       metallic=0.35, roughness=0.27, ior=1.7,
                       clearcoat={'weight': 0.45, 'roughness': 0.18},
                       transmission=0.65,
                       volume={'thickness_meters': 0.12,
                               'attenuation_distance_meters': 3.4,
                               'attenuation_color': [0.3, 0.65, 0.9]})
        resolved = effective(surface)
        before = copy.deepcopy(resolved)

        material, used = translate_material(
            resolved, mesh_to_world=[[2, 0, 0], [0, 2, 0], [0, 0, 2]])

        self.assertEqual(material, {
            'pbrMetallicRoughness': {
                'baseColorFactor': [0.2, 0.4, 0.8, 0.375],
                'metallicFactor': 0.35,
                'roughnessFactor': 0.27,
            },
            'alphaMode': 'BLEND',
            'doubleSided': False,
            'extensions': {
                'KHR_materials_clearcoat': {
                    'clearcoatFactor': 0.45,
                    'clearcoatRoughnessFactor': 0.18,
                },
                'KHR_materials_ior': {'ior': 1.7},
                'KHR_materials_transmission': {'transmissionFactor': 0.65},
                'KHR_materials_volume': {
                    'thicknessFactor': 0.06,
                    'attenuationDistance': 3.4,
                    'attenuationColor': [0.3, 0.65, 0.9],
                },
            },
        })
        self.assertEqual(used, [
            'KHR_materials_clearcoat', 'KHR_materials_ior',
            'KHR_materials_transmission', 'KHR_materials_volume'])
        self.assertEqual(resolved, before)

        material['extensions']['KHR_materials_volume']['attenuationColor'][0] = 0.99
        self.assertEqual(resolved, before)

        default_material, default_used = translate_material(effective(default_surface()))
        self.assertNotIn('extensions', default_material)
        self.assertEqual(default_used, [])

        with self.assertRaises(RigError):
            translate_material(resolved, mesh_to_world=[[2, 0, 0], [0, 1, 0], [0, 0, 2]])


if __name__ == '__main__':
    unittest.main()
