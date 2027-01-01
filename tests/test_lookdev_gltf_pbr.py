"""Focused contract tests for constant resolved LookDev material translation."""
import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_contracts import Registry, canonical_bytes, default_surface
from lookdev_gltf_pbr import translate_material
from rig_errors import RigError
from test_lookdev_contracts import material as resource_material, common, policy, reference


def effective(surface=None):
    return {'surface': surface if surface is not None else default_surface(),
            'texture_slots': {}, 'graph': None, 'render_policy': policy()}


class GltfSpecularTests(unittest.TestCase):
    def test_default_specular_keeps_core_material_without_extension(self):
        material, used = translate_material(effective())
        self.assertNotIn('extensions', material)
        self.assertEqual(used, [])

    def test_tinted_highlights_and_zero_strength(self):
        for specular, expected in (
                ({'strength': 0.35, 'color': [0.2, 0.6, 0.9]},
                 {'specularFactor': 0.35, 'specularColorFactor': [0.2, 0.6, 0.9]}),
                ({'strength': 0, 'color': [1, 1, 1]},
                 {'specularFactor': 0})):
            surface = default_surface()
            surface['specular'] = specular
            before = copy.deepcopy(surface)
            material, used = translate_material(effective(surface))
            self.assertEqual(material['extensions']['KHR_materials_specular'], expected)
            self.assertEqual(used, ['KHR_materials_specular'])
            self.assertEqual(surface, before)

    def test_specular_combines_with_ior_and_clearcoat_on_resolved_inherited_material(self):
        base = resource_material()
        base['surface'].update(ior=1.7, clearcoat={'weight': 0.4, 'roughness': 0.25},
                               specular={'strength': 0.6, 'color': [0.8, 0.3, 0.1]})
        base['render_policy']['required_features'] = [
            'metallic-roughness', 'specular', 'ior', 'clearcoat']
        instance = dict(**common('material-instance3d', 'instance'),
                        base_material=reference(base), overrides={}, render_policy=policy())
        instance['dependencies'] = [instance['base_material']]
        resolved = Registry([(reference(base)['path'], canonical_bytes(base)),
                             ('instance.json', canonical_bytes(instance))]).effective_material(reference(instance))
        material, used = translate_material(resolved)
        self.assertEqual(used, ['KHR_materials_clearcoat', 'KHR_materials_ior',
                                'KHR_materials_specular'])
        self.assertEqual(material['extensions']['KHR_materials_specular'],
                         {'specularFactor': 0.6, 'specularColorFactor': [0.8, 0.3, 0.1]})

    def test_out_of_range_specular_factors_fail_without_clipping(self):
        for specular in (
                {'strength': 1.01, 'color': [1, 1, 1]},
                {'strength': -0.01, 'color': [1, 1, 1]},
                {'strength': 0.5, 'color': [1.01, 1, 1]},
                {'strength': 0.5, 'color': [1, -0.01, 1]}):
            surface = default_surface()
            surface['specular'] = specular
            with self.subTest(specular=specular), self.assertRaises(RigError):
                translate_material(effective(surface))

    def test_unsupported_texture_and_other_active_lobes_still_fail(self):
        surface = default_surface()
        surface['specular'] = {'strength': 0.5, 'color': [1, 1, 1], 'texture': {}}
        with self.assertRaises(RigError):
            translate_material(effective(surface))
        for field, value in (
                ('emission', {'color': [1, 1, 1], 'strength_watts_per_square_meter': 1}),
                ('sheen', {'weight': 0.5, 'color': [1, 1, 1], 'roughness': 0.5}),
                ('anisotropy', {'strength': 0.5, 'rotation': 0}),
                ('iridescence', {'weight': 0.5, 'thickness_min_nm': 100,
                                 'thickness_max_nm': 200})):
            surface = default_surface()
            surface[field] = value
            with self.subTest(field=field), self.assertRaises(RigError):
                translate_material(effective(surface))


if __name__ == '__main__':
    unittest.main()
