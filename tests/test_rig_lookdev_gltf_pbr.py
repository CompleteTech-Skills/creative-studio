"""Offline tests for the resolved LookDev to glTF factor adapter."""
import copy
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_contracts import default_surface
from lookdev_gltf_pbr import translate_material
from rig_errors import RigError
from lookdev_contracts import Registry, canonical_bytes
from test_lookdev_contracts import material as resource_material, common, policy, reference


def effective(surface=None):
    return {'surface': surface or default_surface(), 'texture_slots': {}, 'graph': None,
            'render_policy': policy()}


class GltfPbrTests(unittest.TestCase):
    def test_coated_dielectric(self):
        s = default_surface()
        s.update(ior=1.33, clearcoat={'weight': 0.8, 'roughness': 0.2})
        material, used = translate_material(effective(s))
        self.assertEqual(material['extensions'], {
            'KHR_materials_clearcoat': {'clearcoatFactor': 0.8, 'clearcoatRoughnessFactor': 0.2},
            'KHR_materials_ior': {'ior': 1.33}})
        self.assertEqual(used, ['KHR_materials_clearcoat', 'KHR_materials_ior'])

    def test_tinted_glass_preserves_meters(self):
        s = default_surface()
        s.update(transmission=0.95, volume={'thickness_meters': 0.012,
                 'attenuation_distance_meters': 2.4, 'attenuation_color': [0.3, 0.7, 1.0]})
        material, used = translate_material(effective(s), mesh_to_world=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(material['extensions'], {
            'KHR_materials_transmission': {'transmissionFactor': 0.95},
            'KHR_materials_volume': {'thicknessFactor': 0.012, 'attenuationDistance': 2.4,
                                     'attenuationColor': [0.3, 0.7, 1.0]}})
        self.assertEqual(used, ['KHR_materials_transmission', 'KHR_materials_volume'])

    def test_core_and_alpha(self):
        s = default_surface()
        s.update(alpha_mode='MASK', opacity=0.5, alpha_cutoff=0.3, double_sided=True)
        s['base_color'][3] = 0.8
        before = copy.deepcopy(s)
        material, used = translate_material(effective(s))
        self.assertEqual(material, {'pbrMetallicRoughness': {'baseColorFactor': [0.8, 0.8, 0.8, 0.4],
                         'metallicFactor': 0.0, 'roughnessFactor': 0.5},
                         'alphaMode': 'MASK', 'alphaCutoff': 0.3, 'doubleSided': True})
        self.assertEqual(used, [])
        self.assertEqual(s, before)

    def test_volume_transform(self):
        s = default_surface()
        s.update(transmission=1, volume={'thickness_meters': 0.1,
                 'attenuation_distance_meters': 2, 'attenuation_color': [1, 1, 1]})
        mat, _ = translate_material(effective(s), mesh_to_world=[[2, 0, 0], [0, 2, 0], [0, 0, 2]])
        self.assertEqual(mat['extensions']['KHR_materials_volume']['thicknessFactor'], 0.05)
        self.assertEqual(mat['extensions']['KHR_materials_volume']['attenuationDistance'], 2)
        for transform in (None, [[2, 0, 0], [0, 1, 0], [0, 0, 2]],
                          [[1, 0.1, 0], [0, 1, 0], [0, 0, 1]],
                          [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
                          [[0, 0, 0], [0, 0, 0], [0, 0, 0]]):
            with self.subTest(transform=transform), self.assertRaises(RigError):
                translate_material(effective(s), mesh_to_world=transform)

    def test_double_sided_volume_is_unsupported_but_thin_surface_is_supported(self):
        s = default_surface()
        s.update(transmission=1, double_sided=True, volume={'thickness_meters': 0.1,
                 'attenuation_distance_meters': 2, 'attenuation_color': [1, 1, 1]})
        with self.assertRaises(RigError) as error:
            translate_material(effective(s), mesh_to_world=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.assertIn('Double-sided', str(error.exception))
        del s['volume']
        mat, used = translate_material(effective(s))
        self.assertTrue(mat['doubleSided'])
        self.assertEqual(used, ['KHR_materials_transmission'])

    def test_strict_policy_rejects_fallback_and_approximations(self):
        for field, value in (('fallback', 'bake'), ('fallback', 'explicit-approximation'),
                             ('allow_approximations', True)):
            resolved = effective()
            resolved['render_policy'][field] = value
            with self.subTest(field=field, value=value):
                with self.assertRaises(RigError) as error:
                    translate_material(resolved)
                self.assertIn('Strict rendering', str(error.exception))

    def test_inherited_required_features_and_policy_validation(self):
        base = resource_material()
        base['render_policy']['required_features'].append('iridescence')
        instance = dict(**common('material-instance3d', 'instance'), base_material=reference(base),
                        overrides={}, render_policy=policy())
        instance['dependencies'] = [instance['base_material']]
        registry = Registry([('ceramic.json', canonical_bytes(base)),
                             ('instance.json', canonical_bytes(instance))])
        resolved = registry.effective_material(reference(instance))
        with self.assertRaises(RigError):
            translate_material(resolved)
        resolved['render_policy']['strict'] = False
        resolved['render_policy']['allow_approximations'] = True
        resolved['render_policy']['fallback'] = 'bake'
        with self.assertRaises(RigError):
            translate_material(resolved)
        resolved['render_policy']['required_features'] = ['metallic-roughness', 'volume']
        translate_material(resolved)
        for invalid in (None, {}, {'required_features': []}):
            resolved['render_policy'] = invalid
            with self.subTest(policy=invalid), self.assertRaises(RigError):
                translate_material(resolved)

    def test_refusals(self):
        cases = []
        for update in (
            {'ior': 0.99}, {'roughness': float('nan')}, {'metallic': True},
            {'transmission': 1, 'volume': {'attenuation_distance_meters': 1, 'attenuation_color': [1, 1, 1]}},
            {'volume': {'thickness_meters': 0.1, 'attenuation_distance_meters': 1, 'attenuation_color': [1, 1, 1]}},
            {'transmission': 1, 'volume': {'thickness_meters': 0, 'attenuation_distance_meters': 1, 'attenuation_color': [1, 1, 1]}},
            {'clearcoat': {'weight': 1.1, 'roughness': 0}},
            {'sheen': {'weight': 0.5, 'color': [1, 1, 1], 'roughness': 0.5}},
            {'emission': {'color': [1, 1, 1], 'strength_watts_per_square_meter': 1}},
            {'normal': {'texture': {}, 'strength': 1, 'orientation': 'opengl-positive-y'}},
        ):
            s = default_surface(); s.update(update); cases.append(effective(s))
        cases.extend([{'kind': 'material-instance3d', 'overrides': {}},
                      {**effective(), 'texture_slots': {'roughness': {}}},
                      {**effective(), 'graph': {'id': 'graph'}}])
        for item in cases:
            with self.subTest(item=item), self.assertRaises(RigError):
                translate_material(item)

    def test_real_glb_export_and_independent_pygltflib_readback(self):
        """The translated subset survives the existing exporter as a real GLB."""
        try:
            from pygltflib import GLTF2
        except ImportError:
            self.skipTest('pygltflib is optional outside the rig test environment')
        from rig_gltf import export_geometry, read_gltf
        from rig_test_helpers import fixture

        base = resource_material()
        base['surface'].update(specular={'strength': 0.65, 'color': [0.2, 0.45, 0.9]},
                               ior=1.42, clearcoat={'weight': 0.25, 'roughness': 0.3})
        instance = dict(**common('material-instance3d', 'instance'), base_material=reference(base),
                        overrides={}, render_policy=policy())
        instance['dependencies'] = [instance['base_material']]
        registry = Registry([('ceramic.json', canonical_bytes(base)),
                             ('instance.json', canonical_bytes(instance))])
        resolved = registry.effective_material(reference(instance))
        translated, used = translate_material(resolved)

        with tempfile.TemporaryDirectory() as tmp:
            rig = fixture(tmp, animated=False)
            rig.geometry.materials = [translated]
            rig.geometry.meshes[0].material = 0
            path = pathlib.Path(tmp) / 'specular.glb'
            export_geometry(rig.geometry, path)
            native = read_gltf(path).json
            self.assertIn('KHR_materials_specular', native['extensionsUsed'])
            self.assertEqual(native['materials'][0], translated)

            independent = GLTF2().load(str(path))
            self.assertEqual(independent.materials[0].extensions['KHR_materials_specular'], {
                'specularFactor': 0.65, 'specularColorFactor': [0.2, 0.45, 0.9]})
            self.assertIn('KHR_materials_ior', independent.materials[0].extensions)
            self.assertIn('KHR_materials_clearcoat', independent.materials[0].extensions)
            self.assertEqual(used, ['KHR_materials_clearcoat', 'KHR_materials_ior',
                                    'KHR_materials_specular'])

    def test_thin_transmission_and_disabled_extensions(self):
        s = default_surface(); s['transmission'] = 1
        mat, used = translate_material(effective(s))
        self.assertEqual(used, ['KHR_materials_transmission'])
        self.assertEqual(mat['extensions']['KHR_materials_transmission']['transmissionFactor'], 1)
        s['transmission'] = 0
        mat, used = translate_material(effective(s))
        self.assertEqual(used, [])
        self.assertNotIn('extensions', mat)


if __name__ == '__main__':
    unittest.main()
