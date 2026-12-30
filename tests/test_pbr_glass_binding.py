"""Offline binding tests for dimensioned glass presets and glTF volume output."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_contracts import Registry, canonical_bytes
from lookdev_gltf_pbr import translate_material
from pbr_library_material3d import material3d_from_glass_preset, material3d_from_preset
from pbr_library_soft_optics import presets
from pbr_library_polymers import polymer_presets
from rig_errors import RigError


PROVENANCE = dict(origin='authored', tool='glass-binding-test',
                  created_at='2026-10-23T00:00:00Z', source_hashes=[],
                  attribution='Self-authored engineering fixture',
                  license=dict(identifier='CC0-1.0', source='self-authored'))
POLICY = dict(strict=True, allow_approximations=False,
              required_features=['metallic-roughness', 'ior', 'transmission', 'volume'],
              fallback='reject')


def resolve(resource):
    payload = canonical_bytes(resource)
    registry = Registry([('materials/' + resource['id'] + '.json', payload)])
    ref = registry.reference(resource['id'], resource['version'])
    return registry.effective_material(ref)


class PbrGlassBindingTests(unittest.TestCase):
    def test_clear_and_tinted_glass_keep_dimensions_and_translate_at_two_scales(self):
        by_id = {preset['id']: preset for preset in presets()}
        cases = (('borosilicate_clear_glass', 0.012), ('tinted_amber_glass', 0.025))
        for identifier, thickness in cases:
            with self.subTest(preset=identifier):
                material = material3d_from_glass_preset(by_id[identifier], thickness_meters=thickness,
                                                  provenance=PROVENANCE, render_policy=POLICY)
                self.assertEqual(material['provenance'], PROVENANCE)
                self.assertEqual(material['render_policy'], POLICY)
                self.assertEqual(material['surface']['roughness'], by_id[identifier]['roughness'])
                self.assertEqual(material['surface']['ior'], by_id[identifier]['ior'])
                self.assertEqual(material['surface']['transmission'], by_id[identifier]['transmission']['weight'])
                self.assertEqual(material['surface']['volume'], {
                    'thickness_meters': thickness,
                    'attenuation_distance_meters': by_id[identifier]['transmission']['attenuation_distance_meters'],
                    'attenuation_color': by_id[identifier]['transmission']['attenuation_color']})
                effective = resolve(material)
                for scale in (1, 2.5):
                    transform = [[scale, 0, 0], [0, scale, 0], [0, 0, scale]]
                    translated, used = translate_material(effective, mesh_to_world=transform)
                    extensions = translated['extensions']
                    self.assertEqual(extensions['KHR_materials_volume'], {
                        'thicknessFactor': thickness / scale,
                        'attenuationDistance': by_id[identifier]['transmission']['attenuation_distance_meters'],
                        'attenuationColor': by_id[identifier]['transmission']['attenuation_color']})
                    self.assertEqual(extensions['KHR_materials_transmission'], {'transmissionFactor': 1})
                    self.assertIn('KHR_materials_volume', used)
                    self.assertIn('KHR_materials_transmission', used)

    def test_thickness_must_be_explicit_positive_finite_meters(self):
        glass = next(p for p in presets() if p['id'] == 'borosilicate_clear_glass')
        for value in (None, 0, -0.01, True, float('inf'), float('nan'), '0.01'):
            with self.subTest(thickness=value), self.assertRaises(RigError):
                material3d_from_glass_preset(glass, thickness_meters=value,
                                       provenance=PROVENANCE, render_policy=POLICY)

    def test_unsupported_optics_and_active_lobes_are_rejected(self):
        by_id = {preset['id']: preset for preset in presets()}
        unsupported = [next(p for p in presets() if p['id'] == 'canvas_cotton'),
                       next(p for p in polymer_presets() if p['id'] == 'satin_pla_ivory')]
        for preset in unsupported:
            with self.subTest(preset=preset['id']), self.assertRaises(RigError):
                material3d_from_glass_preset(preset, thickness_meters=0.01,
                                             provenance=PROVENANCE, render_policy=POLICY)
        glass = deepcopy(by_id['borosilicate_clear_glass'])
        glass['sheen'] = dict(weight=0.3, color=[0.5, 0.5, 0.5], roughness=0.5)
        with self.assertRaises(RigError):
            material3d_from_glass_preset(glass, thickness_meters=0.01,
                                   provenance=PROVENANCE, render_policy=POLICY)

    def test_opaque_conversion_contract_remains_unchanged(self):
        opaque = next(p for p in polymer_presets() if p['id'] == 'satin_pla_ivory')
        material = material3d_from_preset(opaque, provenance=PROVENANCE, render_policy=POLICY)
        self.assertEqual(material['surface']['base_color'][:3], opaque['base_color_linear'])
        self.assertEqual(material['surface']['roughness'], opaque['roughness'])
        self.assertEqual(material['surface']['transmission'], 0)
        self.assertNotIn('volume', material['surface'])
        glass = next(p for p in presets() if p['id'] == 'borosilicate_clear_glass')
        with self.assertRaises(RigError):
            material3d_from_preset(glass, provenance=PROVENANCE, render_policy=POLICY)


if __name__ == '__main__':
    unittest.main()
