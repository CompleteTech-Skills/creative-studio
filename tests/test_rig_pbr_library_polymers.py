"""Polymer preset data and compatibility with existing material contracts."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from lookdev_contracts import validate_resource
from pbr_library_contracts import PresetRegistry, luminance, validate_preset
from pbr_library_material3d import material3d_from_preset
from pbr_library_polymers import polymer_presets

IDS = {'matte_abs_charcoal', 'satin_pla_ivory', 'glossy_acrylic',
       'carbon_fiber_twill', 'neoprene_rubber', 'translucent_silicone'}


class PolymerPresetTests(unittest.TestCase):
    def test_contracts_and_physical_fields(self):
        records = polymer_presets()
        self.assertEqual(len(records), len(IDS))
        self.assertEqual({p['id'] for p in records}, IDS)
        self.assertEqual(len({p['id'].casefold() for p in records}), len(records))
        fixture = json.loads((ROOT / 'examples/lookdev-contracts/ceramic.json').read_text(encoding='utf-8'))
        for p in records:
            with self.subTest(preset=p['id']):
                validate_preset(p)
                self.assertEqual(p['category'], 'polymers')
                self.assertEqual(p['metallic'], 0)
                self.assertGreater(p['density_kg_m3'], 0)
                self.assertGreaterEqual(p['ior'], 1.46)
                self.assertLessEqual(p['ior'], 1.58)
                self.assertLessEqual(p['agx_luminance_range'][0], luminance(p['base_color_linear']))
                self.assertGreaterEqual(p['agx_luminance_range'][1], luminance(p['base_color_linear']))
                self.assertFalse(p['subsurface'] and p['transmission'])
                material = material3d_from_preset(
                    deepcopy(p), provenance=fixture['provenance'], render_policy=fixture['render_policy'])
                validate_resource(material)
                self.assertEqual(material['kind'], 'material3d')
                self.assertEqual(material['id'], p['id'])
                self.assertEqual(material['version'], p['version'])
                self.assertEqual(material['validation_status'], 'unvalidated')
                self.assertEqual(material['texture_slots'], {})
                surface = material['surface']
                self.assertEqual(surface['base_color'], [*p['base_color_linear'], 1])
                for field in ('base_color_space', 'metallic', 'roughness', 'ior'):
                    self.assertEqual(surface[field], p[field], field)
                self.assertEqual(surface['specular']['strength'], 2 * p['specular_ior_level'])
                self.assertEqual(surface['clearcoat'], p['clearcoat'] or {'weight': 0, 'roughness': 0})
                self.assertEqual(surface.get('subsurface'), p['subsurface'])
                self.assertEqual(surface['sheen']['weight'], 0)
                self.assertEqual(surface['transmission'], 0)
                for field in ('base_color_linear', 'roughness', 'ior', 'density_kg_m3'):
                    self.assertEqual(p['evidence'][field]['basis'], 'estimated')

    def test_recipes_and_lobes(self):
        presets = {p['id']: p for p in polymer_presets()}
        self.assertEqual(presets['carbon_fiber_twill']['texture_recipe']['pattern'], 'twill')
        self.assertEqual(presets['matte_abs_charcoal']['texture_recipe']['pattern'], 'stipple')
        self.assertIsNotNone(presets['carbon_fiber_twill']['clearcoat'])
        self.assertIsNotNone(presets['translucent_silicone']['subsurface'])

    def test_records_are_independent(self):
        first = polymer_presets()
        original = deepcopy(first)
        second = polymer_presets()
        first[0]['base_color_linear'][0] = 1
        first[0]['evidence']['ior']['note'] = 'changed'
        self.assertEqual(second, original)
        registry = PresetRegistry(second)
        copy = registry.get(second[0]['id'])
        copy['base_color_linear'][0] = 1
        self.assertEqual(registry.get(second[0]['id']), second[0])
        self.assertEqual(second, original)


if __name__ == '__main__':
    unittest.main()
