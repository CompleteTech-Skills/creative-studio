"""Contract and independence checks for the metal authoring presets."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pbr_library_contracts import PresetRegistry, base_color_role, luminance, validate_preset
from pbr_library_metals import metal_presets

IDS = {'brushed_aluminum_6061', 'anodized_titanium_slate', 'cast_iron_matte',
       'machined_brass', 'aged_copper_patina', 'chrome_mirror'}


class MetalPresetsTests(unittest.TestCase):
    def test_collection_and_physical_contracts(self):
        values = metal_presets()
        self.assertEqual({v['id'] for v in values}, IDS)
        self.assertEqual(len(values), len(IDS))
        self.assertEqual(len({v['name'].casefold() for v in values}), len(IDS))
        self.assertEqual(set(PresetRegistry(values).ids('metals')), IDS)
        for value in values:
            with self.subTest(id=value['id']):
                validate_preset(value)
                self.assertEqual(value['category'], 'metals')
                self.assertIsNone(value['transmission'])
                self.assertIsNone(value['subsurface'])
                self.assertIsNotNone(value['texture_recipe'])
                lo, hi = value['agx_luminance_range']
                lum = luminance(value['base_color_linear'])
                self.assertLessEqual(lo, lum)
                self.assertLessEqual(lum, hi)
                if value['id'] == 'aged_copper_patina':
                    self.assertEqual(value['metallic'], 0)
                    self.assertEqual(base_color_role(value), 'albedo')
                    self.assertLessEqual(hi, .88)
                else:
                    self.assertEqual(value['metallic'], 1)
                    self.assertEqual(base_color_role(value), 'metal-reflectance')
                    self.assertLessEqual(hi, .99)
                self.assertGreaterEqual(lo, .015)
                self.assertEqual(value['evidence']['base_color_linear']['basis'], 'estimated')

    def test_fresh_nested_copies(self):
        first = metal_presets()
        expected = metal_presets()
        first[0]['base_color_linear'][0] = 0
        first[0]['texture_recipe']['parameters']['changed'] = 1
        first[0]['evidence']['roughness']['note'] = 'changed'
        self.assertEqual(metal_presets(), expected)
        self.assertNotIn('changed', first[1]['texture_recipe']['parameters'])


if __name__ == '__main__':
    unittest.main()
