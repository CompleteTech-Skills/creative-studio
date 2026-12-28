"""Architectural preset records and their isolation from callers."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from pbr_library_arch import presets
from pbr_library_contracts import PresetRegistry, validate_preset


class ArchitecturalPresetTests(unittest.TestCase):
    def test_records(self):
        records = presets()
        registry = PresetRegistry(records)
        self.assertEqual(registry.ids('arch'), sorted([
            'oak_hardwood_satin', 'walnut_oiled', 'concrete_raw',
            'travertine_stone', 'carrara_marble', 'glazed_ceramic_white']))
        self.assertEqual(len(records), 6)
        for record in records:
            with self.subTest(id=record['id']):
                validate_preset(record)
                self.assertEqual(record['category'], 'arch')
                recipe = record['texture_recipe']
                self.assertTrue(0 < recipe['tile_size_meters'] <= 10)
                self.assertIsInstance(recipe['seed'], int)
                self.assertTrue(recipe['pattern'])
                self.assertTrue(recipe['parameters'])
                for field in ('base_color_linear', 'roughness', 'ior'):
                    self.assertEqual(record['evidence'][field]['basis'], 'estimated')
                if record['id'] == 'glazed_ceramic_white':
                    self.assertGreater(record['clearcoat']['weight'], 0)
                    self.assertGreater(record['clearcoat']['roughness'], 0)
                    self.assertEqual(record['evidence']['clearcoat']['basis'], 'estimated')
                else:
                    self.assertIsNone(record['clearcoat'])

    def test_fresh_records_and_nested_values(self):
        original = presets()
        altered = presets()
        altered[0]['base_color_linear'][0] = 0
        altered[0]['texture_recipe']['parameters'].clear()
        altered[0]['evidence']['roughness']['note'] = 'changed'
        altered.clear()
        self.assertEqual(presets(), original)
        registry = PresetRegistry(original)
        glaze = registry.get('glazed_ceramic_white')
        glaze['clearcoat']['weight'] = 0
        self.assertGreater(registry.get('glazed_ceramic_white')['clearcoat']['weight'], 0)


if __name__ == '__main__':
    unittest.main()
