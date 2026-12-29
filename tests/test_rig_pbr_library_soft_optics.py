"""Contract and isolation checks for soft and optical material presets."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pbr_library_contracts import base_color_role, validate_preset
from pbr_library_soft_optics import presets

FABRICS = {'canvas_cotton', 'denim_indigo', 'full_grain_leather'}
GLASSES = {'borosilicate_clear_glass', 'tinted_amber_glass', 'sapphire_lens'}


class SoftOpticsTests(unittest.TestCase):
    def test_records_validate_and_disclose_estimates(self):
        values = presets()
        self.assertEqual({p['id'] for p in values}, FABRICS | GLASSES)
        self.assertEqual(len(values), 6)
        for p in values:
            with self.subTest(preset=p['id']):
                validate_preset(p)
                self.assertEqual(p['category'], 'soft_optics')
                self.assertGreaterEqual(p['ior'], 1.0001)
                self.assertLessEqual(p['ior'], 3.5)
                self.assertEqual(p['evidence']['ior']['basis'], 'estimated')
                self.assertNotIn('thickness_meters', str(p))

    def test_fabrics_have_native_sheen(self):
        for p in presets():
            if p['id'] in FABRICS:
                with self.subTest(preset=p['id']):
                    self.assertGreater(p['sheen']['weight'], 0)
                    self.assertGreater(p['sheen']['roughness'], 0)
                    self.assertIsNone(p['transmission'])

    def test_glass_attenuation_and_surface_transmission(self):
        for p in presets():
            if p['id'] in GLASSES:
                with self.subTest(preset=p['id']):
                    self.assertEqual(p['transmission']['weight'], 1)
                    self.assertEqual(base_color_role(p), 'transmission-tint')
                    self.assertEqual(p['base_color_linear'], [1, 1, 1])
                    t = p['transmission']
                    self.assertGreater(t['attenuation_distance_meters'], 0)
                    self.assertIsNotNone(t['attenuation_color'])
                    if p['id'] == 'borosilicate_clear_glass':
                        self.assertEqual(t['attenuation_color'], [1, 1, 1])
                    else:
                        self.assertNotEqual(t['attenuation_color'], [1, 1, 1])
                    self.assertEqual(p['evidence']['transmission']['basis'], 'estimated')

    def test_returned_values_are_independent(self):
        first = presets()
        original = presets()
        first[0]['base_color_linear'][0] = 0
        first[0]['evidence']['ior']['note'] = 'changed'
        self.assertEqual(presets(), original)
        self.assertEqual(first[1:], original[1:])


if __name__ == '__main__':
    unittest.main()
