"""Offline schema tests for tactile, glass, foil, and print presets."""
import importlib
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import lookdev_stylized_nodes as nodes


class StylizedSettingsTests(unittest.TestCase):
    PRESETS = ('polymer_clay', 'plush_velvet', 'wooden_toy', 'frosted_glass',
               'crystal', 'metallic_foil', 'halftone_dots', 'crosshatch_ink',
               'watercolor_wash')

    def test_each_preset_has_independent_json_compatible_defaults(self):
        for preset in self.PRESETS:
            with self.subTest(preset=preset):
                first = nodes.normalize_settings(preset)
                second = nodes.normalize_settings(preset, {})
                self.assertEqual(first, second)
                self.assertIsNot(first, second)
                self.assertEqual(json.loads(json.dumps(first)), first)
                self.assertEqual(nodes.normalize_settings(preset, first), first)
                if 'base_color' in first:
                    first['base_color'][0] = 0.123
                    self.assertNotEqual(nodes.normalize_settings(preset)['base_color'][0], 0.123)

    def test_requested_fields_are_preset_specific(self):
        required = {
            'frosted_glass': {'absorption_color', 'micro_frost_roughness'},
            'crystal': {'ior'}, 'metallic_foil': {'crinkle', 'anisotropy'},
            'halftone_dots': {'pattern_scale'},
            'crosshatch_ink': {'pattern_scale', 'stroke_angle'},
            'watercolor_wash': {'pattern_scale', 'paper_grain', 'edge_darkening'},
        }
        for preset, fields in required.items():
            self.assertTrue(fields <= nodes.normalize_settings(preset).keys())
        invalid = (('frosted_glass', 'ior'), ('crystal', 'micro_frost_roughness'),
                   ('metallic_foil', 'absorption_color'), ('halftone_dots', 'stroke_angle'),
                   ('crosshatch_ink', 'paper_grain'), ('watercolor_wash', 'anisotropy'))
        for preset, field in invalid:
            with self.subTest(preset=preset, field=field), self.assertRaises(ValueError):
                nodes.normalize_settings(preset, {field: 1})

    def test_glass_colors_and_frost_roughness(self):
        values = nodes.normalize_settings('frosted_glass', {
            'absorption_color': [0.1, 0.2, 0.3], 'micro_frost_roughness': 0.0})
        self.assertEqual(values['absorption_color'], [0.1, 0.2, 0.3])
        self.assertEqual(values['micro_frost_roughness'], 0.0)
        for color in (None, 'blue', [], [0, 0], [0, 0, 0, 1], [0, True, 0], [0, math.nan, 0]):
            with self.subTest(color=color), self.assertRaises(ValueError):
                nodes.normalize_settings('frosted_glass', {'absorption_color': color})
        self.assertEqual(nodes.normalize_settings('frosted_glass', {
            'absorption_color': [2, -1, 0.5]})['absorption_color'], [1, 0, 0.5])

    def test_crystal_ior_inclusive_bounds(self):
        for ior in (1.5, 2.4):
            self.assertEqual(nodes.normalize_settings('crystal', {'ior': ior})['ior'], ior)
        for ior in (1.49, 2.41, 0, -1):
            with self.subTest(ior=ior), self.assertRaises(ValueError):
                nodes.normalize_settings('crystal', {'ior': ior})

    def test_foil_and_watercolor_factors_are_bounded(self):
        for preset, fields in {'metallic_foil': ('crinkle', 'anisotropy'),
                               'watercolor_wash': ('paper_grain', 'edge_darkening')}.items():
            for field in fields:
                for value, expected in ((0, 0), (1, 1), (-2, 0), (2, 1)):
                    with self.subTest(preset=preset, field=field, value=value):
                        self.assertEqual(nodes.normalize_settings(preset, {field: value})[field], expected)

    def test_pattern_scales_and_stroke_angles_are_dimensional(self):
        for preset in ('halftone_dots', 'crosshatch_ink', 'watercolor_wash'):
            for scale in (0.001, 1000.0):
                self.assertEqual(nodes.normalize_settings(preset, {'pattern_scale': scale})['pattern_scale'], scale)
            for scale in (0, -0.1, 1000.1):
                with self.subTest(preset=preset, scale=scale), self.assertRaises(ValueError):
                    nodes.normalize_settings(preset, {'pattern_scale': scale})
        for angle in (0.0, 180.0):
            self.assertEqual(nodes.normalize_settings('crosshatch_ink', {'stroke_angle': angle})['stroke_angle'], angle)
        for angle in (-0.1, 180.1):
            with self.subTest(angle=angle), self.assertRaises(ValueError):
                nodes.normalize_settings('crosshatch_ink', {'stroke_angle': angle})

    def test_invalid_types_unknown_keys_and_nonfinite_numbers(self):
        for preset in self.PRESETS:
            for settings in ([], True, 'bad'):
                with self.subTest(preset=preset, settings=settings), self.assertRaises(ValueError):
                    nodes.normalize_settings(preset, settings)
            with self.assertRaises(ValueError):
                nodes.normalize_settings(preset, {'not_a_setting': 1})
            for field in nodes.normalize_settings(preset):
                for value in (True, None, '1', math.nan, math.inf, -math.inf, 10**1000):
                    with self.subTest(preset=preset, field=field, value=str(value)[:20]), self.assertRaises(ValueError):
                        nodes.normalize_settings(preset, {field: value})
        for preset in ('missing', None, []):
            with self.assertRaises(ValueError):
                nodes.normalize_settings(preset)

    def test_existing_presets_keep_legacy_defaults_and_factor_rules(self):
        expected = {'polymer_clay': (0.53, 80.0), 'plush_velvet': (0.8, 120.0), 'wooden_toy': (0.65, 8.0)}
        for preset, (roughness, scale) in expected.items():
            values = nodes.normalize_settings(preset)
            self.assertEqual((values['roughness'], values['scale']), (roughness, scale))
            self.assertEqual(values['base_color'], [0.8, 0.8, 0.8, 1.0])
            for field in values.keys() - {'base_color', 'roughness', 'scale'}:
                self.assertEqual(nodes.normalize_settings(preset, {field: -2})[field], 0)
                self.assertEqual(nodes.normalize_settings(preset, {field: 2})[field], 1)

    def test_import_without_bpy(self):
        with patch.dict(sys.modules, {'bpy': None}):
            importlib.reload(nodes)
            self.assertEqual(nodes.normalize_settings('polymer_clay')['roughness'], .53)


if __name__ == '__main__':
    unittest.main()
