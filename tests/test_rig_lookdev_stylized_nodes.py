"""Offline admission tests for tactile material settings."""
import importlib
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import lookdev_stylized_nodes as nodes


class StylizedSettingsTests(unittest.TestCase):
    def test_defaults_and_independent_results(self):
        expected = {
            'polymer_clay': {'roughness', 'scale', 'base_color', 'micro_bump', 'subsurface', 'sheen'},
            'plush_velvet': {'roughness', 'scale', 'base_color', 'edge_brightening', 'sheen', 'woven_normal'},
            'wooden_toy': {'roughness', 'scale', 'base_color', 'grain', 'clearcoat', 'edge_wear'},
        }
        for preset, fields in expected.items():
            with self.subTest(preset=preset):
                first = nodes.normalize_settings(preset)
                second = nodes.normalize_settings(preset, {})
                self.assertEqual(set(first), fields)
                self.assertEqual(first, second)
                self.assertEqual(first['base_color'], [0.8, 0.8, 0.8, 1.0])
                self.assertEqual(first['roughness'], {'polymer_clay': .53, 'plush_velvet': .8, 'wooden_toy': .65}[preset])
                self.assertEqual(nodes.normalize_settings(preset, first), first)
                first['base_color'][0] = 0.123
                self.assertEqual(nodes.normalize_settings(preset), second)
                source = {'base_color': [0.1, 0.2, 0.3, 1]}
                normalized = nodes.normalize_settings(preset, source)
                normalized['base_color'][0] = 0.9
                self.assertEqual(source['base_color'][0], 0.1)

    def test_factors_clamp_and_scale_rejects_outside_bounds(self):
        for preset in ('polymer_clay', 'plush_velvet', 'wooden_toy'):
            defaults = nodes.normalize_settings(preset)
            for key in defaults.keys() - {'base_color', 'scale'}:
                with self.subTest(preset=preset, key=key):
                    self.assertEqual(nodes.normalize_settings(preset, {key: -2})[key], 0)
                    self.assertEqual(nodes.normalize_settings(preset, {key: 3})[key], 1)
            self.assertEqual(nodes.normalize_settings(preset, {'base_color': [-1, .25, 2, 1]})['base_color'], [0, .25, 1, 1])
            for scale in (0, -1, 1001, True, float('nan'), float('inf')):
                with self.subTest(preset=preset, scale=scale), self.assertRaises(ValueError):
                    nodes.normalize_settings(preset, {'scale': scale})
            for scale in (0.001, 1000):
                self.assertEqual(nodes.normalize_settings(preset, {'scale': scale})['scale'], scale)

    def test_invalid_inputs(self):
        for preset in ('polymer_clay', 'plush_velvet', 'wooden_toy'):
            defaults = nodes.normalize_settings(preset)
            for key in defaults.keys() - {'base_color'}:
                for value in (True, None, '1', math.nan, math.inf, -math.inf, 10**1000):
                    with self.subTest(preset=preset, key=key, value=str(value)[:20]), self.assertRaises(ValueError):
                        nodes.normalize_settings(preset, {key: value})
            for color in (None, 'red', [], [1, 2, 3], [1, 2, 3, 4, 5], [1, 2, True, 1], [1, 2, math.nan, 1], [1, 2, '3', 1]):
                with self.subTest(color=color), self.assertRaises(ValueError):
                    nodes.normalize_settings(preset, {'base_color': color})
            for settings in ({'unknown': 1}, [], True):
                with self.assertRaises(ValueError):
                    nodes.normalize_settings(preset, settings)
        for preset in ('missing', None, []):
            with self.assertRaises(ValueError):
                nodes.normalize_settings(preset)

    def test_import_without_bpy(self):
        with patch.dict(sys.modules, {'bpy': None}):
            importlib.reload(nodes)
            self.assertEqual(nodes.normalize_settings('polymer_clay')['roughness'], .53)


if __name__ == '__main__':
    unittest.main()
