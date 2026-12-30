"""Texture recipe adaptation for built-in metal and polymer preset records."""
from copy import deepcopy
from pathlib import Path
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
from PIL import Image
from pbr_library_metals import metal_presets
from pbr_library_polymers import polymer_presets
from pbr_preset_maps import (generate_preset_maps, publish_preset_maps,
                             texture_records, validate_preset)

TIME = '2026-01-31T12:00:00Z'


def pixels(item):
    import io
    return np.asarray(Image.open(io.BytesIO(item.png)))


class PresetMapTests(unittest.TestCase):
    def test_actual_recipes_are_valid_and_deterministic(self):
        records = [p for p in metal_presets() + polymer_presets()
                   if p['texture_recipe'] is not None]
        self.assertEqual(len(records), 9)
        for preset in records:
            with self.subTest(preset=preset['id']):
                validate_preset(preset)
                folder = 'textures/' + preset['id']
                spec, maps, docs = generate_preset_maps(
                    preset, width=32, height=32, folder=folder, created_at=TIME)
                again = generate_preset_maps(
                    preset, width=32, height=32, folder=folder, created_at=TIME)
                self.assertEqual(spec, again[0])
                self.assertEqual({k: v.png for k, v in maps.items()},
                                 {k: v.png for k, v in again[1].items()})
                self.assertEqual(docs, again[2])
                self.assertEqual(set(docs), set(maps))
                self.assertEqual(docs, texture_records(spec, maps, preset['id'],
                                                        folder=folder, created_at=TIME))
                self.assertEqual(spec['tile_size_meters'], preset['texture_recipe']['tile_size_meters'])
                self.assertEqual(spec['seed'], preset['texture_recipe']['seed'])

    def test_twill_periodicity_and_brush_direction(self):
        presets = {p['id']: p for p in polymer_presets() + metal_presets()}
        spec, twill, _ = generate_preset_maps(presets['carbon_fiber_twill'], width=64, height=64)
        weave = pixels(twill['height'])
        self.assertTrue(np.any(weave != np.roll(weave, 1, axis=1)))
        repeat_texels = ((spec['parameters']['over'] + spec['parameters']['under']) *
                         spec['width'] // spec['parameters']['warp_threads'])
        self.assertTrue(np.array_equal(weave, np.roll(weave, repeat_texels, axis=1)))
        _, brush, _ = generate_preset_maps(presets['brushed_aluminum_6061'], width=64, height=64)
        roughness = pixels(brush['roughness']).astype(float)
        # Brushed strands run along U; the map varies across V, not along U.
        self.assertGreater(np.abs(roughness[1:] - roughness[:-1]).mean(),
                           np.abs(roughness[:, 1:] - roughness[:, :-1]).mean())

    def test_channels_and_physical_spacing_affect_output(self):
        presets = {p['id']: p for p in polymer_presets() + metal_presets()}
        _, dielectric, _ = generate_preset_maps(presets['matte_abs_charcoal'], width=32, height=32)
        _, conductor, _ = generate_preset_maps(presets['brushed_aluminum_6061'], width=32, height=32)
        self.assertEqual(np.unique(pixels(dielectric['metallic'])).tolist(), [0])
        self.assertEqual(np.unique(pixels(conductor['metallic'])).tolist(), [255])
        adjusted = deepcopy(presets['brushed_aluminum_6061'])
        adjusted['texture_recipe']['parameters']['spacing_meters'] *= 2
        _, spaced, _ = generate_preset_maps(adjusted, width=32, height=32)
        self.assertNotEqual(conductor['height'].png, spaced['height'].png)

    def test_bad_and_missing_recipes_are_rejected(self):
        preset = deepcopy(metal_presets()[0])
        preset['texture_recipe']['parameters']['spacing_meters'] = 0
        with self.assertRaises((ValueError, TypeError)):
            generate_preset_maps(preset, width=32, height=32)
        unsupported = deepcopy(metal_presets()[0])
        unsupported['texture_recipe']['parameters']['made_up'] = 1
        with self.assertRaisesRegex(ValueError, 'unsupported parameters'):
            generate_preset_maps(unsupported, width=32, height=32)
        no_recipe = next(p for p in polymer_presets() if p['texture_recipe'] is None)
        with self.assertRaisesRegex(ValueError, 'no texture recipe'):
            generate_preset_maps(no_recipe, width=32, height=32)

    def test_failed_publish_leaves_no_output(self):
        preset = deepcopy(metal_presets()[0])
        preset['texture_recipe']['parameters']['spacing_meters'] = 0
        with tempfile.TemporaryDirectory() as parent:
            destination = Path(parent) / 'new-texture-set'
            with self.assertRaises((ValueError, TypeError)):
                publish_preset_maps(preset, destination, width=32, height=32,
                                    folder='textures/bad', created_at=TIME)
            self.assertFalse(destination.exists())


if __name__ == '__main__':
    unittest.main()
