"""Directional atmosphere documents and their native LookDev references."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_contracts import Registry, check_compatibility
from lookdev_gaffer_presets import kelvin_to_linear_srgb
from rig_errors import RigError
from rig_math import qmatrix
from world_atmosphere_presets import PRESETS, atmosphere_rig


class AtmosphereTests(unittest.TestCase):
    def test_catalog_and_resolvable_lights(self):
        self.assertEqual(set(PRESETS), {'dawn', 'morning', 'noon', 'golden_hour', 'dusk', 'overcast', 'moonlit_night'})
        entries = []
        for name, preset in PRESETS.items():
            with self.subTest(name=name):
                result = atmosphere_rig(name)
                self.assertEqual(result, atmosphere_rig(name))
                entries.extend(result['files'].items())
                registry = Registry(list(result['files'].items()))
                rig = registry.get(result['rig'])
                self.assertEqual(rig['kind'], 'lighting-rig3d')
                self.assertEqual(rig['lights'], rig['dependencies'])
                self.assertEqual(len(rig['lights']), 1)
                light = registry.get(rig['lights'][0])
                self.assertEqual(light['type'], 'directional')
                self.assertEqual(light['intensity'], {'unit': 'lux', 'value': preset['intensity_lux']})
                self.assertEqual(light['color']['encoding'], 'linear-srgb')
                self.assertEqual(light['color']['value'], kelvin_to_linear_srgb(preset['temperature_kelvin']))
                self.assertNotIn('temperature_kelvin', light)
                self.assertEqual(check_compatibility(light, {'light-directional', 'shadows'})['status'], 'compatible')
                direction = -qmatrix(light['transform']['rotation_xyzw'])[:, 2]
                self.assertAlmostEqual(float(np.linalg.norm(direction)), 1, places=9)
                elevation = math.radians(preset['elevation_degrees'])
                azimuth = math.radians(preset['azimuth_degrees'])
                expected = [-math.cos(elevation)*math.sin(azimuth), -math.sin(elevation),
                            -math.cos(elevation)*math.cos(azimuth)]
                np.testing.assert_allclose(direction, expected, atol=1e-10)
        registry = Registry(entries)
        for name in PRESETS:
            self.assertEqual(len(registry.get(atmosphere_rig(name)['rig'])['lights']), 1)

    def test_daylight_relationships(self):
        self.assertGreater(PRESETS['noon']['elevation_degrees'], PRESETS['dawn']['elevation_degrees'])
        self.assertLess(PRESETS['overcast']['intensity_lux'], PRESETS['noon']['intensity_lux'])

    def test_unknown_name_rejected(self):
        for name in ('unknown', '', None, [], 1):
            with self.subTest(name=name), self.assertRaises(RigError):
                atmosphere_rig(name)


if __name__ == '__main__':
    unittest.main()
