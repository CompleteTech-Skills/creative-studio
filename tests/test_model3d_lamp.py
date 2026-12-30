"""Contract tests for the documented procedural desk lamp description."""
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_lamp import build_lamp
from rig_errors import RigError
from rig_geometry import analyze_geometry
from rig_import import load_character_model


def description(*, elbow=35, arm=0.30, seed=7, segments=12):
    """The supported one-line form: `desk-lamp` followed by key=value fields."""
    return (f'desk-lamp base_radius=0.07 base_height=0.025 arm_length={arm} '
            f'upper_length=0.25 shade_radius=0.065 bulb_radius=0.025 '
            f'elbow_angle_deg={elbow} base_material=matte-black '
            f'arm_material=brushed-aluminum shade_material=warm-white '
            f'bulb_material=opal seed={seed} segments={segments}')


class Model3DLampTests(unittest.TestCase):
    def test_two_joint_configurations_keep_base_and_joint_endpoints_coincident(self):
        first = build_lamp(description(elbow=20))
        second = build_lamp(description(elbow=65))
        for assembly in (first, second):
            geometry = assembly['geometry']
            names = [mesh.name for mesh in geometry.meshes]
            self.assertEqual(names, ['base', 'lower_arm', 'upper_arm', 'shade', 'bulb'])
            # The base is anchored in the same world position as the joint changes.
            base = next(mesh for mesh in geometry.meshes if mesh.name == 'base')
            self.assertAlmostEqual(float(base.positions[:, 1].min()), 0.0, places=7)
            self.assertEqual(len(assembly['joints']), 2)
            for joint in assembly['joints']:
                np.testing.assert_allclose(joint['parent_endpoint'], joint['child_endpoint'], atol=1e-7)
        self.assertNotEqual(first['joints'][1]['angle_degrees'], second['joints'][1]['angle_degrees'])
        # Editable pivot values and attachment offsets remain available in the
        # returned assembly, independent of their evaluated world positions.
        self.assertEqual(first['joints'][0]['angle_degrees'], -20.0)
        self.assertEqual(first['joints'][1]['angle_degrees'], 20.0)
        self.assertEqual(second['joints'][1]['angle_degrees'], 65.0)
        np.testing.assert_allclose(first['attachments']['local_positions']['shade'], [0, .065 * .32, 0])
        np.testing.assert_allclose(first['attachments']['local_positions']['bulb'], [0, -.065 * .35, 0])
        self.assertEqual(first['attachments']['local_positions'], second['attachments']['local_positions'])
        # Shade and bulb are descendants of the elbow and move together.
        np.testing.assert_allclose(first['attachments']['bulb_center'],
                                   first['attachments']['shade_bulb_axis_point'], atol=1e-7)
        np.testing.assert_allclose(second['attachments']['bulb_center'],
                                   second['attachments']['shade_bulb_axis_point'], atol=1e-7)
        self.assertAlmostEqual(first['attachments']['bulb_clearance'],
                               second['attachments']['bulb_clearance'], places=7)

    def test_materials_and_seed_are_retained(self):
        result = build_lamp(description(seed=31))
        self.assertEqual(result['seed'], 31)
        self.assertEqual(len(result['geometry'].materials), 4)
        self.assertEqual([m.material for m in result['geometry'].meshes], [0, 1, 1, 2, 3])
        self.assertEqual([m['name'] for m in result['geometry'].materials],
                         ['matte-black', 'brushed-aluminum', 'warm-white', 'opal'])

    def test_seed_reproducibly_changes_procedural_geometry(self):
        first = build_lamp(description(seed=31))['geometry']
        repeat = build_lamp(description(seed=31))['geometry']
        other = build_lamp(description(seed=32))['geometry']
        for a, b in zip(first.meshes, repeat.meshes):
            np.testing.assert_array_equal(a.positions, b.positions)
        self.assertTrue(any(not np.array_equal(a.positions, b.positions)
                            for a, b in zip(first.meshes, other.meshes)))

    def test_rejects_impossible_nonfinite_unsupported_and_over_budget_descriptions(self):
        bad = [
            description().replace('base_radius=0.07', 'base_radius=0'),
            description().replace('elbow_angle_deg=35', 'elbow_angle_deg=nan'),
            description() + ' unsupported=1',
            description().replace('segments=12', 'segments=257'),
            'desk-lamp base_radius=0.07',
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(RigError):
                build_lamp(text)

    def test_exports_and_reopens_actual_glb_with_parts_geometry_and_materials(self):
        original = build_lamp(description(elbow=48))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'lamp.glb'
            exported = build_lamp(description(elbow=48), output_path=path)
            self.assertTrue(path.is_file())
            imported = load_character_model(path).geometry
            self.assertEqual([m.name for m in imported.meshes],
                             [m.name for m in original['geometry'].meshes])
            self.assertEqual([m['name'] for m in imported.materials],
                             [m['name'] for m in original['geometry'].materials])
            for actual, expected in zip(imported.meshes, original['geometry'].meshes):
                np.testing.assert_allclose(actual.positions, expected.positions, atol=1e-6)
            for actual, expected in zip(imported.materials, original['geometry'].materials):
                np.testing.assert_allclose(actual['pbrMetallicRoughness']['baseColorFactor'],
                                           expected['pbrMetallicRoughness']['baseColorFactor'], atol=1e-6)
            self.assertAlmostEqual(analyze_geometry(imported)['surface_area_m2'],
                                   analyze_geometry(original['geometry'])['surface_area_m2'], places=5)


if __name__ == '__main__':
    unittest.main()
