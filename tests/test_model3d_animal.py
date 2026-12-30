"""Editable proportional quadruped generation and real GLB round trips."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_animal import build_animal
from model3d_interchange import export_mesh
from rig_import import load_character_model


PARTS = {
    'torso', 'head', 'left_ear', 'right_ear', 'snout', 'tail',
    'front_left_leg', 'front_right_leg', 'rear_left_leg', 'rear_right_leg',
}


class Model3DAnimalTests(unittest.TestCase):
    def animal(self, *, body_length=1.2, body_width=.5, body_height=.55,
               leg_length=.42, head_size=.34, coat_color=(.3, .5, .2, 1),
               accent_color=(.9, .4, .1, 1)):
        return build_animal(body_length=body_length, body_width=body_width,
                            body_height=body_height, leg_length=leg_length,
                            head_size=head_size, coat_color=coat_color,
                            accent_color=accent_color)

    def test_named_parts_material_choices_and_proportional_ground_contact(self):
        for dimensions in (
            dict(body_length=1.2, body_width=.5, body_height=.55, leg_length=.42, head_size=.34),
            dict(body_length=2.4, body_width=.8, body_height=1.1, leg_length=.9, head_size=.62),
        ):
            with self.subTest(dimensions=dimensions):
                geometry = self.animal(**dimensions)
                names = {mesh.name for mesh in geometry.meshes}
                self.assertTrue(PARTS <= names)
                by_name = {mesh.name: mesh for mesh in geometry.meshes}
                for name in ('front_left_leg', 'front_right_leg', 'rear_left_leg', 'rear_right_leg'):
                    self.assertAlmostEqual(float(by_name[name].positions[:, 1].min()), 0, places=6)
                # Canonical coordinates are +Y up and +Z forward; left/right
                # appendages occupy opposite sides of the center plane.
                self.assertLess(float(by_name['left_ear'].positions[:, 0].mean()), 0)
                self.assertGreater(float(by_name['right_ear'].positions[:, 0].mean()), 0)
                self.assertLess(float(by_name['front_left_leg'].positions[:, 0].mean()), 0)
                self.assertGreater(float(by_name['front_right_leg'].positions[:, 0].mean()), 0)
                self.assertEqual(len(geometry.materials), 2)
                self.assertEqual(geometry.materials[0]['name'], 'coat')
                self.assertEqual(geometry.materials[1]['name'], 'accent')
                self.assertEqual(geometry.materials[0]['pbrMetallicRoughness']['baseColorFactor'], [.3, .5, .2, 1])
                self.assertEqual(geometry.materials[1]['pbrMetallicRoughness']['baseColorFactor'], [.9, .4, .1, 1])
                for mesh in geometry.meshes:
                    self.assertIn(mesh.material, (0, 1))

    def test_two_distinct_proportions_survive_actual_glb_export_and_reimport(self):
        cases = (
            dict(body_length=1.1, body_width=.48, body_height=.52, leg_length=.38, head_size=.31),
            dict(body_length=2.6, body_width=.9, body_height=1.2, leg_length=1.05, head_size=.7),
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            extents = []
            for index, dimensions in enumerate(cases):
                with self.subTest(dimensions=dimensions):
                    source = self.animal(**dimensions)
                    export_mesh(source, root / str(index), format='glb')
                    imported = load_character_model(root / str(index) / 'model.glb').geometry
                    self.assertEqual({mesh.name for mesh in imported.meshes}, {mesh.name for mesh in source.meshes})
                    self.assertEqual(len(imported.materials), 2)
                    for mesh in imported.meshes:
                        self.assertIn(mesh.material, (0, 1))
                    for name in ('front_left_leg', 'front_right_leg', 'rear_left_leg', 'rear_right_leg'):
                        leg = next(mesh for mesh in imported.meshes if mesh.name == name)
                        self.assertAlmostEqual(float(leg.positions[:, 1].min()), 0, places=5)
                    left = next(mesh for mesh in imported.meshes if mesh.name == 'left_ear')
                    right = next(mesh for mesh in imported.meshes if mesh.name == 'right_ear')
                    self.assertLess(float(left.positions[:, 0].mean()), 0)
                    self.assertGreater(float(right.positions[:, 0].mean()), 0)
                    all_positions = np.concatenate([mesh.positions for mesh in imported.meshes])
                    extents.append(np.ptp(all_positions, axis=0))
            self.assertGreater(extents[1][0], extents[0][0] * 1.8)
            self.assertGreater(extents[1][1], extents[0][1] * 1.8)

    def test_invalid_dimensions_colors_and_impossible_attachments_are_rejected(self):
        for change in (
            {'body_length': 0}, {'body_width': float('nan')},
            {'body_height': float('inf')}, {'leg_length': -1},
            {'head_size': 10000}, {'coat_color': (1, 2, 3)},
            {'accent_color': (float('nan'), 0, 0, 1)},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.animal(**change)


if __name__ == '__main__':
    unittest.main()
