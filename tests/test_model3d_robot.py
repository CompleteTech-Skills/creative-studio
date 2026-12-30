"""Procedural rigid robot assembly regressions."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import model3d_robot
from rig_errors import RigError


class RobotAssemblyTests(unittest.TestCase):
    def setUp(self):
        self.description = {
            'kind': 'robot',
            'dimensions': {
                'torso': [0.30, 0.42, 0.18], 'head': [0.20, 0.20, 0.18],
                'upper_arm': [0.09, 0.22, 0.09], 'forearm': [0.08, 0.20, 0.08],
                'thigh': [0.13, 0.25, 0.13], 'lower_leg': [0.11, 0.24, 0.11],
                'foot': [0.12, 0.07, 0.20],
            },
            'materials': {
                'shell': [0.2, 0.4, 0.8, 1.0], 'joint': [0.1, 0.1, 0.12, 1.0],
            },
            'part_materials': {'torso': 'shell', 'head': 'shell', 'upper_arm': 'shell',
                               'forearm': 'shell', 'thigh': 'shell', 'lower_leg': 'joint',
                               'foot': 'joint'},
        }

    def test_seed_and_description_regenerate_identically(self):
        first = model3d_robot.build_robot(self.description, seed=17)
        second = model3d_robot.build_robot(self.description, seed=17)
        self.assertEqual(first.seed, 17)
        self.assertEqual(list(first.parts), list(second.parts))
        self.assertEqual(first.geometry.materials, second.geometry.materials)
        for a, b in zip(first.geometry.meshes, second.geometry.meshes):
            self.assertEqual(a.id, b.id)
            self.assertEqual(a.name, b.name)
            self.assertEqual(a.material, b.material)
            self.assertEqual(a.positions.tolist(), b.positions.tolist())
            self.assertEqual(a.triangles.tolist(), b.triangles.tolist())

    def test_elbow_pose_moves_only_left_forearm(self):
        neutral = model3d_robot.build_robot(self.description, seed=3)
        posed_description = {**self.description, 'pose': {'left_elbow': 55}}
        posed = model3d_robot.build_robot(posed_description, seed=3)
        self.assertEqual(set(neutral.parts), set(posed.parts))
        self.assertNotEqual(neutral.parts['left_forearm'].position,
                            posed.parts['left_forearm'].position)
        for name in ('torso', 'head', 'left_upper_arm', 'right_upper_arm',
                     'right_forearm', 'left_thigh', 'right_thigh'):
            self.assertEqual(neutral.parts[name].position, posed.parts[name].position, name)

    def test_impossible_proportions_are_rejected_before_geometry_allocation(self):
        bad = {**self.description, 'dimensions': {**self.description['dimensions'],
                                                   'forearm': [0.08, 2.0, 0.08]}}
        with patch.object(model3d_robot, 'primitive', wraps=model3d_robot.primitive) as allocate:
            with self.assertRaises(RigError):
                model3d_robot.build_robot(bad)
        allocate.assert_not_called()


    def test_aggregate_geometry_limits_are_rejected_before_allocation(self):
        with patch.object(model3d_robot, 'primitive', wraps=model3d_robot.primitive) as allocate:
            with self.assertRaises(RigError):
                model3d_robot.build_robot(self.description, limits={'vertices': 87})
        allocate.assert_not_called()

    def test_named_part_attachments_coincide(self):
        assembly = model3d_robot.build_robot(self.description)
        for part in assembly.parts.values():
            if part.parent is None:
                continue
            self.assertIsNotNone(part.attachment, part.name)
            # Each record exposes matching local anchor positions on its parent
            # and child, so assembly placement preserves their coincidence.
            self.assertEqual(tuple(part.attachment['parent']), tuple(part.attachment['child']), part.name)

    def test_glb_roundtrip_keeps_named_parts_and_material_separation(self):
        assembly = model3d_robot.build_robot(self.description, seed=9)
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / 'robot'
            manifest = assembly.export_glb(target)
            glb = target / 'model.glb'
            self.assertTrue(glb.is_file())
            self.assertTrue(manifest)
            from rig_import import load_character_model
            imported = load_character_model(glb)
            self.assertEqual({mesh.name for mesh in imported.geometry.meshes}, set(assembly.parts))
            self.assertGreaterEqual(len(imported.geometry.materials), 2)
            self.assertGreaterEqual(len({mesh.material for mesh in imported.geometry.meshes}), 2)
            self.assertEqual({material['name'] for material in imported.geometry.materials},
                             {'shell', 'joint'})

    def test_unknown_language_and_material_references_are_rejected(self):
        for invalid in (
            {**self.description, 'instructions': 'make it look heroic'},
            {**self.description, 'part_materials': {'torso': 'missing'}},
            {**self.description, 'pose': {'left_shoulder': 10}},
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(RigError):
                    model3d_robot.build_robot(invalid)


if __name__ == '__main__':
    unittest.main()
