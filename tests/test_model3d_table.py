"""Procedural table description contracts; synthetic fixtures are not production artwork."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_table import build_table, parse_table_description
from rig_errors import RigError
from model3d_interchange import export_mesh
from rig_import import load_character_model


DESCRIPTION = ('tabletop 120 cm x 80 cm x 5 cm, height 75 cm, leg width 6 cm, '
               'top material oak, leg material steel')


class TableDescriptionTests(unittest.TestCase):
    def test_explicit_dimensions_and_supported_materials_are_normalized_to_meters(self):
        params = parse_table_description(DESCRIPTION)
        self.assertAlmostEqual(params.width, 1.2)
        self.assertAlmostEqual(params.depth, .8)
        self.assertAlmostEqual(params.thickness, .05)
        self.assertAlmostEqual(params.height, .75)
        self.assertAlmostEqual(params.leg_width, .06)
        self.assertEqual(params.top_material, 'oak')
        self.assertEqual(params.leg_material, 'steel')

    def test_case_insensitive_supported_material_choices(self):
        value = 'tabletop 900 mm x 600 mm x 40 mm, height 720 mm, leg width 50 mm, top material maple, leg material aluminum'
        params = parse_table_description(value.upper())
        self.assertEqual((params.top_material, params.leg_material), ('maple', 'aluminum'))
        self.assertAlmostEqual(params.width, .9)
        self.assertAlmostEqual(params.height, .72)

    def test_rejects_missing_or_ambiguous_units_and_unsupported_language(self):
        bad = [
            'tabletop 120 x 80 x 5 cm, height 75 cm, leg width 6 cm, top material oak, leg material steel',
            'tabletop 120 cm x 80 cm x 5 cm, height 75, leg width 6 cm, top material oak, leg material steel',
            'tabletop 120 cm x 80 cm x 5 cm, height 75 cm, leg width 6 cm, top material oak, leg material steel, modern',
            'tabletop 120 cm x 80 cm x 5 cm, height 75 cm, leg width 6 cm, top material oak, leg material glass',
            'a really sturdy oak table with four legs',
            'tabletop 120 cm x 80 inches x 5 cm, height 75 cm, leg width 6 cm, top material oak, leg material steel',
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(RigError):
                parse_table_description(text)

    def test_rejects_impossible_and_nonfinite_dimensions(self):
        for text in [
            'tabletop 4 cm x 80 cm x 5 cm, height 75 cm, leg width 6 cm, top material oak, leg material steel',
            'tabletop 120 cm x 80 cm x 5 cm, height 5 cm, leg width 6 cm, top material oak, leg material steel',
            'tabletop 120 cm x 80 cm x 5 cm, height 75 cm, leg width 60 cm, top material oak, leg material steel',
            'tabletop 0 cm x 80 cm x 5 cm, height 75 cm, leg width 6 cm, top material oak, leg material steel',
            'tabletop 120 cm x 80 cm x 5 cm, height -75 cm, leg width 6 cm, top material oak, leg material steel',
        ]:
            with self.subTest(text=text), self.assertRaises(RigError):
                parse_table_description(text)

    def test_table_is_repeatable_and_has_four_individually_editable_legs(self):
        first, second = build_table(DESCRIPTION), build_table(DESCRIPTION)
        self.assertEqual([m.id for m in first.geometry.meshes],
                         ['table.top', 'table.leg.front_left', 'table.leg.front_right',
                          'table.leg.back_left', 'table.leg.back_right'])
        self.assertEqual([m.id for m in first.geometry.meshes], [m.id for m in second.geometry.meshes])
        self.assertEqual([m.name for m in first.geometry.meshes], [m.name for m in second.geometry.meshes])
        for a, b in zip(first.geometry.meshes, second.geometry.meshes):
            np.testing.assert_array_equal(a.positions, b.positions)
            np.testing.assert_array_equal(a.triangles, b.triangles)
        self.assertEqual(len(first.attachments), 4)
        self.assertEqual({item.id for item in first.attachments},
                         {'front_left', 'front_right', 'back_left', 'back_right'})

    def test_leg_placement_floor_contact_bounds_and_material_identity(self):
        table = build_table(DESCRIPTION)
        meshes = table.geometry.by_id()
        top = meshes['table.top']
        self.assertAlmostEqual(np.ptp(top.positions[:, 0]), 1.2, places=6)
        self.assertAlmostEqual(np.ptp(top.positions[:, 2]), .8, places=6)
        self.assertAlmostEqual(np.max(top.positions[:, 1]), .75, places=6)
        self.assertAlmostEqual(np.min(top.positions[:, 1]), .70, places=6)
        for name in ('table.leg.front_left', 'table.leg.front_right',
                     'table.leg.back_left', 'table.leg.back_right'):
            self.assertAlmostEqual(np.min(meshes[name].positions[:, 1]), 0., places=7)
            self.assertAlmostEqual(np.max(meshes[name].positions[:, 1]), .70, places=6)
        attachments = {a.id: a.position for a in table.attachments}
        left, right = attachments['front_left'], attachments['front_right']
        back_left, back_right = attachments['back_left'], attachments['back_right']
        self.assertLess(left[0], right[0])
        self.assertLess(back_left[2], left[2])
        self.assertGreater(right[2], back_right[2])
        self.assertEqual(meshes['table.top'].material, 0)
        self.assertTrue(all(meshes[name].material == 1 for name in meshes if name != 'table.top'))
        self.assertEqual([m['name'] for m in table.geometry.materials], ['oak', 'steel'])

    def test_real_glb_roundtrip_keeps_part_ids_bounds_and_material_assignments(self):
        table = build_table(DESCRIPTION)
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'table-export'
            path = destination / 'model.glb'
            # This fixture is procedural test geometry, not production artwork or approval.
            export_mesh(table.geometry, destination, format='glb')
            imported = load_character_model(path).geometry
        self.assertEqual([m.id for m in imported.meshes], [m.id for m in table.geometry.meshes])
        self.assertEqual([m.name for m in imported.meshes], [m.name for m in table.geometry.meshes])
        for actual, expected in zip(imported.meshes, table.geometry.meshes):
            np.testing.assert_allclose(actual.positions, expected.positions, atol=1e-7)
            self.assertEqual(actual.material, expected.material)
        self.assertEqual([m['name'] for m in imported.materials], ['oak', 'steel'])
        points = np.concatenate([mesh.positions for mesh in imported.meshes])
        np.testing.assert_allclose(points.min(axis=0), [-.6, 0., -.4], atol=1e-7)
        np.testing.assert_allclose(points.max(axis=0), [.6, .75, .4], atol=1e-7)


if __name__ == '__main__':
    unittest.main()
