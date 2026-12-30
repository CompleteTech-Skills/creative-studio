"""Procedural sword geometry remains named, measurable and exportable."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_sword import build_sword
from rig_errors import RigError
from rig_geometry import analyze_geometry
from rig_gltf import export_geometry
from rig_import import load_character_model


class Model3DSwordTests(unittest.TestCase):
    def check_variant(self, blade_length):
        blade_width = .08
        blade_thickness = .012
        grip_length = .16
        guard_span = .22
        geometry = build_sword(blade_length=blade_length, blade_width=blade_width,
                               blade_thickness=blade_thickness,
                               grip_length=grip_length, guard_span=guard_span)
        self.assertEqual([mesh.id for mesh in geometry.meshes],
                         ['blade', 'guard', 'grip', 'pommel'])
        self.assertEqual([mesh.name for mesh in geometry.meshes],
                         ['blade', 'guard', 'grip', 'pommel'])
        self.assertEqual(len({mesh.material for mesh in geometry.meshes}), 4)
        self.assertEqual(len({m.get('name') for m in geometry.materials}), 4)

        by_name = {mesh.name: mesh for mesh in geometry.meshes}
        blade = by_name['blade'].positions
        guard = by_name['guard'].positions
        grip = by_name['grip'].positions
        pommel = by_name['pommel'].positions
        self.assertAlmostEqual(blade[:, 1].max() - blade[:, 1].min(), blade_length, places=6)
        self.assertAlmostEqual(blade[:, 0].max() - blade[:, 0].min(), blade_width, places=6)
        self.assertAlmostEqual(blade[:, 2].max() - blade[:, 2].min(), blade_thickness, places=6)
        self.assertAlmostEqual(guard[:, 0].max() - guard[:, 0].min(), guard_span, places=6)
        self.assertAlmostEqual(grip[:, 1].max() - grip[:, 1].min(), grip_length, places=6)

        # The adjoining parts meet on their attachment planes; no dimension-derived gap.
        self.assertAlmostEqual(blade[:, 1].min(), 0., places=7)
        self.assertAlmostEqual(guard[:, 1].max(), 0., places=7)
        self.assertAlmostEqual(grip[:, 1].max(), guard[:, 1].min(), places=7)
        self.assertAlmostEqual(pommel[:, 1].max(), grip[:, 1].min(), places=7)

        reports = analyze_geometry(geometry)['meshes']
        for report in reports:
            with self.subTest(part=report['id']):
                self.assertEqual(report['boundary_edges'], 0)
                self.assertEqual(report['nonmanifold_edges'], 0)
                self.assertEqual(report['degenerate_triangles'], 0)
                self.assertGreater(report['signed_volume_m3'], 0.)
        # The tapered point is closed and has no zero-area triangles.
        self.assertGreater(blade[:, 1].max(), blade_length - 1e-7)

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'sword.glb'
            export_geometry(geometry, path)
            loaded = load_character_model(path).geometry
        self.assertEqual([mesh.name for mesh in loaded.meshes],
                         ['blade', 'guard', 'grip', 'pommel'])
        self.assertEqual([material.get('name') for material in loaded.materials],
                         [material.get('name') for material in geometry.materials])
        for before, after in zip(geometry.meshes, loaded.meshes):
            self.assertEqual(before.material, after.material)
            np.testing.assert_allclose(before.positions, after.positions, atol=1e-6)

    def test_short_sword_exports_with_actual_dimensions_and_interfaces(self):
        self.check_variant(.55)

    def test_long_sword_exports_with_actual_dimensions_and_interfaces(self):
        self.check_variant(1.35)

    def test_distinct_user_materials_are_preserved(self):
        materials = {part: {'name': part + '-finish',
                            'pbrMetallicRoughness': {'baseColorFactor': [i / 4, .4, .6, 1.]}}
                     for i, part in enumerate(('blade', 'guard', 'grip', 'pommel'), 1)}
        geometry = build_sword(materials=materials)
        for mesh in geometry.meshes:
            self.assertEqual(geometry.materials[mesh.material]['name'], mesh.name + '-finish')

    def test_dimensions_that_detach_or_collapse_parts_are_rejected(self):
        invalid = [
            {'blade_length': 0.},
            {'blade_width': 0.},
            {'blade_thickness': 0.},
            {'grip_length': 0.},
            {'guard_span': 0.},
            {'guard_span': .01},
            {'blade_width': .22},
            {'blade_length': float('nan')},
        ]
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(RigError):
                build_sword(**options)


if __name__ == '__main__':
    unittest.main()
