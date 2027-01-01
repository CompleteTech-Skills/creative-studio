"""Contract tests for deterministic, bounded procedural rock geometry."""
from pathlib import Path
import sys
import tempfile
import unittest
from collections import Counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_rock import generate_rock, export_rock
from rig_import import load_character_model
from rig_geometry import analyze_geometry
from rig_errors import RigError

BASE = {
    'width': 2.0, 'height': 3.0, 'depth': 1.5,
    'material': 'granite', 'material_roughness': 0.8,
    'shape_roughness': 0.12, 'resolution': 8, 'seed': 17,
}


class Model3DRockTests(unittest.TestCase):
    def test_seeded_geometry_is_closed_outward_and_deterministic(self):
        first = generate_rock(BASE)
        again = generate_rock(dict(BASE))
        mesh = first.geometry.meshes[0]
        np.testing.assert_array_equal(mesh.positions, again.geometry.meshes[0].positions)
        np.testing.assert_array_equal(mesh.triangles, again.geometry.meshes[0].triangles)
        report = analyze_geometry(first.geometry)['meshes'][0]
        self.assertEqual(report['boundary_edges'], 0)
        self.assertEqual(report['nonmanifold_edges'], 0)
        self.assertEqual(report['degenerate_triangles'], 0)
        self.assertGreater(report['signed_volume_m3'], 0)
        positions, triangles = mesh.positions, mesh.triangles
        normals = np.cross(positions[triangles[:, 1]] - positions[triangles[:, 0]],
                           positions[triangles[:, 2]] - positions[triangles[:, 0]])
        centers = positions[triangles].mean(axis=1) - positions.mean(axis=0)
        self.assertTrue(np.all(np.einsum('ij,ij->i', normals, centers) > 0))
        edges = Counter(tuple(sorted(edge)) for tri in triangles
                        for edge in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])))
        self.assertTrue(edges)
        self.assertEqual(set(edges.values()), {2})

    def test_seed_changes_shape_but_preserves_extent_and_metadata(self):
        first = generate_rock(BASE)
        changed = generate_rock(dict(BASE, seed=18))
        self.assertFalse(np.array_equal(first.geometry.meshes[0].positions,
                                        changed.geometry.meshes[0].positions))
        mesh = first.geometry.meshes[0]
        bounds = np.stack((mesh.positions.min(axis=0), mesh.positions.max(axis=0)))
        np.testing.assert_allclose(bounds[1] - bounds[0], [2., 3., 1.5], atol=1e-9)
        self.assertEqual(first.parameters.seed, 17)
        self.assertEqual(first.parameters.material, 'granite')
        self.assertEqual(first.parameters.shape_roughness, .12)
        self.assertEqual(first.parameters.material_roughness, .8)
        self.assertEqual(first.part_id, 'rock')
        self.assertTrue(first.scale_evidence)
        np.testing.assert_allclose(first.pivot, [0., 0., 0.], atol=1e-12)
        self.assertAlmostEqual(float(bounds[0, 1]), 0., places=9)

    def test_conflicting_dimensions_and_impossible_budget_fail(self):
        with self.assertRaises(RigError):
            generate_rock(dict(BASE, dimensions=[2., 3., 1.5]))
        with self.assertRaises(RigError):
            generate_rock(dict(BASE, resolution=128, limits={'vertices': 20}))

    def test_glb_is_independently_reopened_with_bounds_and_material(self):
        rock = generate_rock(BASE)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rock'
            export_rock(rock, path)
            reopened = load_character_model(path / 'model.glb').geometry
        self.assertEqual(len(reopened.meshes), 1)
        mesh = reopened.meshes[0]
        bounds = np.stack((mesh.positions.min(axis=0), mesh.positions.max(axis=0)))
        np.testing.assert_allclose(bounds[1] - bounds[0], [2., 3., 1.5], atol=1e-6)
        material = reopened.materials[mesh.material]
        self.assertEqual(material['name'], 'granite')
        self.assertEqual(material['pbrMetallicRoughness']['roughnessFactor'], .8)


if __name__ == '__main__':
    unittest.main()
