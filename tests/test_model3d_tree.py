"""Procedural branching tree assets retain editable branch data in GLB."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
import model3d_tree
from model3d_tree import build_tree_asset
from rig_errors import RigError
from rig_gltf import export_geometry
from rig_import import load_character_model


class Model3DTreeTests(unittest.TestCase):
    def parameters(self):
        return dict(seed=42, depth=2, branching=3, segment_budget=10,
                    length=2.0, radius=0.2, length_scale=0.7,
                    variation=0.2, branch_angle=0.65, radius_power=2.0)

    def build(self, **changes):
        return build_tree_asset(**dict(self.parameters(), **changes), radial_segments=8)

    def test_vertical_trunk_and_oblique_forks_keep_branch_graph(self):
        asset = self.build()
        segments = asset.segments
        self.assertGreater(len(segments), 1)
        self.assertIsNone(segments[0].parent)
        self.assertEqual(segments[0].start, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(segments[0].end[0], 0.0)
        self.assertAlmostEqual(segments[0].end[2], 0.0)
        self.assertGreater(segments[0].end[1], 0.0)
        self.assertTrue(all(s.parent is None or 0 <= s.parent < i
                            for i, s in enumerate(segments)))
        self.assertTrue(any(abs(s.end[0] - s.start[0]) > 1e-5 or
                            abs(s.end[2] - s.start[2]) > 1e-5
                            for s in segments[1:]))
        self.assertEqual(len(asset.branch_ids), len(segments))
        self.assertEqual(len(set(asset.branch_ids)), len(segments))
        self.assertEqual(len(asset.parents), len(segments))
        self.assertEqual(asset.parents, tuple(s.parent for s in segments))
        self.assertEqual([m['name'] for m in asset.geometry.materials], ['Bark', 'Crown'])
        self.assertTrue(any(m.id.startswith('crown-') for m in asset.geometry.meshes))

    def test_seed_repeatability_and_changed_seed(self):
        first = self.build()
        repeat = self.build()
        changed = self.build(seed=43)
        np.testing.assert_array_equal(first.geometry.meshes[0].positions,
                                      repeat.geometry.meshes[0].positions)
        np.testing.assert_array_equal(first.geometry.meshes[0].triangles,
                                      repeat.geometry.meshes[0].triangles)
        self.assertNotEqual(first.segments, changed.segments)

    def test_budget_is_checked_before_mesh_allocation(self):
        with self.assertRaises(RigError):
            build_tree_asset(**self.parameters(), radial_segments=8,
                             max_vertices=10, max_faces=10)

    def test_module_documents_overlapping_branches_are_not_fused(self):
        self.assertIn('overlapping shells', model3d_tree.__doc__)
        self.assertIn('does not fuse', model3d_tree.__doc__)

    def test_glb_roundtrip_preserves_branch_meshes_materials_and_dimensions(self):
        asset = self.build()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tree.glb'
            export_geometry(asset.geometry, path)
            reopened = load_character_model(path).geometry

        self.assertEqual([m.id for m in reopened.meshes],
                         [m.id for m in asset.geometry.meshes])
        self.assertEqual([m.material for m in reopened.meshes],
                         [m.material for m in asset.geometry.meshes])
        self.assertEqual([m['name'] for m in reopened.materials], ['Bark', 'Crown'])
        for expected, actual in zip(asset.geometry.meshes, reopened.meshes):
            np.testing.assert_allclose(actual.positions, expected.positions, atol=1e-6)
            np.testing.assert_array_equal(actual.triangles, expected.triangles)
        for index, segment in enumerate(asset.segments):
            branch = reopened.by_id()[f'branch-{index}']
            # The converter keeps the two authored rings as the first 2*sides
            # vertices; compare their radii to the source skeleton's taper.
            start_radii = np.linalg.norm(branch.positions[:8] - segment.start, axis=1)
            end_radii = np.linalg.norm(branch.positions[8:16] - segment.end, axis=1)
            np.testing.assert_allclose(start_radii, segment.radius, atol=1e-6)
            np.testing.assert_allclose(end_radii, 0.78 * segment.radius, atol=1e-6)
        source_points = np.array([p for segment in asset.segments
                                  for p in (segment.start, segment.end)])
        bark_points = np.concatenate([mesh.positions for mesh in reopened.meshes
                                      if mesh.id.startswith('branch-')])
        self.assertTrue(np.all(bark_points.min(axis=0) <= source_points.min(axis=0) + 1e-6))
        self.assertTrue(np.all(bark_points.max(axis=0) >= source_points.max(axis=0) - 1e-6))
        self.assertGreaterEqual(reopened.vertex_count, 3 * len(asset.segments))


if __name__ == '__main__':
    unittest.main()
