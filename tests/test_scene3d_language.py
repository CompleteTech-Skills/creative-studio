"""Offline contract tests for precise Scene3D language previews."""
from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest

from rig_errors import RigError
from scene3d_example import build_example
from scene3d_graph import SceneGraph
from scene3d_language import apply_preview, compile_description
from scene3d_prefabs import PrefabLibrary


class Scene3DLanguageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bundle = build_example(self.root / 'source')
        self.scene = deepcopy(self.bundle['documents']['example-scene.json'])
        self.graph = SceneGraph(self.scene, external_references={})
        self.library = PrefabLibrary()

    def node(self, identifier):
        return next(item for item in self.graph.document()['nodes'] if item['id'] == identifier)

    def test_chained_relative_moves_accumulate_and_visibility_and_rename_apply(self):
        preview = compile_description(
            'move mesh 2 meters along east and then move mesh -0.5 meters along east\n'
            'set mesh hidden and then rename mesh to "Hero Mesh"', self.graph)
        self.assertEqual(preview['source_revision'], self.graph.revision)
        # Compilation stages each clause on a private graph so relative moves
        # accumulate without editing the caller's source revision.
        self.assertEqual(self.node('mesh')['transform']['translation'], [2, 0, 0])
        self.assertEqual(preview['commands']['commands'][1]['parameters']['transform'][0][3], 3.5)

        result = apply_preview(self.graph, self.library, preview)
        self.assertEqual(result['revision'], 1)
        updated = self.node('mesh')
        self.assertEqual(updated['name'], 'Hero Mesh')
        self.assertFalse(updated['visible'])
        self.assertEqual(updated['transform']['translation'], [3.5, 0, 0])

    def test_parented_move_uses_scenegraph_world_transform_and_preserves_world_distance(self):
        scene = deepcopy(self.scene)
        parent = next(item for item in scene['nodes'] if item['id'] == 'root')
        parent['transform']['translation'] = [10, 0, 0]
        parent['transform']['scale'] = [2, 1, 1]
        graph = SceneGraph(scene, external_references={})
        before = graph.evaluate_base('mesh')['world_matrix']
        preview = compile_description('move mesh 1 meter along x', graph)
        apply_preview(graph, self.library, preview)
        after = graph.evaluate_base('mesh')['world_matrix']
        self.assertAlmostEqual(after[0][3] - before[0][3], 1.0)
        self.assertAlmostEqual(after[1][3] - before[1][3], 0.0)
        self.assertAlmostEqual(after[2][3] - before[2][3], 0.0)

    def test_ambiguous_exact_name_is_rejected_with_candidate_identifiers(self):
        scene = deepcopy(self.scene)
        for item in scene['nodes']:
            if item['id'] in ('mesh', 'camera'):
                item['name'] = 'Duplicate'
        graph = SceneGraph(scene, external_references={})
        with self.assertRaises(RigError) as caught:
            compile_description('set Duplicate hidden', graph)
        message = caught.exception.report['message']
        self.assertIn('mesh', message)
        self.assertIn('camera', message)
        self.assertEqual(graph.revision, 0)

    def test_locked_node_refuses_preview_without_mutating_graph(self):
        scene = deepcopy(self.scene)
        next(item for item in scene['nodes'] if item['id'] == 'mesh')['locked'] = True
        graph = SceneGraph(scene, external_references={})
        original = graph.document()
        with self.assertRaises(RigError):
            compile_description('rename mesh to "Locked"', graph)
        self.assertEqual(graph.document(), original)

    def test_stale_preview_is_rejected_before_apply(self):
        preview = compile_description('set mesh hidden', self.graph)
        self.graph.rename('camera', 'Renamed Camera')
        before = self.graph.document()
        with self.assertRaises(RigError):
            apply_preview(self.graph, self.library, preview)
        self.assertEqual(self.graph.document(), before)

    def test_late_invalid_clause_refuses_entire_preview(self):
        original = self.graph.document()
        with self.assertRaises(RigError):
            compile_description('rename mesh to "Would Change" and then make it shiny', self.graph)
        self.assertEqual(self.graph.document(), original)
        self.assertEqual(self.graph.revision, 0)

    def test_apply_preserves_unrelated_node_and_source_files_byte_for_byte(self):
        source = self.root / 'source'
        before_files = {path.relative_to(source): path.read_bytes()
                        for path in source.rglob('*') if path.is_file()}
        unrelated_before = deepcopy(next(item for item in self.graph.document()['nodes'] if item['id'] == 'camera'))
        preview = compile_description('move mesh 0.25 meters along z', self.graph)
        apply_preview(self.graph, self.library, preview)
        unrelated_after = next(item for item in self.graph.document()['nodes'] if item['id'] == 'camera')
        self.assertEqual(unrelated_after, unrelated_before)
        after_files = {path.relative_to(source): path.read_bytes()
                       for path in source.rglob('*') if path.is_file()}
        self.assertEqual(after_files, before_files)
        self.assertEqual(hashlib.sha256((source / 'project.json').read_bytes()).digest(),
                         hashlib.sha256(before_files[Path('project.json')]).digest())


if __name__ == '__main__':
    unittest.main()
