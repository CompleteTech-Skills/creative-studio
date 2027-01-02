"""Reversible in-memory Editor3D transform transactions over a real Scene3D graph."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from rig_errors import RigError
from scene3d_contracts import read_document
from scene3d_graph import SceneGraph
from scene3d_prefabs import PrefabLibrary
from editor3d_commands import apply_set_transform


class EditorTransformTransactionTests(unittest.TestCase):
    def setUp(self):
        self.graph = SceneGraph(read_document(ROOT / 'examples/scene3d-contracts/example-scene.json'))
        self.library = PrefabLibrary()

    def command(self, target, x):
        return {'operation': 'set-transform', 'target': target, 'payload': {
            'transform': {'translation': [x, 0, 0], 'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1]}}}

    def envelope(self, commands):
        return {'schema_version': 1, 'expected_revision': self.graph.revision,
                'expected_digest': self.graph.digest, 'commands': commands}

    def test_parented_apply_returns_reverse_inverse_and_undo_is_new_commit(self):
        before = self.graph.document()
        result = apply_set_transform(self.graph, self.library,
                                     self.envelope([self.command('root', 5), self.command('mesh', 7)]))
        self.assertEqual(self.graph.revision, before['revision'] + 1)
        self.assertEqual(self.graph.transform('root')['translation'], [5, 0, 0])
        self.assertEqual(self.graph.transform('mesh')['translation'], [7, 0, 0])
        inverse = result['inverse']
        self.assertEqual([item['target'] for item in inverse], ['mesh', 'root'])
        undo = apply_set_transform(self.graph, self.library, {
            'schema_version': 1, 'expected_revision': self.graph.revision,
            'expected_digest': self.graph.digest, 'commands': inverse})
        self.assertEqual(self.graph.transform('root'), before['nodes'][0]['transform'])
        self.assertEqual(self.graph.transform('mesh'), before['nodes'][1]['transform'])
        self.assertEqual(undo['revision'], before['revision'] + 2)

    def test_repeated_target_inverse_restores_authoritative_original(self):
        original = self.graph.transform('mesh')
        result = apply_set_transform(self.graph, self.library,
                                     self.envelope([self.command('mesh', 4), self.command('mesh', 9)]))
        self.assertEqual(self.graph.transform('mesh')['translation'], [9, 0, 0])
        self.assertEqual(len(result['inverse']), 1)
        apply_set_transform(self.graph, self.library, {
            'schema_version': 1, 'expected_revision': self.graph.revision,
            'expected_digest': self.graph.digest, 'commands': result['inverse']})
        self.assertEqual(self.graph.transform('mesh'), original)

    def test_pivot_transform_is_accepted_and_inverse_restores_it(self):
        scene = self.graph.document()
        mesh = next(node for node in scene['nodes'] if node['id'] == 'mesh')
        mesh['transform']['pivot'] = [0.5, 0, 0]
        self.graph = SceneGraph(scene)
        original = self.graph.transform('mesh')
        result = apply_set_transform(self.graph, self.library,
                                     self.envelope([self.command('mesh', 5)]))
        self.assertEqual(result['inverse'][0]['payload']['transform'], original)
        apply_set_transform(self.graph, self.library, {
            'schema_version': 1, 'expected_revision': self.graph.revision,
            'expected_digest': self.graph.digest, 'commands': result['inverse']})
        self.assertEqual(self.graph.transform('mesh'), original)

    def test_scene3d_scale_limit_is_reported_as_payload_error_before_commit(self):
        before = self.graph.document()
        command = self.command('mesh', 5)
        command['payload']['transform']['scale'] = [2_000_000, 1, 1]
        with self.assertRaises(RigError) as raised:
            apply_set_transform(self.graph, self.library, self.envelope([command]))
        self.assertEqual(raised.exception.report['code'], 'EDITOR3D_PAYLOAD')
        self.assertEqual(self.graph.document(), before)

    def test_stale_digest_and_invalid_payload_leave_graph_unchanged(self):
        before = self.graph.document()
        stale = self.envelope([self.command('mesh', 4)])
        stale['expected_digest'] = '0' * 64
        with self.assertRaises(RigError):
            apply_set_transform(self.graph, self.library, stale)
        bad = self.envelope([{'operation': 'set-transform', 'target': 'mesh', 'payload': {'transform': {'translation': [float('nan'), 0, 0]}}}])
        with self.assertRaises(RigError):
            apply_set_transform(self.graph, self.library, bad)
        self.assertEqual(self.graph.document(), before)

    def test_locked_target_and_last_command_failure_are_atomic(self):
        scene = self.graph.document()
        next(node for node in scene['nodes'] if node['id'] == 'camera')['locked'] = True
        self.graph = SceneGraph(scene)
        before = self.graph.document()
        with self.assertRaises(RigError):
            apply_set_transform(self.graph, self.library, self.envelope([
                self.command('mesh', 8), self.command('camera', 2)]))
        self.assertEqual(self.graph.document(), before)


if __name__ == '__main__':
    unittest.main()
