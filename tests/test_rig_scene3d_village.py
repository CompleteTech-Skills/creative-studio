"""Offline nested courtyard prefab editing across portable saved revisions."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scene3d_contracts import load_project
from scene3d_prefabs import PrefabLibrary
from demonstrate_scene3d_village import demonstrate


class Scene3DVillageRevisionTests(unittest.TestCase):
    def test_nested_courtyards_upgrade_one_instance_and_reopen_both_revisions(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'village-demo'
            report = demonstrate(destination)

            self.assertEqual(report['reopened_status'], 'hash-and-contract-verified')
            before, after = report['before'], report['after']
            self.assertEqual(set(before), {'chosen', 'untouched'})
            self.assertEqual(set(after), {'chosen', 'untouched'})
            self.assertEqual(before['chosen']['reference'], before['untouched']['reference'])
            self.assertEqual(after['untouched']['reference'], before['untouched']['reference'])
            self.assertNotEqual(after['chosen']['reference'], before['chosen']['reference'])
            self.assertEqual(before['chosen']['nested_prop_reference'], before['untouched']['nested_prop_reference'])
            self.assertEqual(after['untouched']['nested_prop_reference'], before['untouched']['nested_prop_reference'])
            self.assertNotEqual(after['chosen']['nested_prop_reference'], before['chosen']['nested_prop_reference'])

            for phase in (before, after):
                left, right = phase['chosen'], phase['untouched']
                self.assertTrue(left['node_ids'])
                self.assertTrue(right['node_ids'])
                self.assertTrue(set(left['node_ids']).isdisjoint(right['node_ids']))
                self.assertEqual(np.asarray(left['world_matrix']).shape, (4, 4))
                self.assertTrue(np.isfinite(np.asarray(left['world_matrix'], dtype=float)).all())
                self.assertEqual(len(left['content_sha256']), 64)
                self.assertTrue(all(c in '0123456789abcdef' for c in left['content_sha256']))

            self.assertNotEqual(before['chosen']['content_sha256'], after['chosen']['content_sha256'])
            self.assertEqual(after['untouched']['content_sha256'], before['untouched']['content_sha256'])
            self.assertTrue(report['upgrade']['applied'])
            self.assertFalse(report['unresolved_conflict']['applied'])
            self.assertTrue(report['unresolved_conflict']['conflicts'])
            self.assertTrue(report['source_unchanged'])
            self.assertTrue(report['override_preserved'])

            # Reopen the portable post-upgrade snapshot independently and inspect
            # expanded mesh nodes, so the receipt alone cannot stand in for geometry.
            reopened = load_project(report['snapshot'])
            scene_path = reopened['project']['scenes'][-1]['path']
            graph_scene = reopened['documents'][scene_path]
            library = PrefabLibrary.from_bundle(reopened)
            expanded = library.expand(graph_scene)
            expanded_scene = expanded['scene']
            mapping = expanded['mappings']
            self.assertIn('chosen', mapping)
            self.assertIn('untouched', mapping)
            nodes = {node['id']: node for node in expanded_scene['nodes']}
            for key in ('chosen', 'untouched'):
                instance_meshes = [nodes[identifier] for identifier in mapping[key].values()
                                   if identifier in nodes and nodes[identifier]['type'] == 'mesh_instance']
                self.assertTrue(instance_meshes, key)
                self.assertTrue(all(node.get('asset') for node in instance_meshes))

            earlier = load_project(report['earlier_snapshot'])
            old_scene = earlier['documents'][earlier['project']['scenes'][-1]['path']]
            old_instances = {node['id']: node for node in old_scene['nodes']
                             if node['type'] == 'prefab_instance'}
            self.assertEqual(old_instances['chosen']['prefab'], before['chosen']['reference'])
            self.assertEqual(old_instances['untouched']['prefab'], before['untouched']['reference'])


if __name__ == '__main__':
    unittest.main()
