"""Revision checked socket attach and detach operations."""
from copy import deepcopy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rig_errors import RigError
from scene3d_example import build_example, node
from scene3d_graph import SceneGraph
from rig_math import axis_angle
from scene3d_math import local_matrix


class Scene3DSocketEditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        bundle = build_example(Path(temporary.name) / 'source')
        scene = deepcopy(bundle['documents']['example-scene.json'])
        nodes = {n['id']: n for n in scene['nodes']}
        # A rotated, nonuniformly translated parent gives the socket a genuine
        # world-space frame; the prop has a nonzero authored pivot.
        nodes['root']['transform']['rotation'] = axis_angle([0, 0, 1], .4).tolist()
        owner = node('socket-owner', parent='root')
        owner['transform']['translation'] = [2., 0., 0.]
        socket = node('named-socket', 'socket', 'socket-owner')
        socket['transform']['translation'] = [0., 1., 0.]
        scene['nodes'].extend([owner, socket])
        self.prop = node('prop', parent='root')
        self.prop['transform']['translation'] = [5., 2., 0.]
        self.prop['transform']['pivot'] = [.5, 0., 0.]
        self.prop['bounds'] = dict(minimum=[-1., -1., -1.], maximum=[1., 1., 1.])
        scene['nodes'].append(self.prop)
        scene['revision'] += 1
        self.graph = SceneGraph(scene, external_references={})

    def test_keep_pose_attach_tracks_moving_socket_and_release_tracks_moved_owner(self):
        graph = self.graph
        initial = np.asarray(graph.transform('prop', space='world'))
        graph.attach_to_socket('prop', 'socket-owner', 'named-socket', expected_revision=graph.revision)
        np.testing.assert_allclose(graph.transform('prop', space='world'), initial, atol=1e-7)
        # Descendant bound aggregation sees the attached prop under the scene root.
        prop_bounds = graph.evaluate_base('prop')['world_bounds']
        root_bounds = graph.evaluate_base('root')['world_bounds']
        self.assertIsNotNone(prop_bounds)
        self.assertIsNotNone(root_bounds)
        for axis in range(3):
            self.assertLessEqual(root_bounds['minimum'][axis], prop_bounds['minimum'][axis] + 1e-8)
            self.assertGreaterEqual(root_bounds['maximum'][axis], prop_bounds['maximum'][axis] - 1e-8)

        socket_transform = graph.transform('named-socket')
        socket_transform['translation'] = [0., 3., 0.]
        graph.set_transform('named-socket', socket_transform, expected_revision=graph.revision)
        moved = np.asarray(graph.transform('prop', space='world'))
        self.assertFalse(np.allclose(moved, initial))

        owner_transform = graph.transform('socket-owner')
        owner_transform['translation'] = [4., 0., 0.]
        graph.set_transform('socket-owner', owner_transform, expected_revision=graph.revision)
        moved_with_owner = np.asarray(graph.transform('prop', space='world'))
        graph.release_from_socket('prop', expected_revision=graph.revision)
        np.testing.assert_allclose(graph.transform('prop', space='world'), moved_with_owner, atol=1e-7)
        self.assertNotIn('attachment', next(n for n in graph.document()['nodes'] if n['id'] == 'prop'))

    def test_explicit_offset_aligns_to_socket(self):
        offset = deepcopy(self.prop['transform'])
        offset['translation'] = [0., 0., 2.]
        self.graph.attach_to_socket('prop', 'socket-owner', 'named-socket', offset=offset,
                                    keep_world=False, expected_revision=self.graph.revision)
        prop_local = self.graph.transform('prop')
        expected = (np.asarray(self.graph.transform('named-socket', space='world')) @
                    local_matrix(offset) @ local_matrix(prop_local))
        np.testing.assert_allclose(self.graph.transform('prop', space='world'), expected, atol=1e-7)

    def test_rejections_are_atomic_and_valid_retry_succeeds(self):
        graph = self.graph
        before = graph.document()
        with self.assertRaises(RigError):
            graph.attach_to_socket('prop', 'root', 'named-socket', expected_revision=graph.revision)
        self.assertEqual(graph.document(), before)
        with self.assertRaises(RigError):
            graph.attach_to_socket('prop', 'socket-owner', 'missing', expected_revision=graph.revision)
        self.assertEqual(graph.document(), before)
        with self.assertRaises(RigError):
            graph.attach_to_socket('prop', 'socket-owner', 'named-socket', expected_revision=graph.revision-1)
        self.assertEqual(graph.document(), before)
        with self.assertRaises(RigError):
            graph.attach_to_socket('root', 'socket-owner', 'named-socket', expected_revision=graph.revision)
        self.assertEqual(graph.document(), before)
        graph.attach_to_socket('prop', 'socket-owner', 'named-socket', expected_revision=graph.revision)
        stable = graph.document()
        with self.assertRaises(RigError):
            graph.attach_to_socket('prop', 'socket-owner', 'named-socket', expected_revision=graph.revision)
        self.assertEqual(graph.document(), stable)

    def test_locked_owner_and_driven_prop_reject_without_document_change(self):
        graph = self.graph
        scene = graph.document()
        next(n for n in scene['nodes'] if n['id'] == 'socket-owner')['locked'] = True
        graph.replace_document(scene, expected_revision=graph.revision)
        before = graph.document()
        with self.assertRaises(RigError):
            graph.attach_to_socket('prop', 'socket-owner', 'named-socket', expected_revision=graph.revision)
        self.assertEqual(graph.document(), before)

        scene = graph.document()
        next(n for n in scene['nodes'] if n['id'] == 'socket-owner')['locked'] = False
        next(n for n in scene['nodes'] if n['id'] == 'prop')['constraints'] = [
            dict(id='follow', type='copy-transform', target='root', influence=1.)]
        graph.replace_document(scene, expected_revision=graph.revision)
        before = graph.document()
        with self.assertRaises(RigError):
            graph.attach_to_socket('prop', 'socket-owner', 'named-socket', expected_revision=graph.revision)
        self.assertEqual(graph.document(), before)

    def test_shear_from_rotated_nonuniform_parent_rejects_atomically(self):
        graph = self.graph
        # Existing owner and prop frames are independently representable; this
        # parent change makes the required local attachment transform sheared.
        scene = graph.document()
        owner = next(n for n in scene['nodes'] if n['id'] == 'socket-owner')
        owner['transform']['scale'] = [2., 1., 1.]
        socket = next(n for n in scene['nodes'] if n['id'] == 'named-socket')
        socket['transform']['rotation'] = axis_angle([0, 0, 1], .6).tolist()
        graph.replace_document(scene, expected_revision=graph.revision)
        before = graph.document()
        with self.assertRaises(RigError):
            graph.attach_to_socket('prop', 'socket-owner', 'named-socket',
                                   offset=deepcopy(self.prop['transform']), keep_world=False,
                                   expected_revision=graph.revision)
        self.assertEqual(graph.document(), before)


if __name__ == '__main__':
    unittest.main()
