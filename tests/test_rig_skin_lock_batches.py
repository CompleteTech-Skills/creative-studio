"""Batch restoration of manual skin locks during regeneration."""
from copy import deepcopy
from unittest.mock import patch
import unittest
import numpy as np

import rig_skinning
from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError
from rig_models import Geometry, Mesh, SkinWeights
from rig_skeleton import evaluate_fk, neutral_pose, rotate_bone
from rig_math import axis_angle
from test_rig_skinning import pruning_fixture


class RigSkinLockBatchTests(unittest.TestCase):
    def fixture(self, count=96):
        _, skeleton = pruning_fixture()
        positions = np.array([[0., i / max(1, count - 1), .07 * (i % 3)] for i in range(count)])
        geometry = Geometry([Mesh('many', positions, np.array([[0, 1, 2]], dtype=np.int64))], [dict(name='fixture')])
        return geometry, skeleton

    @staticmethod
    def joint_row(skin, vertex):
        return {skin.joints[int(j)]: float(w) for j, w in zip(skin.indices[vertex], skin.weights[vertex]) if w > 0}

    def test_many_locks_match_independent_reference_and_deform(self):
        geometry, skeleton = self.fixture()
        limits = {**DEFAULT_LIMITS, 'influences': 4}
        baseline = rig_skinning.generate_skin_weights(geometry, skeleton, method='distance', limits=limits)['many']
        assignments = {vertex: {f'j{i}': float(i + vertex % 4 + 1) for i in range(4)}
                       for vertex in range(1, 76, 2)}
        previous = rig_skinning.edit_weights(baseline, assignments, max_influences=4)
        order = list(reversed(range(len(previous.joints))))
        remap = {old: new for new, old in enumerate(order)}
        previous = SkinWeights(previous.mesh, [previous.joints[i] for i in order],
                               np.vectorize(remap.__getitem__)(previous.indices).astype(np.uint16),
                               previous.weights.copy(), previous.inverse_bind[order].copy(),
                               previous.locked.copy(), previous.method, previous.fallback_reason)
        before = deepcopy(previous)
        real_deepcopy = deepcopy
        skin_copies = []
        def counted_copy(value, *args, **kwargs):
            if isinstance(value, SkinWeights):
                skin_copies.append(1)
            return real_deepcopy(value, *args, **kwargs)
        with patch.object(rig_skinning, 'deepcopy', counted_copy):
            regenerated = rig_skinning.generate_skin_weights(
                geometry, skeleton, method='distance', previous={'many': previous}, limits=limits)['many']
        self.assertLessEqual(len(skin_copies), 1, 'lock restoration copied the whole skin more than once')

        locked = set(map(int, previous.locked))
        for vertex in range(len(geometry.meshes[0].positions)):
            actual = self.joint_row(regenerated, vertex)
            if vertex in locked:
                source = self.joint_row(previous, vertex)
                total = sum(source.values())
                expected = {name: value / total for name, value in source.items()}
                self.assertEqual(set(actual), set(expected))
                for name in expected:
                    self.assertAlmostEqual(actual[name], expected[name], places=12)
            else:
                self.assertEqual(actual, self.joint_row(baseline, vertex))
        np.testing.assert_array_equal(previous.indices, before.indices)
        np.testing.assert_array_equal(previous.weights, before.weights)

        pose = rotate_bone(skeleton, neutral_pose(skeleton), 'j1', axis_angle([0, 0, 1], .37))
        world = evaluate_fk(skeleton, pose)
        deformed = rig_skinning.deform_mesh(geometry.meshes[0], regenerated, world)
        vertex = 1
        source_position = geometry.meshes[0].positions[vertex]
        expected_position = np.zeros(3)
        for name, weight in self.joint_row(regenerated, vertex).items():
            joint_index = regenerated.joints.index(name)
            matrix = world[name] @ regenerated.inverse_bind[joint_index]
            expected_position += (matrix[:3, :3] @ source_position + matrix[:3, 3]) * weight
        np.testing.assert_allclose(deformed[vertex], expected_position, atol=1e-12)

    def assert_rejected_without_mutation(self, geometry, skeleton, old):
        before = deepcopy(old)
        with self.assertRaises(RigError):
            rig_skinning.generate_skin_weights(geometry, skeleton, previous={'many': old})
        np.testing.assert_array_equal(old.indices, before.indices)
        np.testing.assert_array_equal(old.weights, before.weights)
        np.testing.assert_array_equal(old.locked, before.locked)

    def test_malformed_lock_index_fails_without_mutating_previous_skin(self):
        geometry, skeleton = self.fixture(12)
        old = rig_skinning.generate_skin_weights(geometry, skeleton, method='distance')['many']
        old.locked = np.array([len(old.weights)], dtype=np.int64)
        self.assert_rejected_without_mutation(geometry, skeleton, old)

    def test_malformed_joint_index_fails_without_mutating_previous_skin(self):
        geometry, skeleton = self.fixture(12)
        old = rig_skinning.generate_skin_weights(geometry, skeleton, method='distance')['many']
        old = rig_skinning.edit_weights(old, {2: {'j0': 1.0}})
        old.indices[2, 0] = len(old.joints)
        self.assert_rejected_without_mutation(geometry, skeleton, old)

    def test_missing_weighted_joint_fails_without_mutating_previous_skin(self):
        geometry, skeleton = self.fixture(12)
        old = rig_skinning.generate_skin_weights(geometry, skeleton, method='distance')['many']
        old = rig_skinning.edit_weights(old, {2: {'j0': 1.0}})
        old.joints[0] = 'removed-joint'
        self.assert_rejected_without_mutation(geometry, skeleton, old)

    def test_incompatible_vertex_count_fails_without_mutating_previous_skin(self):
        geometry, skeleton = self.fixture(12)
        old = rig_skinning.generate_skin_weights(geometry, skeleton, method='distance')['many']
        old = rig_skinning.edit_weights(old, {2: {'j0': 1.0}})
        smaller, _ = self.fixture(11)
        self.assert_rejected_without_mutation(smaller, skeleton, old)


if __name__ == '__main__':
    unittest.main()
