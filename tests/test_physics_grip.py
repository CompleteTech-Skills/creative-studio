from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rig_attachments import prop_world, socket_world
from rig_demo import create_demo
from rig_errors import RigError
from rig_math import axis_angle, decompose, transform_matrix
from rig_skeleton import neutral_pose, rotate_bone
from physics_grip import pickup_prop


class PhysicsGripTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.rig, _ = create_demo(Path(self.temp.name) / 'human', 'humanoid', animate=False)
        self.pose = neutral_pose(self.rig.skeleton)
        self.chain_id = 'arm.right'
        self.socket_id = 'grip.right'
        self.grip_id = 'handle'
        self.grip_local = decompose(np.eye(4))
        self.grip_local['translation'] = [.12, -.03, .04]
        self.grip_local['rotation'] = axis_angle([0, 1, 0], .55).tolist()
        self.prop = dict(id='prop', owner=None, socket=None, transform=decompose(np.eye(4)),
                         grips={self.grip_id: deepcopy(self.grip_local)})

    def tearDown(self):
        self.temp.cleanup()

    def world_transform_for_socket_grip(self, pose, grip_local=None):
        socket = socket_world(self.rig, pose, self.socket_id)
        local = transform_matrix(grip_local or self.grip_local)
        return decompose(socket @ np.linalg.inv(local))

    def pickup(self, pose=None, prop=None, **kwargs):
        options = dict(chain_id=self.chain_id, socket_id=self.socket_id,
                       grip_id=self.grip_id, expected_owner=None,
                       position_tolerance_m=.002, orientation_tolerance_rad=.02)
        options.update(kwargs)
        return pickup_prop(self.rig, pose or self.pose, prop or self.prop, **options)

    def assert_failed_without_mutation(self, pose, prop, **kwargs):
        pose_before, prop_before = deepcopy(pose), deepcopy(prop)
        with self.assertRaises(RigError):
            self.pickup(pose, prop, **kwargs)
        self.assertEqual(pose, pose_before)
        self.assertEqual(prop, prop_before)

    def test_rotated_off_center_grip_preserves_world_prop_transform(self):
        prop = deepcopy(self.prop)
        prop['transform'] = self.world_transform_for_socket_grip(self.pose)
        world_before = prop_world(self.rig, self.pose, prop)
        result = self.pickup(self.pose, prop)
        self.assertEqual(result['prop']['owner'], self.rig.manifest['character']['id'])
        self.assertEqual(result['prop']['socket'], self.socket_id)
        np.testing.assert_allclose(prop_world(self.rig, result['pose'], result['prop']), world_before, atol=1e-8)
        self.assertIsNone(prop['owner'])

    def test_pickup_uses_the_supplied_moving_hand_pose(self):
        moving = rotate_bone(self.rig.skeleton, self.pose, 'upper-arm.right', axis_angle([0, 0, 1], .12))
        prop = deepcopy(self.prop)
        prop['transform'] = self.world_transform_for_socket_grip(moving)
        result = self.pickup(moving, prop)
        np.testing.assert_allclose(socket_world(self.rig, result['pose'], self.socket_id),
                                   socket_world(self.rig, moving, self.socket_id), atol=.003)
        np.testing.assert_allclose(prop_world(self.rig, result['pose'], result['prop']),
                                   prop_world(self.rig, moving, prop), atol=1e-8)

    def test_unreachable_target_fails_without_mutating_inputs(self):
        prop = deepcopy(self.prop)
        far = decompose(np.eye(4)); far['translation'] = [100., 100., 100.]
        prop['transform'] = far
        self.assert_failed_without_mutation(self.pose, prop)

    def test_stale_owner_fails_without_mutating_inputs(self):
        prop = deepcopy(self.prop); prop['owner'] = 'someone-else'; prop['socket'] = 'grip.left'
        self.assert_failed_without_mutation(self.pose, prop)

    def test_wrong_ik_endpoint_fails_without_mutating_inputs(self):
        self.assert_failed_without_mutation(self.pose, self.prop, socket_id='grip.left')

    def test_excessive_orientation_error_fails_without_mutating_inputs(self):
        prop = deepcopy(self.prop)
        world = self.world_transform_for_socket_grip(self.pose)
        world['rotation'] = axis_angle([1, 0, 0], 1.2).tolist()
        prop['transform'] = world
        self.assert_failed_without_mutation(self.pose, prop, orientation_tolerance_rad=.001)

    def test_repeated_pickup_fails_without_mutating_inputs(self):
        prop = deepcopy(self.prop); prop['transform'] = self.world_transform_for_socket_grip(self.pose)
        first = self.pickup(self.pose, prop)
        self.assert_failed_without_mutation(first['pose'], first['prop'])

    def test_tolerances_must_be_explicit_finite_and_nonnegative(self):
        for value in (0., -1., float('nan'), float('inf'), True, '0.1'):
            with self.subTest(value=value):
                with self.assertRaises(RigError):
                    pickup_prop(self.rig, self.pose, self.prop, chain_id=self.chain_id,
                                socket_id=self.socket_id, grip_id=self.grip_id,
                                expected_owner=None, position_tolerance_m=value,
                                orientation_tolerance_rad=.02)
