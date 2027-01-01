from copy import deepcopy
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from rig_attachments import solve_grasp, socket_world
from rig_demo import create_demo
from rig_math import axis_angle, decompose, matrix_quaternion, qmatrix, qmul, transform_matrix
from rig_skeleton import evaluate_fk, neutral_pose


class GraspTravelTests(unittest.TestCase):
    def test_humanoid_grasp_keeps_character_space_elbow_and_hand_during_travel_and_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            rig, _ = create_demo(directory + '/humanoid', 'humanoid', animate=False)
            skeleton = rig.skeleton
            chain = next(c for c in rig.manifest['controllers']['ik'] if c['id'] == 'arm.right')
            socket_id = 'grip.right'
            elbow = chain['bones'][-2]
            grip = decompose(np.eye(4))
            grip['translation'] = [.12, -.04, .08]

            rest = neutral_pose(skeleton)
            initial_socket = socket_world(rig, rest, socket_id)
            object_matrix = initial_socket @ np.linalg.inv(transform_matrix(grip))
            object_transform = decompose(object_matrix)

            def root_values(placement):
                root_rest = next(b['rest'] for b in skeleton['bones'] if b['id'] == skeleton['root'])
                scale = float(np.linalg.norm(placement[:3, 0]))
                rotation = matrix_quaternion(placement[:3, :3] / scale)
                return dict(translation=(placement[:3, :3] @ root_rest['translation'] + placement[:3, 3]).tolist(),
                            rotation=qmul(rotation, root_rest['rotation']).tolist(),
                            scale=(scale * np.asarray(root_rest['scale'])).tolist())

            def sample(placement):
                pose = deepcopy(rest)
                if not np.array_equal(placement, np.eye(4)):
                    pose['bones'][skeleton['root']] = root_values(placement)
                carried_object = decompose(placement @ object_matrix)
                before = (deepcopy(pose), deepcopy(carried_object), deepcopy(grip))
                result = solve_grasp(rig, pose, chain['id'], socket_id, carried_object, grip)
                self.assertEqual((pose, carried_object, grip), before)
                self.assertTrue(result['converged'])
                world = evaluate_fk(skeleton, result['pose'])
                root_inverse = np.linalg.inv(world[skeleton['root']])
                hand = socket_world(rig, result['pose'], socket_id)
                return root_inverse @ world[elbow], root_inverse @ hand

            reference = sample(np.eye(4))
            for travel, heading in (([0., 0., 0.], 0.), ([0., 0., 3.], 0.),
                                    ([0., 0., 10.], 0.), ([0., 0., 3.], math.pi / 2),
                                    ([0., 0., 10.], -math.pi / 2)):
                placement = np.eye(4)
                placement[:3, :3] = qmatrix(axis_angle([0., 1., 0.], heading))
                placement[:3, 3] = travel
                with self.subTest(travel=travel, heading=heading):
                    actual = sample(placement)
                    np.testing.assert_allclose(actual[0], reference[0], atol=2e-5)
                    np.testing.assert_allclose(actual[1], reference[1], atol=2e-5)


if __name__ == '__main__':
    unittest.main()
