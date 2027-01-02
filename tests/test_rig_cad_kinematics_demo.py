"""Offline authored-sample acceptance checks for the CAD kinematics demo."""
import json
from pathlib import Path
import tempfile
import unittest
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from demonstrate_cad_kinematics import build_demo, evaluate_sample, run_demo
from cad_kinematics_clearance import check_clearance
from rig_errors import RigError


class CadKinematicsDemoTests(unittest.TestCase):
    def setUp(self):
        self.fixture = build_demo()

    def test_hand_derived_socket_position(self):
        # Four authored hinges are coaxial about Z in this fixture. At zero
        # angle, the socket is the sum of the four link offsets and its local
        # tool offset; this is an independent geometric check of FK output.
        angles = {joint['id']: 0.0 for joint in self.fixture['assembly']['joints']}
        evaluated = evaluate_sample(self.fixture, angles)
        offsets = [np.asarray(self.fixture['assembly']['joints'][i]['origin_m'], dtype=float)
                   for i in range(1, len(self.fixture['assembly']['joints']))]
        # Link heads/rest origins are the authored link translations. Add the
        # socket point in the last link frame to form a hand-computed answer.
        expected = np.asarray(self.fixture['skeleton']['bones'][0]['head'], dtype=float)
        for bone in self.fixture['skeleton']['bones'][1:]:
            expected += np.asarray(bone['rest']['translation'], dtype=float)
        expected += np.asarray(self.fixture['socket_local'], dtype=float)
        np.testing.assert_allclose(evaluated['socket_position'], expected, atol=1e-10, rtol=0)

    def test_out_of_order_replay_is_deterministic(self):
        authored = self.fixture['authored_samples']
        forward = [evaluate_sample(self.fixture, sample['joint_angles']) for sample in authored]
        reverse_then_forward = [evaluate_sample(self.fixture, sample['joint_angles'])
                                for sample in reversed(authored)]
        for left, right in zip(forward, reversed(reverse_then_forward)):
            np.testing.assert_array_equal(left['transforms'], right['transforms'])
            np.testing.assert_array_equal(left['socket_position'], right['socket_position'])
            self.assertEqual(left['max_rigid_distance_drift_m'], right['max_rigid_distance_drift_m'])

    def test_joint_limits_and_rigid_link_distances(self):
        joints = self.fixture['assembly']['joints']
        for sample in self.fixture['authored_samples']:
            for joint in joints:
                angle = sample['joint_angles'][joint['id']]
                low, high = joint['limits']['angular_rad']
                self.assertGreaterEqual(angle, low)
                self.assertLessEqual(angle, high)
            evaluated = evaluate_sample(self.fixture, sample['joint_angles'])
            self.assertLessEqual(evaluated['max_rigid_distance_drift_m'], 1e-12)
        first = joints[0]
        low, high = first['limits']['angular_rad']
        with self.assertRaises((ValueError, RigError)):
            angles = {joint['id']: 0.0 for joint in joints}
            angles[first['id']] = high + max(1e-3, high - low)
            evaluate_sample(self.fixture, angles)

    def test_deliberately_obstructed_pose_is_reported(self):
        # Put a new test-only obstacle box at the evaluated socket center. The
        # clearance helper must report this sampled pose as a penetration.
        sample = self.fixture['authored_samples'][0]
        evaluated = evaluate_sample(self.fixture, sample['joint_angles'])
        links = dict(self.fixture['link_boxes'])
        links['test-obstacle'] = {'center': [0, 0, 0], 'half_extents': [.025, .025, .025]}
        transforms = dict(evaluated['transforms'])
        transforms['test-obstacle'] = [[1, 0, 0, evaluated['socket_position'][0]],
                                       [0, 1, 0, evaluated['socket_position'][1]],
                                       [0, 0, 1, evaluated['socket_position'][2]],
                                       [0, 0, 0, 1]]
        report = check_clearance(links, [{'frame': 0, 'transforms': transforms}])
        self.assertTrue(any('test-obstacle' in collision['links']
                            for collision in report['penetrations']))

    def test_demo_writes_deterministic_acceptance(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'demo'
            report = run_demo(destination)
            acceptance = json.loads((destination / 'acceptance.json').read_text(encoding='utf-8'))
            self.assertEqual(report, acceptance)
            self.assertEqual(acceptance['motion_label'], 'authored samples')
            self.assertTrue(acceptance['clearance']['passed'])
            self.assertLessEqual(acceptance['maximum_rigid_distance_drift_m'], 1e-12)


if __name__ == '__main__':
    unittest.main()
