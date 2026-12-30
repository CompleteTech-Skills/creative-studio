"""Read-only gaze measurements from the final constrained rig pose."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rig_demo import create_demo
from rig_gaze_review import review_gaze
from rig_math import axis_angle
from rig_facial import gaze_at
from rig_skeleton import evaluate_fk, neutral_pose, rotate_bone


class RigGazeReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.rig, _ = create_demo(Path(cls.temp.name) / 'humanoid', 'humanoid', animate=False)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def review(self, pose, target):
        return review_gaze(self.rig, pose, target)

    def test_centered_target_reports_each_eye_at_target(self):
        pose = neutral_pose(self.rig.skeleton)
        before = deepcopy(pose)
        report = review_gaze(self.rig, pose, [0., 1.2, 100.])
        self.assertEqual(pose, before)
        self.assertEqual(report['anatomy_status'], 'available')
        self.assertEqual(set(report['eyes']), set(self.rig.manifest['facial']['eyes']))
        for eye in report['eyes'].values():
            self.assertTrue(eye['available'])
            self.assertLess(eye['angular_error_radians'], 1e-7)
            self.assertFalse(eye['target_behind'])
            self.assertLess(eye['closest_approach_meters'], .01)

    def test_vergence_uses_each_eye_origin_and_near_target_distance(self):
        pose = neutral_pose(self.rig.skeleton)
        target = [0.02, 1.25, 0.45]
        report = review_gaze(self.rig, pose, target, vergence=True)
        aimed = gaze_at(self.rig, pose, target, vergence=True)
        rest = evaluate_fk(self.rig.skeleton)
        world = evaluate_fk(self.rig.skeleton, aimed)
        for name, eye_report in report['eyes'].items():
            origin = world[name][:3, 3]
            aim = np.asarray(target) - origin
            aim /= np.linalg.norm(aim)
            local_forward = np.linalg.solve(rest[name][:3, :3], np.array([0., 0., 1.]))
            direction = world[name][:3, :3] @ local_forward
            direction /= np.linalg.norm(direction)
            angle = math.acos(float(np.clip(np.dot(direction, aim), -1., 1.)))
            closest = np.linalg.norm(np.cross(np.asarray(target) - origin, direction))
            self.assertAlmostEqual(eye_report['angular_error_radians'], angle, places=8)
            self.assertAlmostEqual(eye_report['closest_approach_meters'], closest, places=8)

    def test_off_axis_target_beyond_eye_limit_reports_final_pose_and_behind_ray(self):
        pose = neutral_pose(self.rig.skeleton)
        eye = self.rig.manifest['facial']['eyes'][0]
        rig = deepcopy(self.rig)
        rig.manifest['controllers']['constraints'].append(dict(
            schema_version=1, id='review-eye-limit', bone=eye, type='hinge',
            axis=[0., 1., 0.], minimum=-.12, maximum=.12))
        origin = evaluate_fk(rig.skeleton, pose)[eye][:3, 3]
        target = origin + np.array([0., 0., -2.])
        report = review_gaze(rig, pose, target)
        measured = report['eyes'][eye]
        self.assertTrue(measured['available'])
        self.assertGreater(measured['angular_error_radians'], 2.8)
        self.assertTrue(measured['target_behind'])
        self.assertGreater(measured['closest_approach_meters'], 0.)

    def test_rotated_head_direction_uses_final_world_transform(self):
        pose = rotate_bone(self.rig.skeleton, neutral_pose(self.rig.skeleton),
                           'head', axis_angle([0., 1., 0.], .45))
        head_world = evaluate_fk(self.rig.skeleton, pose)['head']
        target = head_world[:3, 3] + head_world[:3, :3] @ np.array([0., 0., 4.])
        before = deepcopy(pose)
        report = review_gaze(self.rig, pose, target, head_follow=.4)
        self.assertEqual(pose, before)
        for eye in report['eyes'].values():
            self.assertLess(eye['angular_error_radians'], 1e-7)
            self.assertFalse(eye['target_behind'])

    def test_missing_eyes_are_unavailable_not_successful_aim(self):
        rig = deepcopy(self.rig)
        rig.manifest['facial']['eyes'] = []
        result = review_gaze(rig, neutral_pose(rig.skeleton), [0., 1., 2.])
        self.assertEqual(result['anatomy_status'], 'unavailable')
        self.assertEqual(result['eyes'], {})


if __name__ == '__main__':
    unittest.main()
