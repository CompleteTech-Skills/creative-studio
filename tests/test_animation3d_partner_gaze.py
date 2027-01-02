"""Partner gaze samples native clips at exact scene time and keeps actor spaces explicit."""
from fractions import Fraction
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'tests'))
from rig_test_helpers import fixture
from rig_animation import evaluate_animation
from rig_errors import RigError
from rig_skeleton import evaluate_fk
from animation3d_partner_gaze import coordinate_gaze, coordinate_mutual_gaze


def actor(x=0., yaw=0.):
    c, s = np.cos(yaw), np.sin(yaw)
    result = np.eye(4)
    result[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    result[:3, 3] = [x, 0, 0]
    return result


class PartnerGazeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.rig = fixture(Path(temp.name), animated=True)
        self.rig.manifest['facial']['eyes'] = ['b2']
        self.rig.clips['bend']['loop'] = False
        self.rig.clips['neutral']['loop'] = False

    def gaze(self, time, observer=None, partner=None, target=None):
        return coordinate_gaze(
            self.rig, 'neutral', self.rig, 'bend', observer if observer is not None else actor(),
            partner if partner is not None else actor(2), target or {'kind': 'bone', 'id': 'b2'},
            time=time, interval=(Fraction(0), Fraction(1, 2)))

    def test_exact_native_time_and_world_transformed_target(self):
        time = Fraction(1, 24)
        observer, partner = actor(-1, np.pi/2), actor(3, -np.pi/2)
        report = self.gaze(time, observer, partner)
        sampled = evaluate_animation(self.rig, 'bend', float(time))['pose']
        expected = partner @ evaluate_fk(self.rig.skeleton, sampled)['b2']
        np.testing.assert_allclose(report['target_world'], expected[:3, 3], atol=1e-10)
        self.assertIn('reachable', report)
        self.assertIn('status', report)

    def test_interval_is_start_inclusive_end_exclusive_and_outside_is_unchanged(self):
        self.assertNotEqual(self.gaze(Fraction(0))['status'], 'outside-interval')
        for time in (Fraction(1, 2), Fraction(3, 4)):
            report = self.gaze(time)
            self.assertEqual(report['status'], 'outside-interval')
            expected = evaluate_animation(self.rig, 'neutral', float(time))['pose']
            self.assertEqual(report['pose'], expected)
        with self.assertRaises(RigError):
            self.gaze(Fraction(-1, 24))

    def test_out_of_order_calls_are_stateless(self):
        late = self.gaze(Fraction(1, 2))
        early = self.gaze(Fraction(1, 4))
        again = self.gaze(Fraction(1, 2))
        self.assertEqual(late['pose'], again['pose'])
        self.assertNotEqual(early['target_world'], late['target_world'])

    def test_mutual_gaze_is_order_independent(self):
        a, b = actor(-1, .3), actor(2, -.4)
        first = coordinate_mutual_gaze(self.rig, 'neutral', self.rig, 'bend', a, b,
                                       {'kind': 'bone', 'id': 'b2'}, {'kind': 'bone', 'id': 'b2'},
                                       time=Fraction(1, 4), interval=(Fraction(0), Fraction(1, 2)))
        second = coordinate_mutual_gaze(self.rig, 'bend', self.rig, 'neutral', b, a,
                                        {'kind': 'bone', 'id': 'b2'}, {'kind': 'bone', 'id': 'b2'},
                                        time=Fraction(1, 4), interval=(Fraction(0), Fraction(1, 2)))
        np.testing.assert_allclose(first['a']['target_world'], second['b']['target_world'], atol=1e-12)
        np.testing.assert_allclose(first['b']['target_world'], second['a']['target_world'], atol=1e-12)

    def test_partner_target_moves_between_exact_times_and_socket_is_resolved(self):
        one = self.gaze(Fraction(1, 4))['target_world']
        two = self.gaze(Fraction(1, 2))['target_world']
        self.assertNotEqual(one, two)
        self.rig.manifest['attachments'] = [dict(id='gaze-point', bone='b2', transform=dict(
            translation=[0., .25, 0.], rotation=[0., 0., 0., 1.], scale=[1., 1., 1.]))]
        socket = self.gaze(Fraction(1, 2), target={'kind': 'socket', 'id': 'gaze-point'})
        self.assertNotEqual(socket['target_world'], two)

    def test_eye_joint_limit_reports_unreachable_target_with_measured_error(self):
        self.rig.manifest['facial']['eyes'] = ['b2']
        self.rig.manifest['controllers']['constraints'] = [dict(
            schema_version=1, id='lock-eye', bone='b2', type='locked', axes=[0, 1, 2])]
        report = coordinate_gaze(self.rig, 'neutral', self.rig, 'neutral', actor(), actor(3),
                                 {'kind': 'bone', 'id': 'b2'}, time=Fraction(1, 4),
                                 interval=(Fraction(0), Fraction(1, 2)))
        self.assertFalse(report['reachable'])
        self.assertEqual(report['status'], 'outside-attainable-limits')
        self.assertGreater(report['viewing_error_rad'], 0.)

    def test_eye_with_rest_rotation_reports_solver_forward_direction(self):
        # The shipped eye convention has local +Z pointing along the eye bone,
        # so its rest rotation does not leave world +Z fixed.
        eye = next(bone for bone in self.rig.skeleton['bones'] if bone['id'] == 'b2')
        eye['rest']['rotation'] = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
        rest_eye = evaluate_fk(self.rig.skeleton)['b2']
        target = rest_eye[:3, 3] + np.array([0., 0., 2.])
        from animation3d_partner_gaze import _view_report
        report = _view_report(self.rig, {'bones': {}, 'morphs': {}}, actor(), target)
        self.assertTrue(report['reachable'])
        self.assertEqual(report['status'], 'reached')
        self.assertLess(report['viewing_error_rad'], 1e-4)

    def test_parallel_two_eye_gaze_is_measured_against_parallel_aim_points(self):
        # The two eyes are separated, so parallel gaze does not point at the
        # shared target from each eye's position. Both should still be reached.
        self.rig.manifest['facial']['eyes'] = ['b1', 'b2']
        for eye, x in (('b1', -.03), ('b2', .03)):
            bone = next(item for item in self.rig.skeleton['bones'] if item['id'] == eye)
            bone['parent'] = 'b0'
            bone['head'] = [x, 0., 0.]
            bone['tail'] = [x, 0., 1.]
        report = coordinate_gaze(self.rig, 'neutral', self.rig, 'neutral', actor(), actor(3),
                                 {'kind': 'bone', 'id': 'b2'}, time=Fraction(1, 4),
                                 interval=(Fraction(0), Fraction(1, 2)), vergence=False)
        self.assertTrue(report['reachable'])
        self.assertEqual(report['status'], 'reached')
        self.assertLess(report['viewing_error_rad'], 1e-4)

    def test_unrelated_pose_channels_are_preserved(self):
        self.rig.manifest['facial']['eyes'] = ['b0']
        result = coordinate_gaze(self.rig, 'bend', self.rig, 'neutral', actor(), actor(2),
                                 {'kind': 'bone', 'id': 'b2'}, time=Fraction(1, 2),
                                 interval=(Fraction(0), Fraction(3, 4)))
        original = evaluate_animation(self.rig, 'bend', .5)['pose']
        self.assertEqual(result['pose']['bones'].get('b1'), original['bones'].get('b1'))
        self.assertEqual(result['pose']['morphs'], original['morphs'])

    def test_invalid_actor_transform_missing_eye_and_target_are_rejected(self):
        for matrix in (np.zeros((4, 4)), np.full((4, 4), np.nan), np.eye(3)):
            with self.subTest(shape=matrix.shape), self.assertRaises(RigError):
                self.gaze(Fraction(1, 24), observer=matrix)
        self.rig.manifest['facial']['eyes'] = []
        with self.assertRaises(RigError):
            self.gaze(Fraction(1, 24))
        with self.assertRaises(RigError):
            coordinate_gaze(self.rig, 'bend', self.rig, 'neutral', actor(), actor(2),
                            {'kind': 'bone', 'id': 'absent'}, time=Fraction(1, 24),
                            interval=(Fraction(0), Fraction(1, 2)))


if __name__ == '__main__':
    unittest.main()
