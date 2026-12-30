"""Native bake comparisons must measure evaluated rig and skinned results."""
from copy import deepcopy
import math
import tempfile
import unittest

from rig_animation import bake_clip
from rig_errors import RigError
from rig_math import axis_angle
from rig_skeleton import neutral_pose, rotate_bone
from rig_test_helpers import fixture
from animation3d_bake_error import compare_bake_error


class Animation3DBakeErrorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)
        self.tolerances = dict(position_tolerance=1e-6, angular_tolerance=1e-6,
                               morph_tolerance=1e-6, vertex_tolerance=1e-6)

    def compare(self, source, candidate, **kwargs):
        return compare_bake_error(self.rig, source, candidate,
                                  **(self.tolerances | kwargs))

    def test_faithful_bake_reports_pass_and_terminal_sample(self):
        source = deepcopy(self.rig.clips['bend'])
        baked = bake_clip(self.rig, source, fps=24)
        report = self.compare(source, baked, max_samples=128)
        self.assertTrue(report['within_tolerance'])
        self.assertEqual(report['sample_times'][0], 0.)
        self.assertEqual(report['sample_times'][-1], source['duration'])
        self.assertLessEqual(len(report['sample_times']), 128)

    def test_opposite_quaternion_signs_are_equivalent(self):
        source = deepcopy(self.rig.clips['bend'])
        opposite = deepcopy(source)
        for track in opposite['tracks']:
            if track['path'] == 'rotation':
                track['values'] = [[-value for value in key] for key in track['values']]
        report = self.compare(source, opposite)
        self.assertTrue(report['within_tolerance'])
        self.assertAlmostEqual(report['max_joint_angular_error'], 0., places=8)

    def test_removed_interior_bend_is_found_between_matching_endpoints(self):
        rest = neutral_pose(self.rig.skeleton)
        bent = rotate_bone(self.rig.skeleton, rest, 'b1', axis_angle([0, 0, 1], .9))
        source = self._three_pose_clip('bend-source', [rest, bent, rest])
        candidate = self._three_pose_clip('bend-removed', [rest, rest, rest])
        report = self.compare(source, candidate, angular_tolerance=.01,
                              position_tolerance=.01, vertex_tolerance=.01,
                              max_samples=128)
        self.assertFalse(report['within_tolerance'])
        self.assertGreater(report['max_joint_angular_error'], .5)
        self.assertIn(.5, report['sample_times'])

    def test_morph_only_difference_is_measured_in_morph_and_vertices(self):
        rest = neutral_pose(self.rig.skeleton)
        changed = deepcopy(rest)
        changed['morphs'] = {'strip': {'blink': 1.}}
        source = self._three_pose_clip('morph-source', [rest, changed, rest])
        candidate = self._three_pose_clip('morph-removed', [rest, rest, rest])
        report = self.compare(source, candidate, vertex_indices=[2, 3],
                              morph_tolerance=.01, vertex_tolerance=.01,
                              max_samples=128)
        self.assertFalse(report['within_tolerance'])
        self.assertGreater(report['max_morph_error'], .9)
        self.assertGreater(report['max_vertex_displacement'], .1)
        self.assertEqual(report['worst_vertex']['mesh'], 'strip')

    def test_input_clips_are_not_mutated(self):
        source = deepcopy(self.rig.clips['bend'])
        candidate = deepcopy(source)
        saved_source, saved_candidate = deepcopy(source), deepcopy(candidate)
        self.compare(source, candidate)
        self.assertEqual(source, saved_source)
        self.assertEqual(candidate, saved_candidate)

    def test_duration_mismatch_and_invalid_tolerances_are_rejected(self):
        source = deepcopy(self.rig.clips['bend'])
        other = deepcopy(source)
        other['duration'] += .25
        with self.assertRaises(RigError):
            self.compare(source, other)
        for name, value in (('position_tolerance', -1.), ('angular_tolerance', math.nan),
                            ('morph_tolerance', math.inf), ('vertex_tolerance', -0.1)):
            with self.subTest(name=name), self.assertRaises(RigError):
                self.compare(source, source, **{name: value})

    def test_sample_budget_is_enforced_and_exact_key_times_are_included(self):
        rest = neutral_pose(self.rig.skeleton)
        source = self._three_pose_clip('sample-source', [rest, rest, rest])
        candidate = deepcopy(source)
        with self.assertRaises(RigError):
            self.compare(source, candidate, max_samples=2)
        report = self.compare(source, candidate, max_samples=9)
        self.assertTrue({0., .5, 1.}.issubset(set(report['sample_times'])))
        self.assertLessEqual(len(report['sample_times']), 9)

    def _three_pose_clip(self, identifier, poses):
        from rig_animation import clip_from_poses
        return clip_from_poses(self.rig, identifier, [0., .5, 1.], poses, fps=12)


if __name__ == '__main__':
    unittest.main()
