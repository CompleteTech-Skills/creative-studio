from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
from asset_contracts import hash_object
from bridge_2d3d_sampling import sample_rig_states
from rig_animation import clip_from_poses, evaluate_animation
from rig_math import axis_angle
from rig_skeleton import neutral_pose, rotate_bone
from rig_skinning import evaluate_deformation
from rig_test_helpers import fixture
from profile_spec import load_profile


class RigBridgeSamplingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)

        # Give the rig three recognizable motions, including opposed directions.
        rest = neutral_pose(self.rig.skeleton)
        right = rotate_bone(self.rig.skeleton, rest, 'b1', axis_angle([0, 0, 1], .8))
        left = rotate_bone(self.rig.skeleton, rest, 'b1', axis_angle([0, 0, 1], -.8))
        self.rig.clips['run-right'] = clip_from_poses(
            self.rig, 'run-right', [0., .5, 1.], [rest, right, rest], loop=True)
        self.rig.clips['run-left'] = clip_from_poses(
            self.rig, 'run-left', [0., .5, 1.], [rest, left, rest], loop=True)
        self.rig.clips['run-right-repeat'] = self.rig.clips['run-right']

        self.profile = load_profile(ROOT / 'profiles/codex-v1.json')
        states = []
        for identifier, durations in (
                ('running', [250, 100, 650]),
                ('running-right', [400, 600, 700]),
                ('running-left', [300, 700, 800])):
            state = deepcopy(next(s for s in self.profile['states'] if s['id'] == 'idle'))
            state.update(id=identifier, frames=len(durations), durations=durations)
            states.append(state)
        self.profile['states'] = states
        self.profile['events'] = {}
        self.profile['export']['static_state'] = 'running'
        self.profile['export'].pop('codex_compatible', None)
        self.profile['layout']['rows'] = len(states)
        self.profile['layout']['height'] = self.profile['layout']['cell_height'] * len(states)
        self.clips = {'running': 'run-right', 'running-right': 'run-right-repeat',
                      'running-left': 'run-left'}
        self.request = {
            'schema_version': 1, 'kind': 'bridge-3d-to-2d-spec',
            'source': {'kind': 'RigAsset', 'sha256': 'a' * 64, 'derived_from_3d': True},
            'profile_sha256': hash_object(self.profile), 'clips': self.clips,
            'camera': {'azimuth_degrees': 0, 'elevation_degrees': 0},
            'margin': 0, 'supersample': 1, 'resampling': 'nearest'}

    def test_samples_match_direct_weighted_evaluation_and_profile_timing(self):
        samples = list(sample_rig_states(self.rig, self.request, self.profile))
        expected_times = [0, 250, 350, 0, 400, 1000, 0, 300, 1000]
        self.assertEqual([s['time_ms'] for s in samples], expected_times)
        self.assertEqual([s['state'] for s in samples],
                         ['running'] * 3 + ['running-right'] * 3 + ['running-left'] * 3)
        for sample in samples:
            with self.subTest(state=sample['state'], index=sample['index']):
                clip = self.rig.clips[sample['clip']]
                direct = evaluate_deformation(
                    self.rig, evaluate_animation(self.rig, clip, sample['time_seconds'], loop=True)['pose'])
                self.assertEqual(set(sample['meshes']), set(direct))
                for mesh_id, value in direct.items():
                    np.testing.assert_allclose(sample['meshes'][mesh_id], value['positions'])
        # The opposite running bindings produce genuinely different weighted positions.
        np.testing.assert_raises(AssertionError, np.testing.assert_allclose,
                                 samples[4]['meshes']['strip'], samples[7]['meshes']['strip'])

    def test_missing_clip_and_profile_mismatch_reject_before_evaluation(self):
        missing = deepcopy(self.request)
        missing['clips']['running-left'] = 'absent'
        mismatch = deepcopy(self.request)
        mismatch['profile_sha256'] = '0' * 64
        with patch('bridge_2d3d_sampling.evaluate_animation') as evaluate:
            for request in (missing, mismatch):
                with self.subTest(request=request['profile_sha256']):
                    with self.assertRaises(ValueError):
                        list(sample_rig_states(self.rig, request, self.profile))
            evaluate.assert_not_called()

    def test_sample_budget_is_enforced_before_evaluation(self):
        with patch('bridge_2d3d_sampling.evaluate_animation') as evaluate:
            with self.assertRaises(ValueError):
                list(sample_rig_states(self.rig, self.request, self.profile, max_samples=2))
            evaluate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
