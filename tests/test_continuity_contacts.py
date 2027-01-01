"""Numerical regressions for planted contact continuity across clip cuts."""
from copy import deepcopy
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuity_contacts import compare_contact_boundaries
from rig_math import transform_points
from rig_skeleton import evaluate_fk, neutral_pose
from rig_test_helpers import fixture


def translated(x, y=0., z=0.):
    matrix = np.eye(4)
    matrix[:3, 3] = [x, y, z]
    return matrix


class ContinuityContactsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)
        self.pose = neutral_pose(self.rig.skeleton)
        world = evaluate_fk(self.rig.skeleton, self.pose)
        self.target = world['b2'][:3, 3].tolist()

    def clip(self, name, *, target=None, start=0., end=1.):
        clip = deepcopy(self.rig.clips['neutral'])
        clip['id'] = name
        clip['contacts'] = [dict(schema_version=1, id=name + '-plant', chain='arm',
                                 start=start, end=end,
                                 target=list(self.target if target is None else target),
                                 kind='foot')]
        return clip

    def measure(self, a, b, *, sample_a=1., sample_b=0., pairs=None,
                world_a=None, world_b=None):
        return compare_contact_boundaries(
            self.rig, a, sample_a, b, sample_b,
            pairs if pairs is not None else {'left-foot': ('arm', 'arm')},
            world_a=world_a, world_b=world_b)

    @staticmethod
    def record(result):
        return result['contacts'][0]

    def test_stable_planted_foot_has_separate_zero_drift_and_target_error(self):
        a, b = self.clip('outgoing'), self.clip('incoming')
        record = self.record(self.measure(a, b))
        self.assertEqual(record['status'], 'measured')
        self.assertEqual(record['clips'], ['outgoing', 'incoming'])
        self.assertEqual(record['samples'], [1., 0.])
        self.assertEqual(record['chain_ids'], ['arm', 'arm'])
        self.assertEqual(record['contact_ids'], ['outgoing-plant', 'incoming-plant'])
        self.assertAlmostEqual(record['displacement_m'], 0., places=7)
        self.assertAlmostEqual(record['target_error_a_m'], 0., places=7)
        self.assertAlmostEqual(record['target_error_b_m'], 0., places=7)

    def test_world_mapping_removes_translated_scene_origins(self):
        wa, wb = np.eye(4), translated(-.25)
        shifted_origin_target = np.asarray(self.target) + [.25, 0., 0.]
        a = self.clip('outgoing')
        b = self.clip('incoming', target=shifted_origin_target)
        root = self.rig.skeleton['root']
        b['tracks'].append(dict(schema_version=1, target=root, path='translation',
                                times=[0., 1.], values=[[.25, 0., 0.], [.25, 0., 0.]],
                                interpolation='LINEAR'))
        record = self.record(self.measure(a, b, world_a=wa, world_b=wb))
        self.assertEqual(record['status'], 'measured')
        self.assertAlmostEqual(record['displacement_m'], 0., places=7)
        expected = transform_points(wa, np.asarray([self.target]))[0]
        np.testing.assert_allclose(record['target_a_world'], expected, atol=1e-7)

    def test_shifted_contact_target_is_not_reported_as_cut_drift(self):
        shifted = np.asarray(self.target) + [0., -.01, 0.]
        a, b = self.clip('outgoing'), self.clip('incoming', target=shifted)
        record = self.record(self.measure(a, b))
        self.assertEqual(record['status'], 'measured')
        self.assertGreater(record['displacement_m'], .005)
        self.assertAlmostEqual(record['target_error_a_m'], 0., places=6)
        self.assertAlmostEqual(record['target_error_b_m'], 0., places=6)

    def test_unreachable_target_has_failed_status_not_zero_measurement(self):
        far = np.asarray(self.target) + [8., 0., 0.]
        a, b = self.clip('outgoing'), self.clip('incoming', target=far)
        record = self.record(self.measure(a, b))
        self.assertIn(record['status'], ('failed', 'unreachable'))
        self.assertFalse(record['measured'])
        self.assertIsNone(record['displacement_m'])
        self.assertIsNotNone(record['reason'])

    def test_target_error_uses_final_fk_after_later_chain_runs(self):
        later = deepcopy(self.rig.manifest['controllers']['ik'][0])
        later['id'] = 'later-arm'
        self.rig.manifest['controllers']['ik'].append(later)
        a = self.clip('outgoing')
        b = self.clip('incoming')
        for clip in (a, b):
            clip['contacts'].append(dict(
                schema_version=1, id=clip['id'] + '-later', chain='later-arm',
                start=0., end=1., target=(np.asarray(self.target) + [.01, 0., 0.]).tolist(),
                kind='foot'))
        record = self.record(self.measure(a, b))
        self.assertEqual(record['status'], 'measured')
        self.assertGreater(record['target_error_a_m'], .005)
        self.assertGreater(record['target_error_b_m'], .005)

    def test_contact_release_at_interior_endpoint_is_inactive(self):
        a = self.clip('release', end=.5)
        b = self.clip('plant')
        record = self.record(self.measure(a, b, sample_a=.5, sample_b=.5))
        self.assertIn(record['status'], ('inactive', 'not-active'))
        self.assertIsNone(record['displacement_m'])

    def test_missing_correspondence_is_explicit_and_not_zero_drift(self):
        result = self.measure(self.clip('outgoing'), self.clip('incoming'),
                              pairs={'missing-foot': ('absent', 'arm')})
        record = self.record(result)
        self.assertIn(record['status'], ('missing', 'missing-chain'))
        self.assertIsNone(record['displacement_m'])


if __name__ == '__main__':
    unittest.main()
