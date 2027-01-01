"""Dispatcher regressions for installed template selection and replacement."""
from copy import deepcopy
from unittest import mock
import tempfile
import unittest

import numpy as np
from rig_test_helpers import fixture
from rig_errors import RigError, read_json
from rig_models import load_rig, rig_signature
from rig_operations import mutate
from rig_jobs import next_version, save_rig


class RigTemplateMutationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)

    def correction(self, edits, *, rig=None):
        rig = rig or self.rig
        return dict(schema_version=1, kind='hatch-3d-rig-correction',
                    rig_id=rig.manifest['id'], rig_version=rig.manifest['version'],
                    expected_sha256=rig_signature(rig.manifest), author='fixture',
                    reason='Template mutation regression', created_at='2026-12-30T00:00:00Z', edits=edits)

    def test_existing_skeleton_returns_early_and_replacement_reopens_cleared_state(self):
        original = load_rig(self.rig.root)
        before = rig_signature(original.manifest)
        result = mutate(self.rig.root, 'auto', {'template_source': 'installed', 'template': 'robotic'})
        self.assertTrue(result['preserved_existing_rig'])
        preserved = load_rig(self.rig.root)
        self.assertEqual(rig_signature(preserved.manifest), before)
        self.assertEqual(set(preserved.weights), set(original.weights))
        for mesh in original.weights:
            for field in ('indices', 'weights', 'inverse_bind', 'locked'):
                np.testing.assert_array_equal(getattr(preserved.weights[mesh], field),
                                              getattr(original.weights[mesh], field))
            self.assertEqual(preserved.weights[mesh].joints, original.weights[mesh].joints)
        self.assertEqual(preserved.clips, original.clips)

        self.rig.manifest['facial']['eyelids'] = [dict(
            eye='eye.removed', mesh='mesh', morph='lid', up_weight=1., down_weight=1.,
            up_radians=.2, down_radians=.2)]
        save_rig(self.rig, operation='test-stale-eyelid')
        old_version = preserved.skeleton['version']
        result = mutate(self.rig.root, 'auto', {'template_source': 'installed', 'template': 'robotic', 'replace': True})
        replaced = load_rig(self.rig.root)
        self.assertEqual(result['status'], 'succeeded')
        self.assertEqual(replaced.skeleton['version'], next_version(old_version))
        self.assertEqual(replaced.weights, {})
        self.assertEqual(replaced.clips, {})
        self.assertEqual(replaced.manifest['state_mapping'], {})
        self.assertEqual(replaced.manifest['archetype'], 'robotic')
        self.assertEqual(replaced.manifest['facial']['eyelids'], [])
        self.assertEqual(read_json(self.rig.root/'job.json')['status'], result['job_status'])

    def test_landmark_hash_and_invalid_template_edit_rejections_keep_skeleton(self):
        before = deepcopy(load_rig(self.rig.root).skeleton)
        with self.assertRaises(RigError) as caught:
            mutate(self.rig.root, 'auto', {'template_source': 'installed', 'template': 'robotic',
                                           'replace': True,
                                           'landmarks': {'source_sha256': '0' * 64, 'landmarks': {}}})
        self.assertEqual(caught.exception.report['code'], 'RIG_LANDMARK_SOURCE')
        self.assertEqual(load_rig(self.rig.root).skeleton, before)

        invalid_edit = dict(operation='template', target='skeleton',
                            value={'template': 'robotic', 'unexpected': True})
        with self.assertRaises(RigError) as caught:
            mutate(self.rig.root, 'correct', {'template_source': 'installed',
                                              'correction': self.correction([invalid_edit])})
        self.assertEqual(caught.exception.report['code'], 'RIG_TEMPLATE_EDIT')
        self.assertEqual(load_rig(self.rig.root).skeleton, before)

    def test_correction_binding_is_checked_before_installed_template_resolution(self):
        stale = self.correction([dict(operation='template', target='skeleton',
                                      value={'template': 'robotic'})])
        stale['expected_sha256'] = '0' * 64
        before = deepcopy(load_rig(self.rig.root).skeleton)
        with mock.patch('rig_templates.installed_template_paths', side_effect=AssertionError('resolved too early')) as resolver:
            with self.assertRaises(RigError) as caught:
                mutate(self.rig.root, 'correct', {'template_source': 'installed', 'correction': stale})
        self.assertEqual(caught.exception.report['code'], 'RIG_STALE_CORRECTION')
        resolver.assert_not_called()
        self.assertEqual(load_rig(self.rig.root).skeleton, before)


if __name__ == '__main__':
    unittest.main()
