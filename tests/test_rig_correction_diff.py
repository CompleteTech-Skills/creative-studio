"""Deterministic, bone-level reports for nonpersisting rig corrections."""
from copy import deepcopy
import tempfile
import unittest

from rig_test_helpers import fixture
from rig_corrections import apply_rig_corrections
from rig_errors import RigError, timestamp
from rig_models import rig_signature


class RigCorrectionDiffTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)

    def correction(self, edits, *, signature=None):
        return dict(schema_version=1, kind='hatch-3d-rig-correction',
                    rig_id=self.rig.manifest['id'], rig_version=self.rig.manifest['version'],
                    expected_sha256=signature or rig_signature(self.rig.manifest),
                    author='unit fixture', reason='Bone diff regression',
                    created_at=timestamp(), edits=edits)

    def preview(self, edits):
        return apply_rig_corrections(self.rig, self.correction(edits), persist=False)

    def test_role_edit_reports_only_the_changed_bone_and_preserves_skin_and_source(self):
        original_manifest = deepcopy(self.rig.manifest)
        source_path = self.rig.root / self.rig.manifest['source']['path']
        original_source = source_path.read_bytes()
        original_signature = rig_signature(self.rig.manifest)
        before_role = next(bone['role'] for bone in self.rig.skeleton['bones'] if bone['id'] == 'b1')
        result, report = self.preview([
            dict(operation='bone-update', target='b1', value={'role': 'extra'})])

        self.assertEqual(report['rig_sha256'], rig_signature(result.manifest))
        self.assertTrue(report['source_preserved'])
        self.assertEqual(report['invalidated'], ['animations', 'state_mapping', 'review', 'validation'])
        self.assertTrue(result.weights)
        self.assertEqual(self.rig.manifest, original_manifest)
        self.assertEqual(source_path.read_bytes(), original_source)
        diff = report['skeleton_diff']
        self.assertEqual(diff['original_rig_sha256'], original_signature)
        self.assertEqual(diff['added'], [])
        self.assertEqual(diff['removed'], [])
        self.assertEqual([entry['id'] for entry in diff['changed']], ['b1'])
        self.assertEqual(diff['changed'][0]['fields'], {'role': {'before': before_role, 'after': 'extra'}})

    def test_changed_bones_are_sorted_independently_of_edit_order(self):
        _, report = self.preview([
            dict(operation='bone-update', target='b2', value={'role': 'hand'}),
            dict(operation='bone-update', target='b1', value={'role': 'forearm'})])
        self.assertEqual([entry['id'] for entry in report['skeleton_diff']['changed']], ['b1', 'b2'])
        self.assertEqual([entry['fields']['role']['after'] for entry in report['skeleton_diff']['changed']],
                         ['forearm', 'hand'])

    def test_parent_change_reports_resulting_local_rest_change_and_structural_invalidation(self):
        # This fixture's two-bone IK controller requires a direct chain. Remove
        # that unrelated declaration so the parent change exercises rest-frame
        # comparison rather than controller admission.
        self.rig.manifest['controllers']['ik'] = []
        before = {bone['id']: deepcopy(bone) for bone in self.rig.skeleton['bones']}
        result, report = self.preview([
            dict(operation='bone-update', target='b2', value={'parent': 'b0'})])
        self.assertEqual(report['invalidated'], ['skins', 'animations', 'state_mapping', 'review', 'validation'])
        self.assertFalse(result.weights)
        diff = report['skeleton_diff']
        self.assertEqual([entry['id'] for entry in diff['changed']], ['b2'])
        fields = diff['changed'][0]['fields']
        self.assertEqual(fields['parent'], {'before': 'b1', 'after': 'b0'})
        self.assertEqual(fields['rest'], {'before': before['b2']['rest'], 'after': result.skeleton['bones'][2]['rest']})

    def test_explicit_rename_is_reported_without_position_based_identity_guessing(self):
        result, report = self.preview([
            dict(operation='bone-update', target='b1', value={'id': 'elbow'})])
        diff = report['skeleton_diff']
        self.assertEqual(diff['added'], [])
        self.assertEqual(diff['removed'], [])
        self.assertEqual(diff['renamed'], [{'before': 'b1', 'after': 'elbow'}])
        self.assertEqual(diff['changed'], [{'id': 'b2', 'fields': {
            'parent': {'before': 'b1', 'after': 'elbow'}}}])

    def test_added_and_removed_ids_have_stable_order_and_untouched_bones_are_omitted(self):
        result, report = self.preview([
            dict(operation='bone-remove', target='b2', value=None),
            dict(operation='bone-add', target='z-new', value=dict(
                role='extra', parent='b0', head=[2, 0, 0], tail=[3, 0, 0], deform=False)),
            dict(operation='bone-add', target='a-new', value=dict(
                role='extra', parent='b0', head=[3, 0, 0], tail=[4, 0, 0], deform=False))])
        self.assertEqual(report['skeleton_diff']['added'], ['a-new', 'z-new'])
        self.assertEqual(report['skeleton_diff']['removed'], ['b2'])
        self.assertEqual(report['skeleton_diff']['changed'], [])
        self.assertEqual(result.skeleton['bones'][0]['id'], 'b0')

    def test_stale_signature_is_rejected(self):
        with self.assertRaises(RigError) as caught:
            apply_rig_corrections(self.rig, self.correction([
                dict(operation='bone-update', target='b1', value={'role': 'extra'})],
                signature='f' * 64), persist=False)
        self.assertEqual(caught.exception.report['code'], 'RIG_STALE_CORRECTION')


if __name__ == '__main__':
    unittest.main()
