"""Deterministic preflight previews for targeted Director shot edits."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest

import director_shot_revision as revision

ROOT = Path(__file__).resolve().parents[1]


def ref(identifier, kind, payload):
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
    return {'artifact_id': identifier, 'kind': kind, 'schema_version': 1,
            'semantic_version': '1.0.0', 'path': identifier + '.json',
            'sha256': hashlib.sha256(raw).hexdigest(), 'byte_size': len(raw),
            'media_type': 'application/json', 'provenance_ref': None,
            'fixture': True, 'dependencies': []}


class DirectorShotRevisionTests(unittest.TestCase):
    def setUp(self):
        source = json.loads((ROOT / 'examples/director-contracts/contracts.json').read_text())
        self.plan = deepcopy(next(item for item in source if item.get('kind') == 'director-shot-plan'))
        self.plan['duration_frames'] = 30
        first = deepcopy(self.plan['shots'][0])
        first.update(id='s1', start_frame=0, end_frame=10, duration_frames=10)
        second = deepcopy(first)
        second.update(id='s2', start_frame=8, end_frame=20, duration_frames=12,
                      transition={'kind': 'dissolve', 'overlap_frames': 2})
        third = deepcopy(first)
        third.update(id='s3', start_frame=20, end_frame=30, duration_frames=10,
                     transition={'kind': 'cut', 'overlap_frames': 0})
        self.old_camera = ref('camera-old', 'camera3d-camera', {'focal_length': 50})
        self.new_camera = ref('camera-new', 'camera3d-camera', {'focal_length': 35})
        self.lighting = ref('light', 'lookdev-lighting', {'intensity': 1})
        self.other = ref('other', 'director-story-plan', {'kind': 'director-story-plan'})
        for shot in (first, second, third):
            shot['camera'] = deepcopy(self.old_camera)
            shot['lighting'] = deepcopy(self.lighting)
            shot['review'] = 'approved'
        self.plan['shots'] = [first, second, third]
        self.plan_ref = ref(self.plan['id'], 'director-shot-plan', self.plan)
        self.payloads = {
            self.plan_ref['artifact_id']: self.plan,
            self.old_camera['artifact_id']: {'kind': 'camera3d-camera', 'focal_length': 50},
            self.new_camera['artifact_id']: {'kind': 'camera3d-camera', 'focal_length': 35},
            self.lighting['artifact_id']: {'kind': 'lookdev-lighting', 'intensity': 1},
            self.other['artifact_id']: {'kind': 'director-story-plan'},
        }

    def reader(self, artifact):
        return self.payloads[artifact['artifact_id']]

    def preview(self, **changes):
        args = dict(plan=self.plan_ref, expected_plan_hash=self.plan_ref['sha256'],
                    shot_id='s2', replacement=self.new_camera,
                    constraints=(), artifact_reader=self.reader)
        args.update(changes)
        return revision.preview_revision(**args)

    def test_changes_only_target_shot_preserves_shared_refs_and_stales_review(self):
        before = deepcopy(self.plan)
        result = self.preview()
        candidate = result['candidate']
        self.assertEqual(self.plan, before)
        self.assertEqual(candidate['shots'][0]['camera'], self.old_camera)
        self.assertEqual(candidate['shots'][1]['camera'], self.new_camera)
        self.assertEqual(candidate['shots'][2]['camera'], self.old_camera)
        self.assertEqual([shot['actors'] for shot in candidate['shots']],
                         [shot['actors'] for shot in self.plan['shots']])
        self.assertEqual(candidate['shots'][1]['review'], 'stale')
        self.assertEqual(result['comparison']['shot_id'], 's2')
        self.assertEqual(result['affected_intervals'], [
            {'start_frame': 8, 'end_frame': 10}, {'start_frame': 8, 'end_frame': 20}])

    def test_unchanged_reference_is_deterministic_and_preserves_review(self):
        result = self.preview(replacement=self.old_camera)
        self.assertEqual(result['candidate'], self.plan)
        self.assertEqual(result['comparison']['before'], result['comparison']['after'])
        self.assertEqual(result['affected_intervals'], [])

    def test_lighting_change_on_shot_after_cut_keeps_neighbors_unchanged(self):
        new_light = ref('light-new', 'lookdev-lighting', {'intensity': 2})
        self.payloads[new_light['artifact_id']] = {'kind': 'lookdev-lighting', 'intensity': 2}
        result = self.preview(shot_id='s3', replacement=new_light)
        shots = result['candidate']['shots']
        self.assertEqual(shots[0]['lighting'], self.lighting)
        self.assertEqual(shots[1]['lighting'], self.lighting)
        self.assertEqual(shots[2]['lighting'], new_light)
        self.assertEqual(result['affected_intervals'], [{'start_frame': 20, 'end_frame': 30}])

    def test_stale_hash_wrong_kind_protected_edit_and_unresolved_constraint_fail_without_mutation(self):
        before = deepcopy(self.plan)
        cases = [
            {'expected_plan_hash': '0' * 64},
            {'replacement': self.other},
            {'constraints': {'camera': 'protected'}},
            {'constraints': {'camera': {'unresolved': True}}},
        ]
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(Exception):
                self.preview(**changes)
            self.assertEqual(self.plan, before)

    def test_reader_verifies_both_old_and_replacement_references(self):
        seen = []
        def recording_reader(artifact):
            seen.append(artifact['artifact_id'])
            return self.reader(artifact)
        self.preview(artifact_reader=recording_reader)
        self.assertIn(self.old_camera['artifact_id'], seen)
        self.assertIn(self.new_camera['artifact_id'], seen)


if __name__ == '__main__':
    unittest.main()
