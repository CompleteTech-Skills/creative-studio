"""Native performance and review lifecycle across a rig package relocation."""
from copy import deepcopy
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rig_test_helpers import fixture
from rig_animation import clip_from_poses, evaluate_animation
from rig_errors import RigError, atomic_json, read_json, sha256, timestamp
from rig_jobs import save_rig
from rig_models import load_rig, rig_signature
from rig_package import package_rig, restore_rig
from rig_review import apply_review
from rig_skeleton import neutral_pose, rotate_bone
from rig_skinning import evaluate_deformation
from rig_math import axis_angle
from rig_validation import REVIEW_DIMENSIONS, contact_metrics


class RestoredRigPerformanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.original = fixture(self.root, name='animated-rig')

    def performance(self, rig, clip):
        """Capture native clip, deformation, and contact results at key boundaries."""
        times = (0., .25, .5, .75, 1.)
        samples = []
        for time in times:
            evaluated = evaluate_animation(rig, clip, time)
            deformed = evaluate_deformation(rig, evaluated['pose'])
            samples.append((evaluated, deformed))
        metrics = contact_metrics(rig, clip)
        return times, samples, metrics

    def assert_performance_equal(self, expected, actual):
        expected_times, expected_samples, expected_metrics = expected
        actual_times, actual_samples, actual_metrics = actual
        self.assertEqual(expected_times, actual_times)
        self.assertEqual(len(expected_samples), len(actual_samples))
        for (expected_eval, expected_deformed), (actual_eval, actual_deformed) in zip(
                expected_samples, actual_samples):
            self.assertEqual(expected_eval['time'], actual_eval['time'])
            self.assertEqual(expected_eval['contacts'], actual_eval['contacts'])
            self.assertEqual(expected_eval['constraints_applied'], actual_eval['constraints_applied'])
            self.assertEqual(expected_eval['pose']['bones'], actual_eval['pose']['bones'])
            self.assertEqual(expected_eval['pose']['morphs'], actual_eval['pose']['morphs'])
            self.assertEqual(set(expected_deformed), set(actual_deformed))
            for mesh_id in expected_deformed:
                np.testing.assert_allclose(expected_deformed[mesh_id]['positions'],
                                           actual_deformed[mesh_id]['positions'], rtol=0., atol=0.)
        self.assertEqual(expected_metrics, actual_metrics)

    def test_animation_performance_review_and_history_survive_relocation(self):
        rig = self.original
        clip = deepcopy(rig.clips['bend'])
        clip['contacts'] = [dict(schema_version=1, id='stance', chain='arm', start=0., end=1.,
                                 target=[0., 2., 0.], kind='hand')]
        rig.clips['bend'] = clip
        # Persist the contact-bearing clip through the supported writer first.
        save_rig(rig, operation='author-stance-performance-fixture')
        rig = load_rig(rig.root)
        clip = rig.clips['bend']
        before = self.performance(rig, clip)

        evidence_path = 'validation/synthetic-review-evidence.json'
        times, samples, metrics = before
        atomic_json(rig.root / evidence_path, {
            'kind': 'native-test-evidence',
            'clip': clip['id'],
            'samples': [
                {'time': time, 'pose': evaluated['pose'], 'contacts': evaluated['contacts'],
                 'deformed_vertices': {mesh_id: data['positions'].tolist()
                                       for mesh_id, data in deformed.items()}}
                for time, (evaluated, deformed) in zip(times, samples)],
            'contact_metrics': metrics,
        })
        receipt = dict(
            schema_version=1, kind='hatch-3d-rig-review', rig_id=rig.manifest['id'],
            rig_version=rig.manifest['version'], expected_sha256=rig_signature(rig.manifest),
            author='native lifecycle fixture', reviewer_kind='synthetic-test', created_at=timestamp(),
            fixture=True, evidence=[dict(path=evidence_path, sha256=sha256(rig.root / evidence_path))],
            dimensions={name: dict(verdict='unreviewed', note='Pending visual inspection.')
                        for name in REVIEW_DIMENSIONS})
        self.assertEqual(apply_review(rig, receipt)['status'], 'pending')
        rig = load_rig(rig.root)

        archive = self.root / 'animated-rig.zip'
        package_rig(rig.root, archive)
        restored_root = self.root / 'relocated' / 'rig-copy'
        restored_root.parent.mkdir()
        restore_rig(archive, restored_root)
        # The test's assertion below depends on the archive, not the live source.
        shutil.rmtree(rig.root)
        self.assertFalse(rig.root.exists())

        restored = load_rig(restored_root)
        self.assertEqual(restored.manifest['review']['status'], 'pending')
        self.assert_performance_equal(before, self.performance(restored, restored.clips['bend']))

        original_revision = restored.manifest['revision']
        pose0 = neutral_pose(restored.skeleton)
        pose1 = rotate_bone(restored.skeleton, pose0, 'b1', axis_angle([0., 0., 1.], 1.0))
        pose2 = neutral_pose(restored.skeleton)
        edited = clip_from_poses(restored, 'bend', [0., .5, 1.], [pose0, pose1, pose2],
                                 fps=12, loop=True, contacts=restored.clips['bend']['contacts'])
        restored.clips['bend'] = edited
        save_rig(restored, operation='edit-restored-animation')
        self.assertEqual(restored.manifest['revision'], original_revision + 1)
        self.assertEqual(restored.manifest['review']['status'], 'pending')
        self.assertEqual(restored.manifest['review']['receipts'], [])
        edited_sample = evaluate_animation(restored, restored.clips['bend'], .5)
        self.assertNotEqual(before[1][2][0]['pose']['bones'], edited_sample['pose']['bones'])
        with self.assertRaises(RigError) as stale:
            apply_review(restored, receipt)
        self.assertEqual(stale.exception.report['code'], 'RIG_STALE_REVIEW')

        history = sorted((restored_root / 'rig/revisions').glob('*.json'))
        self.assertTrue(history, 'Saving the edit must retain the prior immutable rig revision.')
        archived_revision = next(path for path in history if path.name.startswith(f'{original_revision:06d}-'))
        revision_manifest = read_json(archived_revision)
        self.assertEqual(revision_manifest['revision'], original_revision)
        self.assertEqual(revision_manifest['review']['status'], 'pending')
        self.assertTrue(revision_manifest['review']['receipts'])
        retained_receipt = restored_root / revision_manifest['review']['receipts'][0]['path']
        self.assertTrue(retained_receipt.is_file())

        reopened_root = self.root / 'archive-reopened'
        restore_rig(archive, reopened_root)
        reopened = load_rig(reopened_root)
        self.assert_performance_equal(before, self.performance(reopened, reopened.clips['bend']))


if __name__ == '__main__':
    unittest.main()
