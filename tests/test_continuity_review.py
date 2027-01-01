"""Continuity review status reads native temporary receipts without adding a store."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from production_contracts import file_sha
from production_fixture import build_fixture_project
import production_workflow as workflow
import continuity_review


class ContinuityReviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='continuity-review-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        build_fixture_project(self.root)
        (self.root / 'art/independent-check.bin').write_bytes(b'independent inspected check')
        (self.root / 'evidence').mkdir()
        Image.new('RGBA', (12, 12), (10, 20, 30, 255)).save(self.root / 'evidence/continuity-visual.png')
        self.target = {'kind': 'shot', 'scene_id': 'first-scene', 'shot_id': 'exchange'}
        self.scope = {
            'project_id': 'fixture-project', 'world_id': 'world', 'timeline_id': 'timeline',
            'branch_id': 'main', 'entity_ids': ['a'], 'shot_ids': ['exchange'],
            'start': {'numerator': 0, 'denominator': 1},
            'end': {'numerator': 1, 'denominator': 1},
        }
        self.subject = self.ref('art/a-body.png', 'asset')

    def ref(self, path, kind='evidence', version='1.0.0'):
        safe_id = 'ref-' + path.replace('/', '-').replace('.', '-')
        return {'id': safe_id, 'version': version, 'path': path,
                'sha256': file_sha(self.root / path), 'kind': kind}

    def receipt(self, verdicts, reviewer='assistant', evidence_paths=None):
        evidence_paths = evidence_paths or {name: 'art/a-body.png' for name in verdicts}
        receipt = workflow.review_template(self.root, self.target, list(verdicts))
        receipt['reviewer'] = {'kind': reviewer, 'id': 'reviewer-1', 'name': 'Temporary reviewer'}
        for name, verdict in verdicts.items():
            path = evidence_paths[name]
            receipt['dimensions'][name].update(verdict=verdict, notes='Temporary exact evidence review.',
                evidence=[{'path': path, 'sha256': file_sha(self.root / path),
                           'method': 'visual_inspection', 'note': 'Inspected temporary evidence.'}])
        workflow.record_review(self.root, receipt)
        return receipt

    def request(self, names, evidence_paths=None):
        evidence_paths = evidence_paths or {name: 'art/a-body.png' for name in names}
        return {name: {'dependencies': [self.ref('art/a-body.png', 'asset')],
                       'inspected': [self.ref(evidence_paths[name])]} for name in names}

    def test_changed_visual_evidence_only_stales_its_dimension(self):
        self.receipt({'identity_construction': 'pass', 'camera_composition': 'pass'},
                     evidence_paths={'identity_construction': 'evidence/continuity-visual.png',
                                     'camera_composition': 'art/independent-check.bin'})
        requested = self.request(['identity_construction', 'camera_composition'], {
            'identity_construction': 'evidence/continuity-visual.png',
            'camera_composition': 'art/independent-check.bin'})
        Image.new('RGBA', (12, 12), (255, 17, 23, 255)).save(
            self.root / 'evidence/continuity-visual.png')
        report = continuity_review.evaluate(self.root, self.target, self.scope, self.subject, requested)
        self.assertEqual(report['dimensions']['identity_construction']['status'], 'stale')
        self.assertEqual(report['dimensions']['camera_composition']['status'], 'pass')

    def test_missing_inspected_evidence_is_reported_separately(self):
        self.receipt({'identity_construction': 'pass'})
        requested = self.request(['identity_construction'])
        requested['identity_construction']['inspected'][0].update(
            path='art/missing.png', sha256='0' * 64, id='missing-evidence')
        report = continuity_review.evaluate(self.root, self.target, self.scope, self.subject, requested)
        self.assertTrue(report['dimensions']['identity_construction']['missing_evidence'])
        self.assertFalse(report['dimensions']['identity_construction']['changed_evidence'])

    def test_caller_reviewer_labels_cannot_change_native_reviewer_kind(self):
        self.receipt({'identity_construction': 'pass'}, reviewer='synthetic')
        report = continuity_review.evaluate(self.root, self.target, self.scope, self.subject,
                                            self.request(['identity_construction']))
        self.assertEqual(report['dimensions']['identity_construction']['reviewer_kind'], 'synthetic')
        self.assertFalse(report['dimensions']['identity_construction']['human_review'])

    def test_newer_failed_native_decision_supersedes_older_pass(self):
        self.receipt({'identity_construction': 'pass'})
        self.receipt({'identity_construction': 'fail'})
        report = continuity_review.evaluate(self.root, self.target, self.scope, self.subject,
                                            self.request(['identity_construction']))
        self.assertEqual(report['dimensions']['identity_construction']['status'], 'fail')
        self.assertEqual(report['dimensions']['identity_construction']['superseded_count'], 1)
        self.assertEqual(report['dimensions']['identity_construction']['superseded_evidence'][0]['path'],
                         'art/a-body.png')

    def test_scope_must_match_native_project_and_target(self):
        bad_scope = dict(self.scope, project_id='another-project')
        with self.assertRaises(ValueError):
            continuity_review.evaluate(self.root, self.target, bad_scope, self.subject,
                                       self.request(['identity_construction']))


if __name__ == '__main__':
    unittest.main()
