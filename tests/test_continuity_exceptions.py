"""Applicability checks preserve the finding and require retained authority."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuity_contracts import canonical_bytes, validate_document
from continuity_exceptions import evaluate_exception
from continuity_test_helpers import sample


def rational(numerator, denominator=1):
    return {'numerator': numerator, 'denominator': denominator}


def scoped(start=(0, 1), end=(2, 1), *, branch='branch-a'):
    return {'project_id': 'project-a', 'world_id': 'world-a',
            'timeline_id': 'timeline-a', 'branch_id': branch,
            'entity_ids': ['entity-a'], 'shot_ids': ['shot-a'],
            'start': rational(*start), 'end': rational(*end)}


class ContinuityExceptionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.rule = sample('rule')
        self.rule.update(rule_id='rule-a', semantic_version='1.2.0', scope=scoped(), aspect='pose')
        self.rule_ref = self._retain('rule.json', self.rule, kind='rule', identity='rule-a')
        self.rule_ref['version'] = self.rule['semantic_version']
        self.issue = sample('issue')
        self.issue.update(issue_id='finding-a', rule=deepcopy(self.rule_ref), severity='warning',
                          query=self._query(), message='Pose differs from the continuity rule.')
        self.issue = validate_document(self.issue, 'issue')
        self.exception = sample('exception')
        self.exception.update(exception_id='exception-a', rule=deepcopy(self.rule_ref),
                              scope=scoped(), reason='Approved temporary pose variation.',
                              authorized_by='named person', expires_at=None)
        self.evidence_ref = self._retain('evidence.json', {'evidence': 'recorded'}, kind='evidence', identity='evidence-a')
        self.authorization_ref = self._retain('authorization.json', {'authorization': 'retained'}, kind='evidence', identity='auth-a')
        self.exception['evidence'] = [self.evidence_ref]
        self.exception['authorization'] = self.authorization_ref
        self.exception = validate_document(self.exception, 'exception')

    def tearDown(self):
        self.temp.cleanup()

    def _retain(self, name, value, *, kind, identity):
        data = canonical_bytes(value)
        (self.root / name).write_bytes(data)
        return {'id': identity, 'version': '1.0.0', 'path': name,
                'sha256': hashlib.sha256(data).hexdigest(), 'kind': kind}

    def _query(self, *, branch='branch-a', time=(1, 2)):
        query = sample('query')
        query.update(world_id='world-a', timeline_id='timeline-a', branch_id=branch,
                     story_time=rational(*time), presentation_time=rational(*time), boundary='after')
        return query

    def evaluate(self, *, query=None, evaluated_at='2026-10-24T00:00:00Z', exception=None,
                 rule=None, trusted=None):
        return evaluate_exception(
            self.issue, self.rule if rule is None else rule,
            self.exception if exception is None else exception,
            project_id='project-a', shot_id='shot-a', entity_id='entity-a',
            query=self._query() if query is None else query,
            evaluated_at=evaluated_at,
            trusted_authorizations=[self.authorization_ref] if trusted is None else trusted,
            evidence_root=self.root,
        )

    def test_fractional_half_open_scope_and_original_finding(self):
        inside = self.evaluate(query=self._query(time=(3, 2)))
        self.assertTrue(inside['applicable'], inside)
        self.assertEqual(inside['finding'], self.issue)
        at_end = self.evaluate(query=self._query(time=(2, 1)))
        self.assertFalse(at_end['applicable'])
        self.assertTrue(at_end['reasons'])
        self.assertEqual(at_end['finding'], self.issue)

    def test_expiry_equality_is_expired(self):
        exception = deepcopy(self.exception)
        exception['expires_at'] = '2026-10-24T00:00:00Z'
        exception = validate_document(exception, 'exception')
        result = self.evaluate(exception=exception)
        self.assertFalse(result['applicable'])
        self.assertTrue(any('expir' in reason.lower() for reason in result['reasons']))

    def test_different_branch_is_inapplicable(self):
        result = self.evaluate(query=self._query(branch='branch-b'))
        self.assertFalse(result['applicable'])
        self.assertTrue(any('branch' in reason.lower() for reason in result['reasons']))

    def test_stale_rule_bytes_are_reported_and_finding_is_retained(self):
        (self.root / 'rule.json').write_bytes(b'{"stale":true}')
        result = self.evaluate()
        self.assertFalse(result['applicable'])
        self.assertTrue(result['reasons'])
        self.assertEqual(result['finding'], self.issue)

    def test_overlapping_scopes_must_each_cover_the_query(self):
        exception = deepcopy(self.exception)
        exception['scope'] = scoped(start=(1, 3), end=(3, 2))
        exception = validate_document(exception, 'exception')
        self.assertTrue(self.evaluate(exception=exception)['applicable'])
        exception['scope'] = scoped(start=(3, 4), end=(3, 2))
        exception = validate_document(exception, 'exception')
        result = self.evaluate(exception=exception)
        self.assertFalse(result['applicable'])
        self.assertTrue(result['reasons'])

    def test_missing_trusted_authorization_is_unverified(self):
        result = self.evaluate(trusted=[])
        self.assertFalse(result['applicable'])
        self.assertTrue(any('authoriz' in reason.lower() for reason in result['reasons']))
        self.assertEqual(result['finding'], self.issue)


if __name__ == '__main__':
    unittest.main()
