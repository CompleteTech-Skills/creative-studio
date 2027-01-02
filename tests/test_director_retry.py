"""Offline retry decisions over explicit observations and real budget snapshots."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

import director_budget
import director_retry
from director_budget import BudgetLedger, METRICS


def quantities(value=0):
    result = {key: value for key in METRICS}
    result['amount'] = 0
    return result


class DirectorRetryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name) / 'ledger'
        self.ledger = BudgetLedger.create(root, quantities(100),
                                          provider_limits={'local': quantities(100)}, currency='USD')
        rate_source = Path(self.temp.name) / 'rate-policy.json'
        rate_source.write_text('{"policy":"synthetic test rate"}', encoding='utf-8')
        self.rate_proof = self.ledger.retain_evidence(rate_source)
        revision = self.ledger.snapshot()['sha256']
        self.reservation = self.ledger.reserve(operation_id='operation-a', provider='local',
            estimate=quantities(10), retry_allowance=3, expected_revision=revision,
            idempotency_key='reserve-a', evidence=[self.rate_proof])
        revision = self.ledger.snapshot()['sha256']
        observed_usage = quantities(0)
        observed_usage['provider_calls'] = 1
        self.ledger.settle(self.reservation['reservation_id'], usage=observed_usage, outcome='retry',
            expected_revision=revision, idempotency_key='attempt-1-settlement', evidence=[self.rate_proof])
        self.now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.deadline = self.now + timedelta(hours=1)
        self.policy = {'max_retries': 3, 'base_delay_seconds': 10,
                       'max_delay_seconds': 60, 'multiplier': 2}
        self.metadata = dict(schema_version=2,
            estimated_usage=self.usage('estimated'), actual_usage=self.usage('unavailable'),
            retry_classification='retryable', idempotency_key='node-a',
            execution_status='failed', checkpoint_refs=[], output_artifacts=[],
            validation_results=[], provenance=[], failure_reason='temporary provider error',
            native_job_ref=None)
        self.native_job = dict(artifact_id='job-a', kind='native-job', schema_version=1,
            semantic_version='1.0.0', path='jobs/job-a.json', sha256='0' * 64,
            byte_size=0, media_type='application/json', provenance_ref=None, fixture=True,
            dependencies=[])
        self.history = [dict(attempt_id='attempt-1', outcome='retryable_failure',
                             observed_at=(self.now - timedelta(seconds=10)).isoformat())]

    @staticmethod
    def usage(classification):
        return dict(classification=classification,
            **{key: dict(value=None, explanation='Not measured in this test.') for key in
               ('provider_calls', 'input_tokens', 'output_tokens', 'cpu_seconds',
                'gpu_seconds', 'storage_bytes', 'amount')},
            currency=None, measurement_source='director-retry-test')

    def decide(self, **changes):
        args = dict(metadata=self.metadata, attempt_history=self.history,
            operation_id='operation-a', ledger_snapshot=self.ledger.snapshot(),
            now=self.now, deadline=self.deadline, policy=self.policy)
        args.update(changes)
        return director_retry.decide_retry(**args)

    def test_capped_backoff_and_deadline_boundary_use_injected_clock(self):
        result = self.decide()
        self.assertEqual(result['decision'], 'eligible')
        self.assertEqual(result['retries_used'], 1)
        # The first retry waits the base delay from the final observation.
        self.assertEqual(result['earliest_eligible_at'], self.now.isoformat())
        before = self.decide(now=self.now - timedelta(microseconds=1))
        self.assertEqual(before['decision'], 'blocked')
        self.assertEqual(before['reason'], 'backoff_not_elapsed')

    def test_retry_after_delay_is_never_shortened_to_deadline(self):
        short_deadline = self.now + timedelta(seconds=20)
        result = self.decide(retry_after='120', deadline=short_deadline)
        self.assertEqual(result['decision'], 'blocked')
        self.assertEqual(result['reason'], 'deadline_before_eligible')
        self.assertEqual(result['earliest_eligible_at'],
                         (self.now + timedelta(seconds=120)).isoformat())

    def test_retry_after_http_date_and_malformed_values(self):
        date = (self.now + timedelta(seconds=30)).strftime('%a, %d %b %Y %H:%M:%S GMT')
        result = self.decide(retry_after=date)
        self.assertEqual(result['earliest_eligible_at'], (self.now + timedelta(seconds=30)).isoformat())
        for value in ('tomorrow', '-1', '1, 2', ''):
            with self.subTest(value=value):
                blocked = self.decide(retry_after=value)
                self.assertEqual(blocked['decision'], 'blocked')
                self.assertEqual(blocked['reason'], 'invalid_retry_after')

    def test_exhausted_retries_and_duplicate_observation_ids_block(self):
        exhausted = [dict(attempt_id=f'a{i}', outcome='retryable_failure',
                          observed_at=(self.now - timedelta(minutes=i + 1)).isoformat())
                     for i in range(3)]
        result = self.decide(attempt_history=exhausted)
        self.assertEqual((result['decision'], result['reason']), ('blocked', 'retry_limit_exhausted'))
        duplicate = [self.history[0], deepcopy(self.history[0])]
        result = self.decide(attempt_history=duplicate)
        self.assertEqual((result['decision'], result['reason']), ('blocked', 'duplicate_observation'))

    def test_live_external_ambiguous_cancelled_and_permanent_states_block(self):
        for status, classification, reason in (
            ('running', 'retryable', 'live_owner'),
            ('awaiting_external_result', 'retryable', 'awaiting_external_result'),
            ('failed', 'unclassified', 'unclassified_failure'),
            ('failed', 'permanent', 'permanent_failure'),
            ('canceled', 'retryable', 'canceled'),
        ):
            with self.subTest(status=status, classification=classification):
                metadata = deepcopy(self.metadata)
                metadata['execution_status'] = status
                metadata['retry_classification'] = classification
                if status in ('running', 'awaiting_external_result'):
                    metadata['native_job_ref'] = deepcopy(self.native_job)
                result = self.decide(metadata=metadata)
                self.assertEqual((result['decision'], result['reason']), ('blocked', reason))

    def test_uncertain_settlement_blocks_and_input_snapshots_remain_unchanged(self):
        before = self.ledger.snapshot()
        frozen_before = deepcopy(before)
        evidence_source = Path(self.temp.name) / 'uncertain.json'
        evidence_source.write_text('{"event":"uncertain"}', encoding='utf-8')
        proof = self.ledger.retain_evidence(evidence_source)
        self.ledger.settle(self.reservation['reservation_id'], usage=quantities(1), outcome='uncertain',
            expected_revision=before['sha256'], idempotency_key='uncertain-1', evidence=[proof])
        snapshot = self.ledger.snapshot()
        result = self.decide(ledger_snapshot=snapshot)
        self.assertEqual((result['decision'], result['reason']), ('blocked', 'uncertain_expenditure'))
        self.assertEqual(before, frozen_before)
        self.assertEqual(self.metadata['execution_status'], 'failed')
        revision = self.ledger.snapshot()['sha256']
        self.ledger.settle(self.reservation['reservation_id'], usage=quantities(0), outcome='retry',
            expected_revision=revision, idempotency_key='uncertain-resolution', evidence=[proof])
        resolved = self.decide(ledger_snapshot=self.ledger.snapshot())
        self.assertEqual((resolved['decision'], resolved['reason']), ('eligible', 'retry_eligible'))

    def test_reservation_matching_and_remaining_allowance_are_required(self):
        result = self.decide(operation_id='different-operation')
        self.assertEqual((result['decision'], result['reason']), ('blocked', 'reservation_missing'))
        no_reservation = self.ledger.snapshot()
        no_reservation['state']['reservations'].clear()
        result = self.decide(ledger_snapshot=no_reservation)
        self.assertEqual((result['decision'], result['reason']), ('blocked', 'reservation_missing'))
        low_allowance = self.ledger.snapshot()
        low_allowance['state']['reservations'][self.reservation['reservation_id']]['held']['provider_calls'] = '0'
        result = self.decide(ledger_snapshot=low_allowance)
        self.assertEqual((result['decision'], result['reason']),
                         ('blocked', 'insufficient_remaining_allowance'))

    def test_exponential_backoff_is_capped(self):
        history = [dict(attempt_id=f'a{i}', outcome='retryable_failure',
                        observed_at=(self.now - timedelta(seconds=20)).isoformat())
                   for i in range(2)]
        policy = {'max_retries': 3, 'base_delay_seconds': 40,
                  'max_delay_seconds': 60, 'multiplier': 2}
        result = self.decide(attempt_history=history, policy=policy,
                             now=self.now + timedelta(seconds=40))
        self.assertEqual(result['decision'], 'eligible')
        self.assertEqual(result['earliest_eligible_at'],
                         (self.now + timedelta(seconds=40)).isoformat())


if __name__ == '__main__':
    unittest.main()
