"""Read-only retry eligibility decisions for observed Director executions."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
import math
import re

import director_contracts
from director_budget import METRICS


def _time(value, label):
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(label + ' must include a timezone')
        return value.astimezone(timezone.utc)
    return director_contracts.parse_rfc3339(value).astimezone(timezone.utc)


def _iso(value):
    return value.isoformat()


def _blocked(reason, retries_used=0, earliest=None):
    return {'decision': 'blocked', 'reason': reason,
            'earliest_eligible_at': _iso(earliest) if earliest is not None else None,
            'retries_used': retries_used}


def _retry_after(value, now):
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError('invalid Retry-After')
    if re.fullmatch(r'[0-9]+', value):
        seconds = float(value)
        if not math.isfinite(seconds) or seconds > 315360000:
            raise ValueError('invalid Retry-After')
        return now + timedelta(seconds=seconds)
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError('invalid Retry-After') from None
    if parsed is None or parsed.tzinfo is None:
        raise ValueError('invalid Retry-After')
    return max(now, parsed.astimezone(timezone.utc))


def _reservation(snapshot, operation_id):
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get('state'), dict):
        return None, None
    state = snapshot['state']
    rows = state.get('reservations', {})
    if not isinstance(rows, dict):
        return None, None
    matches = [(key, row) for key, row in rows.items()
               if isinstance(row, dict) and row.get('operation_id') == operation_id]
    if not matches:
        return None, None
    if len(matches) != 1:
        return False, None
    key, row = matches[0]
    configured = [event.get('payload', {}) for event in state.get('events', [])
                  if isinstance(event, dict) and event.get('action') == 'reserve'
                  and isinstance(event.get('payload'), dict)
                  and event['payload'].get('operation_id') == operation_id]
    if len(configured) != 1 or configured[0].get('reservation_id', key) not in (key, row.get('id')):
        # The reservation id lives in the receipt; bind the event through its receipt.
        configured = [event.get('payload', {}) for event in state.get('events', [])
                      if isinstance(event, dict) and event.get('action') == 'reserve'
                      and isinstance(event.get('receipt'), dict)
                      and event['receipt'].get('reservation_id') in (key, row.get('id'))]
    if len(configured) != 1:
        return False, None
    return row, configured[0]


def decide_retry(metadata, attempt_history, *, operation_id, ledger_snapshot,
                 now, deadline, policy, retry_after=None):
    """Return a read-only retry decision for one explicit failed attempt."""
    director_contracts.validate_execution_metadata(metadata)
    current, due = _time(now, 'now'), _time(deadline, 'deadline')
    if due < current:
        return _blocked('deadline_expired')
    if not isinstance(operation_id, str) or not operation_id:
        raise ValueError('operation_id must be a nonempty string')
    if not isinstance(policy, dict) or set(policy) != {
            'max_retries', 'base_delay_seconds', 'max_delay_seconds', 'multiplier'}:
        raise ValueError('policy must provide bounded retry settings')
    maximum, base, cap, multiplier = (policy['max_retries'], policy['base_delay_seconds'],
                                      policy['max_delay_seconds'], policy['multiplier'])
    if type(maximum) is not int or not 0 <= maximum <= 16:
        raise ValueError('max_retries must be between zero and sixteen')
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
           for x in (base, cap)) or base > cap or cap > 315360000:
        raise ValueError('retry delays must be finite, nonnegative and capped')
    if type(multiplier) not in (int, float) or not math.isfinite(multiplier) or not 1 <= multiplier <= 10:
        raise ValueError('multiplier must be between one and ten')

    status = metadata['execution_status']
    classification = metadata['retry_classification']
    if status in ('claimed', 'running', 'artifact_available', 'validating', 'validated'):
        return _blocked('live_owner')
    if status == 'awaiting_external_result':
        return _blocked('awaiting_external_result')
    if status == 'canceled':
        return _blocked('canceled')
    if classification == 'permanent':
        return _blocked('permanent_failure')
    if classification != 'retryable':
        return _blocked('unclassified_failure')
    if status != 'failed':
        return _blocked('not_retryable_state')
    if metadata['actual_usage']['classification'] != 'unavailable':
        return _blocked('ambiguous_expenditure')

    if not isinstance(attempt_history, (list, tuple)) or len(attempt_history) > 128:
        raise ValueError('attempt_history must be a list')
    ids = [item.get('attempt_id') for item in attempt_history if isinstance(item, dict)]
    if len(ids) != len(attempt_history) or any(not isinstance(x, str) or not x for x in ids):
        raise ValueError('each history entry needs an attempt_id')
    if len(set(ids)) != len(ids):
        return _blocked('duplicate_observation')
    if any(item.get('outcome') != 'retryable_failure' for item in attempt_history):
        return _blocked('history_needs_resolution')
    retries_used = sum(item.get('outcome') == 'retryable_failure' for item in attempt_history)
    if retries_used >= maximum:
        return _blocked('retry_limit_exhausted', retries_used)

    row, reservation = _reservation(ledger_snapshot, operation_id)
    if row is None:
        return _blocked('reservation_missing', retries_used)
    if row is False:
        return _blocked('reservation_mismatch', retries_used)
    if row.get('state') == 'uncertain':
        return _blocked('uncertain_expenditure', retries_used)
    if row.get('state') != 'reserved':
        return _blocked('reservation_unavailable', retries_used)
    allowance = reservation.get('retry_allowance')
    if type(allowance) is not int or retries_used >= min(allowance, maximum):
        return _blocked('retry_limit_exhausted', retries_used)
    estimate = reservation.get('estimate', {})
    held = row.get('held', {})
    try:
        if set(estimate) != set(METRICS) or set(held) != set(METRICS):
            return _blocked('reservation_mismatch', retries_used)
        if any(Decimal(str(held[key])) < Decimal(str(estimate[key])) for key in METRICS):
            return _blocked('insufficient_remaining_allowance', retries_used)
    except (KeyError, TypeError, ValueError, InvalidOperation):
        return _blocked('reservation_mismatch', retries_used)

    if not attempt_history:
        return _blocked('attempt_history_missing', retries_used)
    observed = [_time(item.get('observed_at'), 'observed_at') for item in attempt_history]
    if any(b < a for a, b in zip(observed, observed[1:])):
        return _blocked('attempt_history_out_of_order', retries_used)
    delay = min(float(cap), float(base) * float(multiplier) ** max(0, retries_used - 1))
    earliest = observed[-1] + timedelta(seconds=delay)
    try:
        provider_due = _retry_after(retry_after, current)
    except ValueError:
        return _blocked('invalid_retry_after', retries_used)
    if provider_due is not None:
        earliest = max(earliest, provider_due)
    if earliest > due:
        return _blocked('deadline_before_eligible', retries_used, earliest)
    if current < earliest:
        return _blocked('backoff_not_elapsed', retries_used, earliest)
    return {'decision': 'eligible', 'reason': 'retry_eligible',
            'earliest_eligible_at': _iso(earliest), 'retries_used': retries_used}
