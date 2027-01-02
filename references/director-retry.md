# Director offline retry decision

`director_retry.decide_retry` evaluates whether an observed Director execution
attempt may become eligible for a later retry. It is a read-only decision; it
does not claim ownership, dispatch a worker, reserve or authorize expenditure,
or contact a provider.

```python
from director_retry import decide_retry

decision = decide_retry(
    metadata, attempt_history, operation_id='render-shot-7',
    ledger_snapshot=ledger.snapshot(), now='2030-01-01T12:00:00Z',
    deadline='2030-01-01T13:00:00Z',
    policy={'max_retries': 3, 'base_delay_seconds': 2,
            'multiplier': 2, 'max_delay_seconds': 30},
    retry_after=None,
)
```

The function validates execution metadata with
`director_contracts.validate_execution_metadata` and reads an existing
`BudgetLedger` snapshot without changing it. The caller supplies explicit
attempt history, an operation identity, current time, deadline and bounded
policy. The result contains `decision` (`eligible` or `blocked`), a stable
`reason`, `earliest_eligible_at` (RFC3339 or null), and `retries_used`.
Eligible means the attempt can be considered at or after that time; it is not
permission to execute it.

Retryable observations use capped exponential backoff: the first retry delay is
the base delay and each later delay is multiplied up to the configured cap.
`Retry-After` may be a delay in seconds or an HTTP date. A valid provider delay
is a lower bound and is never shortened to fit the caller's deadline. Malformed
provider delay data blocks the decision pending corrected observation data. If
the earliest eligible time falls after the deadline, the decision is blocked.

The matching operation must have a reservation in the supplied ledger snapshot
with enough remaining allowance for the next attempt. A missing or mismatched
reservation, exhausted retry allowance, live ownership, an attempt awaiting an
external result, uncertain expenditure, cancellation, permanent failure, or an
unclassified failure blocks retry pending the relevant owner or accounting
resolution. Repeated observations do not consume additional retries. The
decision preserves compiled graph data and ledger balances exactly as supplied.

The decision is local policy guidance only. Native job ownership, external
result reconciliation, settlement and any later worker dispatch remain with
their existing owners.
