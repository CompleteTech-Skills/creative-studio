# Ordered continuity event sequences

`scripts/continuity_events.py` provides a bounded, read-only ordering step for
already admitted continuity event records. It supplies a deterministic sequence
for downstream state evaluators; it does not evaluate payloads or publish
snapshots.

## Query and event scope

Call `order_events(events, *, world_id, timeline_id, branch_id, story_time,
boundary='after', max_events=100000)`. `events` contains records that have
already passed continuity event admission. The query selects records matching
all three requested identifiers: `world_id`, `timeline_id`, and `branch_id`.
An event with a matching ID in another world, timeline, or branch is a separate
record and cannot satisfy a prerequisite in this scope.

Event and query story times are exact rationals represented as
`{"numerator": n, "denominator": d}` with integer `n` and positive integer
`d`. No floating-point conversion is used. Story time determines the event's
chronological position. `presentation_time` is retained as authored event data
and does not reorder the replay sequence. A flashback can therefore be shown
later in presentation order while its event is replayed at its earlier story
time.

The query boundary controls which story times are included:

| `boundary` | Included events |
| --- | --- |
| `before` | Events with `story_time` strictly earlier than the query time |
| `after` | Events with `story_time` earlier than or equal to the query time |
| `terminal` | Events with `story_time` earlier than or equal to the terminal query time |

Unknown boundary values are rejected. A terminal query represents the explicit
terminal boundary, which may be distinct from the last displayed frame; it does
not shift or round the requested rational time.

## Ordering, prerequisites, and identity

The returned sequence respects story chronology and every declared prerequisite.
For events at the same story time that are not ordered by prerequisites, lower
`priority` comes first, followed by lexical `event_id` as a stable identity tie
break. A prerequisite takes precedence over this tie-break, so simultaneous
dependent actions remain in prerequisite order. Presentation time and input
array order do not break ties.

Repeated delivery of an identical event record is collapsed to one occurrence.
Reusing an `event_id` for a different record in the requested scope is an
identity conflict and is rejected. Prerequisites must resolve to records in the
selected scope. A missing prerequisite, a prerequisite whose story time is later
than its dependent event, or a dependency cycle is rejected with the affected
event IDs in the diagnostic. These checks apply even when the query boundary
would otherwise omit the offending event; invalid admitted history cannot be
silently treated as a valid prefix.

The function returns the original event mappings in replay order, preserving
their payload reference objects for downstream evaluators. It does not inspect,
load, or interpret the referenced payloads. The function does not perform
capability admission, mutate or append to a timeline, interpret state changes,
resolve presentation mappings, merge branches, or publish snapshots.

## Traversal bound and repeatability

`max_events` bounds distinct in-scope records considered for ordering. Exceeding
the bound is an error rather than a truncated result. The operation is
read-only: it does not mutate the input iterable's event mappings or nested
payload references. Repeating the same query over unchanged records produces
the same event order.
