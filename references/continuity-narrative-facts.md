# Continuity narrative `set-fact` replay

`scripts/continuity_narrative_facts.py` evaluates the `set-fact` portion of
continuity replay on top of `scripts/continuity_events.py` (`order_events`) and
`scripts/continuity_contracts.py` (`validate_document`, `read_reference_bytes`).
It maintains no alternate timeline database or inference service.

## API

```python
replay_narrative_facts(
    state,
    events,
    root,
    *,
    query,
    active_scene=None,
    max_events=100000,
) -> dict
```

- `state` is validated against the `continuity-narrative-state` schema before
  replay and is never mutated.
- `query` must match the saved state's `world_id`, `timeline_id`, and
  `branch_id`, and must not move backward in reduced rational `story_time` or
  boundary rank (`before` < `after` < `terminal`).
- `events` are ordered and scoped by `order_events`. Only events with
  `event_type == "set-fact"` in the requested world, timeline, branch, and
  boundary are applied. Missing prerequisites, future prerequisites, cycles,
  conflicting duplicate IDs, and `max_events` overflows fail without partial
  mutation.
- Every inspected `set-fact` payload reference is read through a bounded
  nofollow/nonblocking handle and verified by SHA-256 via
  `read_reference_bytes(root, payload_ref)`.
- The returned dictionary is validated as a reloadable
  `continuity-narrative-state` document containing canonically sorted `facts`,
  deduplicated `completed_events`, and deduplicated `source_events`.

Helper functions:

- `canonical_fact_id(scope, fact_id, *, world_id=None, scene_id=None, character_id=None)`
  builds the canonical scoped fact ID (maximum 128 characters, matching the
  contract `ID` pattern).
- `lookup_fact(state, fact_id)` distinguishes absent facts from explicit `null`
  and `false` values:
  - `("unknown", None, ())` when the fact is absent from `state["facts"]`
  - `("null", None, evidence)` when present with `value: null`
  - `("known", value, evidence)` when present with a non-null scalar value
    (including `False`)

## Supported payload mapping

Each `set-fact` event's referenced JSON payload must be an object with no
unknown fields:

| Field | Required | Type / Constraint | Meaning |
| --- | --- | --- | --- |
| `schema_version` | Yes | `"1.0.0"` | Payload schema version. |
| `kind` | Yes | `"continuity-set-fact"` | Payload discriminator. |
| `scope` | Yes | `"global"`, `"world"`, `"scene"`, `"character"`, or `"temporary"` | Fact scope. |
| `fact_id` | Yes | Contract `ID` | Base fact identifier within its scope. |
| `value` | Unless `unset` is `true` | `string`, finite `number`, `boolean`, or `null` | Fact value; JSON `null` is preserved explicitly and never coerced to `false`. |
| `unset` | No | `boolean` (default `false`) | Removes the canonical fact when `true`. `value` must be omitted or `null`. |
| `character_id` | Iff `scope == "character"` | Contract `ID` | Isolates knowledge per character. |
| `scene_id` | Required for `"scene"`; optional for `"temporary"` | Contract `ID` | Marks scene-local ownership for boundary pruning. |
| `expires_at` | No (only `"temporary"` or `"scene"`) | Reduced rational `{numerator, denominator}` | Half-open expiry boundary; fact ends when `expires_at < query.story_time`, or `expires_at == query.story_time` for `after`/`terminal`. |
| `evidence` | No | Array of contract `ref` (max 64) | Explicit evidence combined with the event's `payload` reference (deduplicated, capped at 64). |
| `causes` | No | Array of contract `ID` (max 256) | Causal event IDs; every cause must already exist in the scoped replay prefix or `completed_events`. |

## Canonical fact IDs and isolation

Because `continuity-narrative-state` restricts each fact to `id`, `value`, and
`evidence`, scope is encoded explicitly in `fact.id`:

| Scope | Canonical `fact.id` |
| --- | --- |
| `global` | `global:<fact_id>` |
| `world` | `world:<world_id>:<fact_id>` |
| `scene` | `scene:<scene_id>:<fact_id>` |
| `character` | `character:<character_id>:<fact_id>` |
| `temporary` | `temporary:<fact_id>` |

Character knowledge is isolated by `character_id`: setting
`character:alice:door-code` leaves `character:bob:door-code` as `unknown`.

## Saved-state replay and boundaries

Events whose `event_id` is already in `state["completed_events"]` are not
re-applied, provided their payload path and SHA-256 agree with
`state["source_events"]`. Lifecycle metadata (`scene_id` and `expires_at`) is
tracked from the latest ordered `set-fact` event targeting each canonical fact
ID, so extending a temporary fact works identically whether replaying from a
saved state or from the beginning.

When `active_scene` is provided, any `scene`-scoped or scene-bound `temporary`
fact whose `scene_id != active_scene` is pruned from the returned state.

## Limits

- Only `event_type == "set-fact"` events are evaluated; other event types are
  passed through `order_events` for prerequisite and conflict validation but do
  not mutate narrative facts.
- Saved-state replay requires the ordered history containing any active
  `temporary` or `scene`-local facts so their latest expiry and scene ownership
  can be enforced at the new boundary; no sidecar timeline database is kept.
