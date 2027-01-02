"""Deterministic ordering for already-admitted continuity event records.

This module orders event references only. It does not admit records, interpret
payloads, or evaluate state.
"""

from fractions import Fraction
import heapq
import math


def _time(value, label):
    if not isinstance(value, dict) or set(value) != {"numerator", "denominator"}:
        raise ValueError(f"CONTINUITY_TIME: invalid {label}")
    numerator, denominator = value["numerator"], value["denominator"]
    if (isinstance(numerator, bool) or not isinstance(numerator, int)
            or isinstance(denominator, bool) or not isinstance(denominator, int)
            or denominator <= 0):
        raise ValueError(f"CONTINUITY_TIME: invalid {label}")
    return Fraction(numerator, denominator)


def _freeze(value):
    """Make admitted JSON-like values comparable without modifying them."""
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("non-string key")
        return tuple((key, _freeze(value[key])) for key in sorted(value))
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float) and math.isfinite(value):
        return ("float", value.hex())
    raise ValueError("non-data value")


def order_events(events, *, world_id, timeline_id, branch_id, story_time,
                 boundary="after", max_events=100000):
    """Return an immutable tuple of original event mappings in replay order.

    Records are scoped before IDs are compared, so another branch may reuse an
    event ID. Identical redelivery in scope is collapsed; conflicting reuse is
    rejected. Exact rational story times determine chronology. Prerequisites
    constrain the order, then priority and stable event ID break available ties.
    ``before`` excludes the query instant; ``after`` and ``terminal`` include it.
    """
    query_time = _time(story_time, "query story_time")
    if boundary not in {"before", "after", "terminal"}:
        raise ValueError("CONTINUITY_BOUNDARY: expected before, after, or terminal")
    if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 0:
        raise ValueError("CONTINUITY_LIMIT: max_events must be a nonnegative integer")

    scoped = {}
    signatures = {}
    for record in events:
        if not isinstance(record, dict):
            raise ValueError("CONTINUITY_EVENT: event record must be an object")
        if (record.get("world_id"), record.get("timeline_id"), record.get("branch_id")) != (world_id, timeline_id, branch_id):
            continue
        event_id = record.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("CONTINUITY_EVENT: scoped event has missing event_id")
        try:
            signature = _freeze(record)
        except ValueError as exc:
            raise ValueError(f"CONTINUITY_EVENT: invalid record {event_id}") from exc
        if event_id in signatures:
            if signatures[event_id] != signature:
                raise ValueError(f"CONTINUITY_EVENT_CONFLICT: event ID {event_id}")
            continue
        signatures[event_id] = signature
        scoped[event_id] = record

    times = {eid: _time(record.get("story_time"), f"story_time for {eid}")
             for eid, record in scoped.items()}
    if len(scoped) > max_events:
        raise ValueError(f"CONTINUITY_LIMIT: {len(scoped)} scoped events exceeds max_events {max_events}")
    # Validate the complete scoped history, including events after this query.
    # This makes malformed prerequisites visible consistently at every boundary.
    dependencies = {eid: [] for eid in scoped}
    for eid, record in scoped.items():
        prerequisites = record.get("prerequisites", ())
        if not isinstance(prerequisites, (list, tuple)):
            raise ValueError(f"CONTINUITY_PREREQUISITE: invalid list for event {eid}")
        for prerequisite in prerequisites:
            if not isinstance(prerequisite, str) or prerequisite not in scoped:
                raise ValueError(f"CONTINUITY_PREREQUISITE_MISSING: {eid} requires {prerequisite}")
            if times[prerequisite] > times[eid]:
                raise ValueError(f"CONTINUITY_PREREQUISITE_FUTURE: {eid} requires later event {prerequisite}")
            dependencies[eid].append(prerequisite)

    eligible = {eid for eid, time in times.items()
                if time < query_time or (time == query_time and boundary != "before")}

    # Validate and order the complete scoped graph so a query boundary cannot
    # hide a cycle in later records. The returned prefix remains query bounded.
    remaining = {eid: 0 for eid in scoped}
    dependents = {eid: [] for eid in scoped}
    for eid in scoped:
        for prerequisite in dependencies[eid]:
            remaining[eid] += 1
            dependents[prerequisite].append(eid)

    def key(eid):
        priority = scoped[eid].get("priority", 0)
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise ValueError(f"CONTINUITY_EVENT: invalid priority for {eid}")
        return times[eid], priority, eid

    ready = [(key(eid), eid) for eid, count in remaining.items() if count == 0]
    heapq.heapify(ready)
    ordered = []
    while ready:
        _, eid = heapq.heappop(ready)
        ordered.append(scoped[eid])
        for child in dependents[eid]:
            remaining[child] -= 1
            if remaining[child] == 0:
                heapq.heappush(ready, (key(child), child))
    if len(ordered) != len(scoped):
        cycle_ids = sorted(eid for eid, count in remaining.items() if count)
        raise ValueError("CONTINUITY_PREREQUISITE_CYCLE: " + ", ".join(cycle_ids))
    return tuple(record for record in ordered if record["event_id"] in eligible)
