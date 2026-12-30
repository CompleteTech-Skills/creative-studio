# Offline collider pair queries

[`scripts/physics_collision_pairs.py`](../scripts/physics_collision_pairs.py)
provides `query_collision_pairs(world, max_candidates=...)`, a bounded query
over an already validated `PhysicsWorld`. It reports
which authored collider pairs pass collision filtering; it does not inspect
geometry, find contacts, calculate distances, simulate impulses, or change
backend admission.

## Pair filtering

Each collider is considered separately, including every collider on a compound
or multi-collider body. Results retain both body IDs and collider IDs, so an
author can identify the precise authored pair. A pair is eligible only when
both directional bit tests pass:

```text
(a.group & b.mask) != 0 and (b.group & a.mask) != 0
```

Groups and masks are unsigned 32-bit values. The query uses their full bit
patterns, including bit 31, and treats a zero mask as matching nothing. A
collider is never paired with itself. Distinct colliders belonging to the same
body are excluded with a self-body reason.

If a joint connects the two bodies and sets `collide_connected` to false, the
pair is excluded even when both mask tests pass. This applies to every
collider combination across those bodies. Other joint settings do not imply
collision exclusion.

Eligible pairs are classified as `sensor` when either collider is a sensor;
otherwise they are `contact`, meaning only that filtering permits a
possible physical response. Neither classification proves that the shapes
overlap or that a backend will create a contact.

## Determinism, bounds, and diagnostics

Pairs and exclusions are returned in deterministic order based on the stable
body and collider IDs. Exclusions carry a reason that identifies self/body
identity, a failed directional mask test, or a non-colliding connected joint,
so tooling can explain why an expected pair did not pass filtering.

The caller supplies a maximum candidate-work limit. The query computes the
number of unordered collider combinations before enumerating pairs, including
same-body exclusions. It rejects a request above the limit before constructing
the quadratic pair result, raising `ValueError` when the limit would be
exceeded. The limit bounds candidate evaluation, not the size of the validated
world or collision geometry. The return value has `pairs` and `excluded` entries for the
deterministically ordered passing and rejected pair records.

The query validates its world through the shared `physics_contracts` contract
boundary and has no solver or native physics dependency. It is suitable for
offline author diagnostics and tests, not runtime collision detection or
physical simulation.
