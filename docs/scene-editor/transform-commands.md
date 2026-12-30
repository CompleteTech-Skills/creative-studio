# Editor3D set-transform transaction

The `editor3d_commands` module provides the first reversible Editor3D
operation adapter over the native Scene3D transaction. Its
`apply_set_transform(graph, library, envelope)` entry point accepts a version 1
envelope with `expected_revision`, `expected_digest`, and an ordered `commands`
list. Each command is exactly a `set-transform` operation with a native node
target and an inline `payload.transform`. The payload is validated against the
native transform contract, and the envelope's revision and digest must match
the current in-memory SceneGraph before any command is considered for commit.

The caller supplies the current native `SceneGraph` and `PrefabLibrary`.
Targets name nodes in that graph; missing and locked targets are rejected
before commit. SceneGraph's editability check also enforces inherited node,
collection, and layer locks. Only this operation is accepted here; the other
Editor3D command operations remain outside this adapter.

For each target, the adapter captures the original **local** transform from
the current native graph. It does not trust an inverse value supplied by the
editor. The requested local transforms are translated into Scene3D `transform`
commands and submitted together through `scene3d_edit.apply_commands`. That
existing transaction validates the compound batch on working state and
publishes one graph revision only after all commands succeed. A stale native
revision or any invalid final command leaves the graph unchanged.

The result includes the native transaction result and inverse data in reverse
first-touch order. Applying that inverse is a new edit: its envelope must bind
the then-current native graph revision and digest, and its targets must still
resolve and be editable. It is not a historical rewind and does not bypass
current preconditions. Repeated target IDs are retained in command order;
inverse capture records each target's authoritative pre-transaction local
transform once.

## Boundary

This helper is an in-memory transaction boundary over a caller-owned project
and SceneGraph. It does not write project files, snapshots, journals, or
recovery records; it does not publish Editor3D project revisions or persist
undo history. Browser controls, drag lifecycle, autosave, and operations other
than `set-transform` are also outside this implementation. A successful return
proves the in-memory Scene3D transaction completed, not that a durable project
was saved or visually reviewed.
