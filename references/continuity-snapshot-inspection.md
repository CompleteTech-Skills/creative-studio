# Relocated continuity snapshot inspection

`continuity_snapshot_inspect.py` checks whether a saved continuity snapshot's
referenced files can still be read from a project directory. It validates the
snapshot and recognized continuity documents with `continuity_contracts`, then
checks the pinned bytes of their dependencies, including the project revision
and evaluator. Paths are interpreted relative to the supplied project root, so
the same tree can be checked after it has been moved.

```sh
python scripts/continuity_snapshot_inspect.py path/to/snapshot.json --root project
```

The command emits a JSON report. You can bound traversal with `--max-reads`,
`--max-depth`, and `--max-documents`. A verified dependency means its current
bytes match its recorded SHA-256. A missing or changed dependency includes the
chain of continuity documents that led to it; shared files are reported once.
A contradictory binding is a conflict even when the referenced bytes are
present. Invalid recognized documents are reported as invalid and are not
treated as verified dependencies. Native payloads are opaque leaves: the
inspector checks their bytes but does not parse, load, or evaluate them.

Inspection is read-only. It does not repair paths, rewrite documents, replay
state, evaluate motion, inspect geometry, infer visual identity, or approve a
project. `unavailable_fields` in the validated snapshot remain unavailable;
byte verification does not fill them in or mean that state was replayed. If a
limit is exhausted, the report marks the inspection incomplete rather than
claiming the remaining closure was verified. The report sets
`replayed_state` to `false`.
