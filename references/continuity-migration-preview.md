# Previewing selected continuity revision migrations

`IdentityRegistry` can preview a selected-instance migration before committing
it. The preview and `migrate_selected` apply the same eligibility rules and
construct the same proposed binding document. A preview is read-only: it does
not update project bindings or append a history record.

## Preview, inspect, commit

First read the current project binding digest. Pass that exact digest, the
selected instance IDs, and the target approved revision to
`preview_migrate_selected`. For example:

```python
before = registry.bindings("shot-project")
preview = registry.preview_migrate_selected(
    "shot-project",
    ["moss-closeup"],
    "moss-r2",
    expected_sha256=before["sha256"],
)
```

Inspect `starting_sha256`, `target_pin`, `proposed_bindings_sha256`, and the
deterministic per-instance `before` and `after` pins in `instances`. The preview
also returns sorted `unchanged_instance_ids`, so callers can show precisely
which rows would move and which would stay pinned. Pin records include the
logical identity, revision ID, semantic version, and revision SHA-256.

Commit using the same selection, target, and verified starting digest:

```python
committed_sha256 = registry.migrate_selected(
    "shot-project",
    ["moss-closeup"],
    "moss-r2",
    expected_sha256=preview["starting_sha256"],
)
```

The committed digest should equal the preview's proposed binding digest when
the transaction still sees the reviewed starting bindings and the target
remains eligible. The migration re-reads and verifies all conditions inside
its write transaction. A preview is not a reservation or lock: if bindings
change after preview, the old starting digest is rejected as stale and the
caller must read, preview, and inspect again.

## Eligibility and scope

Selections must be nonempty, bounded, unique instance IDs present in the
project. The target must be an approved, non-deprecated revision. Each
selected instance must already reference the same logical identity as the
target. The migration changes only selected sidecar binding pins; all other
instances and their pins remain unchanged.

Until a native compatibility adapter is available, the old and target
revisions must have structurally identical native payloads, including their
asset, dependencies, geometry, components, materials, textures, rig,
skin-weight, morph, attachment, coordinate, rest-pose, and bounds data. A
changed structural payload requires a verified compatibility adapter and is
rejected here. This operation does not edit native scene files, upgrade
instances automatically, or grant compatibility approval. It does not inspect
geometry, render assets, or perform visual review; existing revision approval
and native asset authorities remain in force.
