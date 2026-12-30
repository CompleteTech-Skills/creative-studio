# Persistent costume state at a scene boundary

`continuity_costume_state.py` resolves exact character-state, identity, revision,
and costume evidence for one boundary. It uses the contracts reader for
document schemas and immutable file hashes. Pass an open `IdentityRegistry` to
`resolve_state` or `advance_costume_state` to compare the identity bytes and
revision pin with the registry's retained records.

```python
from continuity_costume_state import advance_costume_state
from continuity_contracts import load_document

before = load_document("scene-a/character-state.json", "character-state")
after = load_document("scene-b/character-state.json", "character-state")
identity_ref = {"id": "milo", "version": "1.0.0", "path": "identity.json",
                "sha256": "<exact file SHA-256>", "kind": "identity"}
result = advance_costume_state(asset_root, before, after, identity_ref,
                               registry=identity_registry)
next_state = result["state"]
classification = result["classification"]
```

The result is detached from the supplied next state. `inherited` means the
exact costume reference and its current dependencies remain valid;
`authorized-change` requires a supplied `continuity-event` of type
`set-costume` at the next state's rational story time, for the same entity,
world, timeline and branch. A costume must be an exact member of the identity's
approved-costume list, have `approval: approved`, match that identity, and cover
the entity, explicit shot context (when supplied), and half-open story-time
scope. Variant, accessory and material-override bytes are checked against their
references.

`missing-evidence` means the next costume document reference is absent or its
exact bytes cannot be read as pinned. `unexplained-reset` means the costume
reference was removed without a supplied authorized change. A stale nested
variant, accessory or material file is an integrity error. Occlusion and
different scene filenames do not imply a costume change.

`resolve_state` loads one state by its exact reference, checks its entity and
optional query, validates its identity and costume, and checks the revision pin
against the registry when provided. To preserve state, serialize the returned
detached document with `canonical_bytes` into the owning scene or project
storage, then reopen it with `load_document` and resolve it again. This module
does not write a scene, store approvals, search for events, or replay a
timeline. It covers one boundary with event context supplied by its caller.
Successful structural and byte checks do not establish visual suitability or
human approval.
