# Semantic face regions

`model3d_part_regions` assigns named semantic ownership to faces of an existing
mesh. It works on an already validated Model3D asset and the corresponding
measured `rig_models.Geometry`. It changes the asset document's part bindings;
it does not rewrite the mesh, its face order, vertex data, materials, source
records or evidence.

## Split a mesh by face selections

Use `validate_document(document, root)` first and require its report to confirm
payload verification and geometry inspection. Supply the `Geometry` measured
from that same geometry payload, not an edited or independently reconstructed
mesh. The asset's `version` and `generation_revision` identify the source
revision. The operation requires the caller's `source_revision` to match that
revision.

```python
from model3d_part_regions import split_regions

updated = split_regions(
    document,
    measured_geometry,
    mesh_id="imported-shell",
    selections={
        "body": [0, 1, 2],
        "lid": [3, 4],
    },
    source_revision=document["generation_revision"],
)
```

Selections are keyed by stable part IDs and each list contains measured
triangle indices. There must be at least two named, nonempty selections. Their
indices must be valid and together cover every triangle of the selected mesh
exactly once. The original whole-mesh owner remains the owner of its named
selection; other selections become region-only parts. Existing part metadata
is preserved from the owner when creating those records, with distinct IDs.
The returned document is a new value; the input is not changed.

## Combine compatible regions

Combine region-only owners that all refer to the same mesh back into one
whole-mesh owner. `new_part` names the part that retains ownership and the
other IDs are removed from the returned document.

```python
from model3d_part_regions import combine_regions

combined = combine_regions(
    updated,
    measured_geometry,
    part_ids=["body", "lid"],
    new_part="body",
    source_revision=updated["generation_revision"],
)
```

Combining requires compatible region bindings and complete, nonoverlapping
coverage of the mesh. The resulting owner lists the mesh in `mesh_ids` and
clears its regional binding for that mesh. Material assignments, source
references, visible evidence, and mesh data remain intact. Both operations
validate the resulting Model3D document contract before returning.

## Rejections and limits

The operations reject stale source revisions, mismatched measured counts,
material slots or bounds, invalid or repeated triangle indices, empty
selections, missing or duplicate ownership, and a region set that does not
cover the full mesh. They also reject a change that would orphan an attachment,
hierarchy link, or face or vertex scoped uncertainty. A split also rejects a
bound rig association that would need rebinding. Make those relationships
explicitly compatible before attempting a split or combine.

Combining merges the selected parts' visible evidence and uncertainty links
onto the surviving owner, while preserving the native geometry and its measured
topology record. The caller still needs to validate the source payload and use
geometry measured from that exact source revision; matching summary counts and
bounds alone are not a payload hash check.

These functions do not cut or duplicate geometry, infer semantic labels,
rebind a rig, change topology, or establish visual approval. The face selections
are user-supplied ownership annotations; successful validation proves the
document and measured index relationships, not that the names or boundaries
are artistically correct.
