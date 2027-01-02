# Static Model3D part transforms

`model3d_part_transforms.py` applies bounded hierarchy edits to a validated
Model3D asset record. Edits require the SHA-256 digest of the exact source
record and return a detached revision. The source object remains unchanged, and
the returned edit records the target and descendants whose world transforms
may have changed. Keep the original source, provenance and revision history as
the immutable input; this helper does not create an approval or source claim.

The record uses the existing Model3D part fields: portable part IDs,
`parent`, `local_transform`, `pivot_m`, `mesh_ids`, and `mesh_regions`. Local
transforms use translation in meters, an XYZW unit quaternion, and positive
scale. Matrix composition follows the repository's column-vector convention:
`world = parent_world @ local`. IDs are checked as supplied and are never
silently renamed.

## Rotate around an offset hinge

Set a part's `pivot_m` to the hinge position in that part's local coordinates,
then apply a local rotation delta. The rotation is evaluated around that pivot,
so the hinge remains fixed while the part moves. For example, a static hatch
whose hinge is 0.4 m along local X can use:

```python
from model3d_part_transforms import edit_part

source = validated_asset_record
source_digest = source["geometry"]["sha256"]
edited = edit_part(
    source,
    "hatch",
    source_digest,
    pivot_m=[0.4, 0.0, 0.0],
    rotation_delta=[0.0, 0.0, 0.3826834324, 0.9238795325],
)
```

The quaternion above is a 45-degree turn around local Z. `edit_part` composes
the requested edit with the existing local transform and returns a new asset
revision. The `hatch` part and its descendants are listed as affected. This
describes static placement only; it does not create an animation or joint.

## Reparent and preserve world placement

Reparenting computes a new local transform from the existing world transform
and the destination parent's world transform. The part therefore retains its
world placement, including its world vertices, when the operation is
representable by the supported local TRS format.

```python
from model3d_part_transforms import reparent_part

reparented = reparent_part(
    source,
    "hatch",
    "body",
    source_digest,
)
```

Pass `None` as the destination parent to make a part a root. Reparenting rejects
unknown IDs, cycles, singular transforms, and a result whose matrix contains
shear that local TRS cannot represent. It does not approximate the transform.
The result records the moved part and affected descendants in its
`repair_history` entry's `changed_parts` list, in hierarchy order.

## Evaluate supported whole-mesh bindings

`evaluated_geometry(asset, geometry)` applies the asset's part hierarchy to a
copy of the supplied canonical `rig_models.Geometry`. For supported whole-mesh
bindings it transforms vertex positions and transforms normals with the
appropriate inverse transpose, then normalizes them. It does not rewrite the
canonical geometry or its encoded source bytes.

Regional bindings are rejected when ownership is ambiguous. Rigged or otherwise
unsupported mesh data is rejected rather than treated as static geometry. Use
the returned geometry as a derived view; retain and hash the original canonical
payload independently.

## Revision checks and limits

Every edit checks `expected_digest` against the current record's
`geometry.sha256` before
changing anything. A stale digest or singular hierarchy fails without returning
an edited asset. Resolve edits by reloading the intended revision and making a
new explicit edit; do not reuse a digest from another revision.

This helper covers static hierarchy placement and derived geometry evaluation.
It does not export assets, author animation, create an independent scene graph,
change source provenance, or claim visual review or approval. Blender, FreeCAD
and OpenSCAD are not needed for these record and matrix operations; renderer
behavior and artistic acceptance remain separate review work.
