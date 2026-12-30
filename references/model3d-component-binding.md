# Model3D component binding

`model3d_component_binding.py` associates an existing verified character
decomposition with parts of an existing Model3D asset. It records explicit
references in a detached Model3D revision. It does not create, edit or infer
geometry.

## Inputs and validation

The binding operation loads and validates the decomposition through its
existing owner. The selected component ID must exist in that validated
decomposition. The Model3D asset must pass its existing asset validation, and
the selected part ID and mesh ID must identify actual declared and decoded
geometry. Optional face indices are checked against the selected mesh's
triangle count. A mesh or face selection is never inferred from a component
name, label, image, or anatomy.

The caller supplies both the decomposition component ID and Model3D part ID
explicitly. A binding reference records the component ID together with the
decomposition's exact manifest file identity (the existing file reference
shape, including its path, byte count, SHA-256 and
`media_type: application/json`). This preserves which verified decomposition revision supplied the association.

## Callable contract

`apply_binding(..., expected_prior_digest=None, asset_root=None)` returns a
detached validated asset revision, structured `affected_ids`, a `pending`
`review_status`, and before/after digests. The affected IDs identify the
selected decomposition component and Model3D part. `asset_root` selects the
root used to resolve and validate the Model3D asset files.

## Corrections

A correction supplies the expected prior revision digest. The operation
rejects a stale digest, validates the replacement selection against the same
source evidence and actual asset geometry, and changes only the targeted
binding reference. It preserves the source evidence, unrelated parts and all
geometry. Callers should retain the returned revision as a new value; the
input asset is not modified.

## Review status and limits

The returned revision is structurally validated and detached, and reports the
affected component and part IDs. Binding is not semantic or artistic approval:
the affected part's review remains pending until a human reviews it. A valid
reference proves which manifest and component were selected, not that the
component correctly describes the 3D part.

This operation does not reconstruct a character, make automatic anatomical
guesses, alter the 2D decomposition manifest, or rewrite source evidence. It
does not establish that the model renders correctly or that a reviewer has
approved the association.
