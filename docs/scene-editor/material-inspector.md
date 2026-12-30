# Editor3D material inspection and candidate edits

The material inspector is a local, in-memory workflow over native LookDev
resources. It uses Editor3D asset admission to check the pinned material
reference and `lookdev_contracts.Registry` to resolve the material and its
exact dependency closure. The registry's effective result includes the base
surface, inherited instance or variant overrides, render policy, and assigned
texture slots. Inspection does not modify native resource bytes or the pin.

## Supported workflow

Provide the admitted material and dependency resources, including exact texture
payload bytes, to the inspector. It resolves the effective material through the
registry and reports which fields are inherited and which controls are
available. Supported edits are scalar roughness and metallic values, base
color, and selection of an already registered texture whose declared role and
channels match the requested slot. A texture selection changes only that slot;
other assignments are retained.

An edit produces a separate candidate resource set. The candidate is validated
by building a new registry, then the inspector resolves both the pinned source
and candidate through their respective registries for a before/after
comparison. The original version remains available as the before state. The
candidate is not saved, published, rendered, or applied to a project.

## Validation and unsupported controls

A pin must still match its exact admitted identity, version, path, byte length,
and hash. The registry requires all dependencies and exact texture source bytes;
changed texture bytes fail admission. Texture role and channel compatibility are
checked by LookDev contracts. Unsupported graph-backed controls are reported as
not editable. Invalid scalar or color values and incompatible texture choices
are rejected without producing a candidate.

This feature does not add global registry behavior, rendering, a user interface,
or project persistence. It does not execute arbitrary material graphs. Use the
LookDev owner for material schema details and the Editor3D architecture document
for the editor's broader admission and persistence boundaries.

## Verification scope

The focused contract tests cover base and inherited materials, texture-byte
changes, preservation of untouched slots, failed edits, and round-trip
resolution. Passing those tests establishes the offline contract behavior only;
it does not establish a rendered appearance, interactive usability, saved
project behavior, or artistic approval. Blender-based material rendering is
optional and is not part of this inspector workflow.
