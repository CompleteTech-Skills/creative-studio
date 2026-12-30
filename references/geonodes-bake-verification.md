# Geometry Nodes UV and color round-trip verification

`geonodes_bake_verify.verify_round_trip(canonical_geometry, glb_path)` checks
declared `TEXCOORD_0` and `COLOR_0` values in a supplied static GLB. The
canonical input is a `rig_models.Geometry` containing the expected converted
mesh attributes; the GLB is reopened through `rig_import.load_character_model`.
The helper makes no Blender calls and is independent of a Geometry Nodes worker.

Meshes must have unique matching IDs. Each matching mesh must have the same
number and order of triangular faces, with the same ordered corner positions
within an absolute tolerance of `1e-6`. Vertex indices and vertex counts may
differ, which permits exporters to duplicate vertices at a UV seam. Face
reordering, changed corner positions, or remeshing is outside this bounded
correspondence and fails with mesh context.

UV values use an absolute tolerance of `1e-6` for float storage. Colors use an
absolute tolerance of `1/255 + 1e-7`, which admits one normalized unsigned-byte
step plus floating point noise. Both values are configurable in
`verify_round_trip`. Comparisons expand each face into its three corners before
reading channel values, so coincident positions with different UVs or colors
are checked separately. Missing channels and channel mismatches identify the
mesh and semantic. The returned summary includes mesh and triangle counts and
maximum absolute error by channel.

This check verifies only the supplied realized geometry and static GLB. Native
attribute conversion, Geometry Nodes instance realization, preservation of an
editable modifier, and modifier behavior remain open work.
