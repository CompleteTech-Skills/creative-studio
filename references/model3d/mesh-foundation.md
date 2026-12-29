# Mesh foundation

This foundation uses `rig_models.Mesh` / `Geometry` and the existing native importer. Canonical coordinates remain right-handed, +Y up, +Z forward, meters. Source acquisition, registry publication and Blender normalization remain owned by the asset-library pipeline; a decoded triangle mesh is not a substitute for its original hierarchy, skins or animation.

## Explicit coordinate conversion

`model3d_coordinates.conversion_matrix(source_basis=..., target_basis=..., unit_scale=..., pivot=..., translation=...)` constructs an affine transform with `target = basis * (source - pivot) * unit_scale + translation`. Pivot is expressed in source coordinates and translation in target coordinates. Supported basis labels are `canonical`, `right-handed-z-up` and `left-handed-y-up`. Unit scale is explicit, finite and within `[1e-6, 1e6]`; no inferred physical scale, grounding or orientation is silently applied.

`transform_geometry(geometry, matrix, limits=None)` returns a copy. Semantic IDs, names, regions, materials and UVs remain attached. Normals use inverse-transpose transforms, tangents use the forward linear transform, direction morphs share their base normalization, and reflections reverse triangle winding and tangent handedness. Singular, nonfinite and numerically ill-conditioned transforms fail. This API operates on unskinned `Geometry`; it does not claim to convert skeletons, animation channels, constraints or source object hierarchies. Use graph-aware canonical acquisition for those inputs.

`placement` measures bounds and dimensional constraints, uses an overridable support-plane pivot for characters, center for props, authored origin for architecture, and requires a joint/hinge/attachment anchor for components. Grounding is explicit. `transform_frames` converts generic named root/object/attachment affine anchors and preserves names. It is not a typed camera or lens implementation. Actual camera records, optical-local -Z (distinct from actor/object +Z), rigid-pose/unit validation and lens semantics belong to the authoritative `camera3d_math/contracts` owner (#75). For unit rigid world poses the world-only C@M conversion agrees with its `canonical_camera_transform`; arbitrary affine scale is not a valid typed camera pose. An in-process cross-owner known-point/ray oracle verified center/right projections and optical direction against the accepted Camera75 helper; no renderer or Blender result is implied. Convert either the common root or individual world frames once, never both. Camera affine scale remains explicit rather than being mislabeled a rigid rotation.

The coordinate regression suite covers independent expected pivot coordinates, basis/unit inverse roundtrips, reflection winding, morph direction evaluation and invalid boundaries. Automated geometry checks do not establish visual or human production approval.

## Test fixture mark

A model can be marked as a test fixture, so that test material is never taken for real work. Import sets `Mesh.fixture` on every mesh when the file, the registered version or the rig run is marked. Copies and edits of a mesh keep it. `Geometry.fixture` is true when at least one mesh is marked, so geometry that combines test and real meshes exports as a fixture. Take the marked meshes out to export the rest unmarked. A file has one mark, so after a combined file is imported all its meshes are marked.

- **GLB and glTF** carry it in `asset.extras.hatchSource.fixture`, and exported rigs in `hatchRig.fixture`.
- **OBJ** has no metadata. The exporter writes the comment line `# hatchSource {"fixture":true}` and the importer reads that exact line, anywhere in the file. It is in the model file and not only in `manifest.json`, because the two get separated. Other programs ignore comments and usually drop them when they save, so a file that went through one can lose its mark.
- **`manifest.json`** names it under `limitations` in every format.

Export reads its own file back and fails if the mark changed. The mark comes from the meshes, not from the editable import report or provenance. Code that builds a new `Mesh` from marked data has to set `fixture=True` itself, or call `geometry.mark_fixture()`. A rig run of real work refuses to save a marked mesh; import the combined model as a new run instead. Motion retargeted from a fixture does not mark the character that receives it, and the retarget report says so in `source_fixture`. That field describes only the rig the motion was read from: if the motion is retargeted again from the receiving character, the second report says `false`. `rig.py animation-import` doesn't report the mark of the file it reads. A `.blend` file does not carry the mark yet.

## Delivery scope

This change implements the #44 mesh, import and coordinate foundation. Independent review, hosted checks and merged-main verification are separate gates. General reconstruction, provider generation, topology optimization, robust self-intersection solving, and full Blender authoring belong to the remaining #45–#50 work; this foundation does not claim parent #10 completion.

## Local workflows

Use the primary `python scripts/model3d.py mesh ...` dispatcher or the equivalent `python scripts/model3d_mesh.py ...` entry point. Run `python scripts/model3d.py mesh capabilities` for the implemented and unavailable operations. `primitive --kind box --parameters '{"width":2}' --destination output/new-box --format glb` creates genuine indexed geometry in a new directory. Formats are `glb`, `gltf`, and the strict diffuse `obj` profile. `import --file model.glb --destination output/new-import` captures immutable native source evidence before exporting an unrigged standalone geometry copy. The CLI rejects skins/animation rather than exporting them through a geometry-only interface.

The primitive library provides box, plane, cylinder, cone, sphere and torus with bounded subdivisions. `EditableMesh` retains immutable source polygon loops and positions independently of render triangulation. Flat shading may split render vertices; report topology using retained source loops when assessing authored connectivity. `transform_editable` converts both representations together. Exports can include hash-bound `editable.json`; the original source polygon loops are not claimed to survive inside GLB itself.

`model3d_topology` exposes measured reports, face components, explicit cleanup, winding orientation, flat/smooth shading, linear subdivision, and explicit convex supporting-plane hole caps. Cleanup is opt-in and does not merge attribute seams or remove disconnected semantic parts. General hole filling/remeshing and robust self-intersection solving are unavailable. Operations return copies; cases whose attributes/morphs cannot be preserved fail explicitly.

`split_normals_by_angle(mesh, crease_angle_deg=30.0)` recomputes unit normals for smooth face fans. Neighboring faces link across an edge when their normals differ by at most the given angle plus a 0.0001-degree tolerance. An isolated sharp edge can stay shared in a closed fan when its faces reconnect through other links. At 30 degrees, a 32-segment cylinder has flat caps and a smooth wall. The split preserves corner positions, triangle order, UVs, colors, position morphs and the material slot. Matching vertices stay shared within a smooth region, so a smooth sphere keeps its indexing and unwelded faces can become compact. Fans that meet only at one vertex keep that vertex shared when their area-weighted normals agree. Exactly two open edges at the same positions can smooth together if no other edge uses those positions. This lets a UV seam keep separate vertices with equal normals and keeps ambiguous contacts between shells separate. Zero-area faces never join two smooth regions. Vertices used by no measurable face retain separate indices and keep their supplied normal direction, or use +Y without a usable normal. Tangents and directional morphs are rejected. Separate meshes never smooth together.

Splitting is off by default. `--crease-angle-deg 30` on the `primitive` and `import` commands, or `export_mesh(..., crease_angle_deg=30)`, applies it to the encoded copy only. `editable.json` and `source/` keep the unsplit source. The manifest records the angle with round-trip precision and states the comparison tolerance. Flat primitives reject the option.

At revision `2438104`, the triangle-contact module and command described by #1212 and its prerequisite #353 are absent. A pair of triangles can cross while sharing an indexed corner without producing a nonmanifold edge, winding, duplicate or degenerate finding in `topology_report`; `test_crossing_at_shared_corner_is_not_a_topology_finding` records that case. The unavailable self-intersection field must not be interpreted as a clean contact report. The triangle-contact prerequisite must land before shared-corner checks, pair-limit command coverage and contact timing can be evaluated.

`model3d_mesh_import.import_mesh` returns a context-managed `MeshImport` owning its private source snapshot. Geometry, weights, skeleton, morphs and clips use the existing native importer. Keep the context alive while using its source paths. The import CLI preserves exact originals under `source/` and writes `source.json` alongside the derived mesh. The export hash inventory covers both.

`import_canonical(library, ref)` reads exact versions through `AssetLibrary.resolve/read_file` and retains the original provenance. It supports #138 runtime geometry and the native #139 GLB/glTF producer's `normalized.glb` payload. Automatic selection of that payload requires native producer provenance. For #139, the adapter checks the inventory and conversion report, reproduces the producer's packing at the reported source scale, and checks the registered GLB with the pinned offline Khronos validator. The returned mesh uses the units already baked into the GLB. A manually registered GLB with the same filename can still be selected explicitly at unit scale. The Blender-produced #139 fixture remains outside this adapter.

Every export reimports the encoded artifact before publication. Nondegenerate faces must remain nondegenerate with the same orientation; face corner coordinate error must remain within 1e-3 of the original face edge span, and mesh/vertex/triangle partitioning must be preserved. Unrepresentable float32 GLB/glTF output fails before publication.

OBJ preserves semantic object/material names, UV0, normals, explicit diffuse color/opacity and raw texture bytes. Unsupported PBR, morphs, tangent/color/secondary-UV/sampler losses are rejected. Referenced materials require explicit metallic=0/roughness=.65; implicit glTF PBR defaults are not reinterpreted. Unreferenced material slots are omitted with an explicit mapping in the export manifest. Native IDs/regions/source-node indices are recorded in the manifest because OBJ cannot carry their native semantics. Geometry-only GLB/glTF exports do not imply preservation of source scene hierarchy or rig channels.

Stanford PLY meshes and vertex-colored point clouds have a separate Python reader and writer; see [PLY files](ply.md).

## Requirement-to-test traceability

| Foundation requirement | Evidence suite |
|---|---|
| Six real primitives, indexed triangulation, original polygon loops, flat/smooth normals, analytic volumes/winding and allocation boundaries | test_model3d_primitives.py |
| Duplicate/degenerate/isolation/edge/component measurements, explicit seam-safe cleanup/orientation/subdivision/hole cap | test_model3d_topology.py |
| Crease splitting, smooth-surface indexing, UV seams, degenerate faces and the export flag | test_model3d_crease_normals.py |
| Basis/unit/pivot roundtrips, reflection, normal/tangent morph math and converted real three-format outputs | test_model3d_coordinates.py |
| Genuine OBJ/MTL/GLB/glTF output, material/UV/normal/source-byte preservation, unsupported loss rejection and destination races | test_model3d_interchange.py |
| Native immutable snapshots, invalid inputs/resources and retained real rig/skin/morph/clip identity | test_model3d_mesh_import.py |
| Test fixture mark through import, edits, combining, rigging, retargeting and all three formats, and its absence on real work | test_model3d_fixture_provenance_regression.py |
| Operational commands, editable-source hash manifest, actual import/export and structured negative cases | test_model3d_mesh_cli.py |
| Independent in-process pygltflib accessor decoding of six transformed primitives in both GLB/glTF, counts/positions/indices/normals/materials | test_model3d_independent.py |

These are engineering fixtures and numerical checks, not aesthetic approval. Optional backend execution, current shared tangent/material/codec/matrix/resource-limit integration, current-head CI, and fresh independent review remain separate release gates.

## Strict asset document bridge

`model3d_mesh_asset.build_asset(root, geometry_record, asset_id=..., version=..., category=..., sources=..., provenance=..., files=...)` builds and payload-validates the existing Model3DAsset contract from the actual encoded native model. Source, acquisition and license statements must be supplied explicitly; the builder creates no approval or source evidence. Material texture bytes need separately hash-bound file records. Optional canonical evidence retains the exact immutable canonical reference and original namespace-bearing registry manifest, with its runtime geometry inventory hash binding checked.

Parts describe the native world-space mesh view with explicit identity transforms/zero origins. The original GLB remains the authority for authored hierarchy, pivots, skins and animation. The builder writes no caller files and creates no competing registry. The canonical-envelope contract tests cover #138-shaped references. Support for #139 evidence in `build_asset` remains outstanding. `test_model3d_mesh_asset.py` covers real primitive/retained-rig/textured model documents and wrong hash, measurement, mesh, reference and budget cases.

## Reproduce actual geometry evidence

Run `python scripts/demonstrate_model3d_mesh.py --destination output/new-mesh-demo`
with the optional rig test dependencies installed. The destination must be new.
The command builds six named editable shapes, applies explicit source-basis/unit/
pivot conversion, writes and reimports all eighteen GLB/glTF/OBJ exports, then
imports one GLB through the immutable source pipeline. Its `acceptance.json`
records actual topology and every generated payload hash. This is an engineering
fixture demonstration; it supplies no artistic approval or provider claim.

Source snapshots canonicalize the explicitly selected root once so system path
aliases work on macOS and Windows; descendant symlinks remain rejected. Native
glTF source hierarchies are capped at depth 256 as well as 10,000 total nodes,
returning a structured resource diagnostic before Python recursion limits.

## UV diagnostics

`python scripts/model3d.py check-uvs --file model.glb` loads the model through
`rig_import.load_character_model` and emits a JSON report for each mesh. The
Python API `uv_diagnostics.inspect_uvs(mesh, texture_resolution=(1024, 1024))`
accepts the native indexed mesh and a positive integer width and height. It is
read-only and reports missing `TEXCOORD_0` explicitly. Integer positions and UVs
retain their full precision. Extended-precision floating coordinates that cannot
be represented exactly as Python floats produce `UV_INVALID`. Each island comprises
triangles connected by shared indexed edges; its bounds include their referenced
vertices. The out-of-range ratio is the fraction of referenced vertices with a
coordinate outside the inclusive unit square.

Flipped triangles have negative signed UV area. Zero UV-area and zero 3D-area
triangles are counted separately and omitted from stretch and density statistics.
Area stretch is absolute UV area divided by 3D area in square meters. Texel density
is the square root of UV area times texture width and height divided by 3D area,
in pixels per meter; the min, median and max are per-triangle, unweighted
statistics. Empty statistics are `null`. If a positive stretch rounds to zero or
overflows in floating point, diagnostics fail with `UV_INVALID`.
A bounded spatial grid counts pairs of
triangles with positive-area UV intersections once, including coincident faces;
shared borders do not count. The count is per mesh and does not compare separate
meshes. Dense overlaps can still require quadratic pair comparisons. The command
uses the default 1024 by 1024 resolution and reports diagnostics, not a UV quality
approval or an unwrap.

## Offline box projection

`uv_unwrap.box_project(mesh, margin=0.01)` returns a new native `Mesh` with
`TEXCOORD_0` replaced. It groups triangles by signed dominant face normal, with
X, then Y, then Z breaking ties. Six fixed tiles form a 3-by-2 grid; margin is
an inset in UV units on every tile edge and must be at least zero and less than
1/6. Each chart keeps its projected aspect ratio. Vertices are shared within a
signed-axis chart and split at its seams; positions, triangle corner order, all
other vertex attributes, morph deltas and mesh metadata are retained. Unused
vertices are omitted. Input arrays are not modified. External per-vertex data,
including skin weights stored separately from the mesh, is not remapped.
Meshes with tangent attributes or tangent morph deltas are rejected: the new
UVs require a compatible tangent basis and morph deltas, which this function
does not compute.

The function rejects degenerate or unrepresentable geometry, and uses
`inspect_uvs` to reject out-of-range, degenerate or overlapping results. In
particular, different surfaces that overlap in the same signed projection need
another unwrap method. This is an offline box fallback, not a smart projection,
lightmap worker or texture atlas compositor. The cube and cylinder fixtures
check the resulting UVs numerically; they are not visual approval.

## Base-color atlas packing

`uv_pack.pack_atlas(geometry, (width, height), padding_px)` returns a new
`Geometry` and pixel rectangles `(left, top, width, height)` in mesh order.
`uv_pack.export_atlas(geometry, size, padding_px, destination)` publishes
`model.glb` and the identical embedded texture as `atlas.png` together in a
new directory. The parent must exist. Publication fails if the destination
already exists, even as an empty directory. Pillow and the rigging
requirements are needed. The source geometry and images are left unchanged.

The deterministic shelf layout retains each whole PNG at its original size,
including when the mesh uses only part of its texture. Each image receives the
requested padding on every side. glTF UVs and PNG coordinates both
start at the upper left. This is rectangle packing, not a UV unwrap or baking.
Every vertex must have finite, real UV coordinates within the unit square.
Triangles may reuse the same UV layout. Packing skips overlap diagnostics.
Materials must have identical non-texture properties,
PNG base-color textures using TEXCOORD_0, and identical clamp-to-edge samplers.
Other texture channels, transforms, extensions and incompatible samplers are
rejected. The atlas uses 8-bit RGBA. Convert any 16-bit PNG to 8-bit before
packing. Atlas and input images are subject to the native texture pixel and
memory budgets.

Set both `magFilter` and `minFilter` explicitly to nearest (9728) or linear
(9729). Omitted filters leave sampling up to the renderer, and mipmaps can
mix neighboring tiles, so the packer rejects both cases. If either filter is
linear, reserve at least one pixel of padding. The packer fills that padding
with copies of the nearest edge and corner texels to preserve clamp-to-edge
sampling. With two nearest filters, padding is optional and stays transparent.

For nearest filtering at the base level, the packer uses float32 source UVs
and float32 multiplication to identify each vertex's texel. It rejects a
mapping if the encoded UV cannot address that texel in the atlas with both
float32 and double precision multiplication. Interpolation across triangles
can still shift sampling boundaries. Review the result for the intended renderer.
