# LOD tiers

`scripts/model3d_lod.py` writes a model at several levels of detail and measures how far
each reduced level lies from the source. LOD0 is the source geometry. By default LOD1 targets
50% of the triangles and LOD2 20%.

```sh
python scripts/model3d_lod.py --file PART.glb --destination output/new-part-lods
```

It needs `requirements-rig.txt`, and Pillow for textured models. The input is a GLB, glTF
or OBJ file, or a packed `.blend` file. The destination must be new. It receives `lod0/`,
`lod1/`, `lod2/` and `lods.json`; the original file bytes stay in `lod0/source/`. The record
is also printed. Failures print a JSON error to stderr and exit with status 2.

From Python, `generate_lods(geometry, ratios=(.5, .2))` returns the levels and their
measurements, `export_lods` publishes them, and `model3d_lod.split_normals_by_angle(mesh, angle_rad)`
rebuilds normals on its own. The normal helper also refuses morph targets and tangents.
LOD0 shares the input geometry. If you edit the source or a level, generate the chain
again before export. Before writing files, export checks the measurements, mesh buffers
and identity, materials, textures, samplers, image metadata and bytes, and glTF extensions.

## How a level is made

1. Exactly coincident corners share a position. For STL-style facets, nearby corners
   can also join if they form one closed fan without closing a triangle or moving a
   remaining border. Shared border positions stay fixed. Joins that flatten
   or reverse a valid face are refused. The distance limit is the smaller of `--weld-tolerance` (one
   micrometer by default) and a hundred-thousandth of the mesh diagonal. Use zero for exact joins.
   Positive tolerances below 2⁻⁶⁸ times the mesh diagonal are refused. Different
   UV or color values at one position stay separate.
2. Quadric-error edge collapse removes the cheapest vertex next. A vertex always moves onto
   an existing neighbor, so every position, UV and color in a level also occurs in the source.
   A collapse cannot add an edge between two shared border positions or flatten a
   three-face cap onto a fully shared triangular rim. This keeps two materials
   from creating the same diagonal or face.
3. Normals are rebuilt last, and split where faces meet at more than `--crease-angle-deg`
   (35 degrees). Zero-area faces get separate fallback normals and cannot smooth
   a crease. The authored normals are not used.

These never change:

- Open boundaries after facet stitching. The collapse step keeps material borders fixed.
- Nonmanifold edges, vertices that join separate fans of triangles, and edges with
  conflicting winding. They are counted, not repaired.
- The connections of UV and color seams. A vertex with two seam branches in a channel
  can slide only along that seam when the collapse preserves its split. A single tip
  can move within the same chart interior in its channel. Junctions with more than two
  branches in a channel stay fixed, even when separate sectors reuse the same values.
  `--seam-weight` sets how strongly a seam also keeps its shape.

A collapse that would turn a face over, fold a UV chart, or join separate parts of the
surface is refused. A closed 2-manifold source therefore gives closed 2-manifold levels.
Every level starts again from the source, and ties are broken by vertex index, so the same
input gives the same result on one platform.

## When a level stops early

The search stops at the target or when its queue runs out of candidates. A rejected
edge gets another chance only if a later collapse queues it again. A change to its
surroundings alone can leave a valid edge untried.

The quadric cost estimates error. After each attempt the simplifier measures the whole
mesh against the source. If the bound exceeds `--max-error-ratio` (5% of that mesh's
bounding-box diagonal by default), it retries from the source with a tighter estimate.
Only positions referenced by the mesh's triangles count toward its diagonal or
participate in welding. LOD0 keeps the full source buffers.
If even the final attempt exceeds the limit, generation fails.

If a retry would give a mesh more triangles than the preceding level, the previous mesh
and its measurements carry forward. Each mesh can still miss its new target. The record
then shows `target_met: false`. A 12-triangle box, for example, stays a box at every level.

## Record

`lods.json` follows `profiles/model3d-lod.schema.json`; `model3d_lod_contracts.validate_lods`
also checks that its numbers agree. Paths are relative to the record. Lengths are in meters
and angles in radians. Each level lists its file with size and SHA-256, its counts, and the
same measurements for every mesh:

- `max_error_m` is the largest distance found between the two surfaces, searched in both
  directions, also inside triangles. Weld distances and surface errors use coordinates
  in meters, independent of the simplifier's unit scale. `error_bound_m` is a proven
  upper limit for that distance. It includes a rounding allowance for distance calculations
  and triangle subdivision, so it can be positive even when the measured error is zero.
  The search usually stops within 0.4% of the mesh diagonal or 1% of the error.
  The error limit is applied to `error_bound_m`.
- `watertight` means zero `boundary_edges`. `two_manifold` means zero `nonmanifold_edges`
  and `pinch_vertices`. Each level is measured with exactly coincident corners
  joined, so splits for UVs or normals do not count as open edges.
- `open_boundary_preserved` compares the open edges with those of the source, position by
  position. Stitching gaps between nearly coincident facets can make this false even
  when all remaining borders stay fixed.
- `target_met` means that a mesh has at most its share of triangles, rounded up.

`source` is null when the geometry did not come from a file, and `settings.seam_weight` is
null for the Blender backend. `extensions` is an optional list of namespaced payload files.

## Blender backend

`--backend blender` runs Blender's Decimate modifier in one headless process per level
instead. Set `HATCH_BLENDER` or `--blender` to the Blender file. Decimate places new
vertices freely, so curved shapes usually have a smaller error, but boundaries, seams and
manifold edges are not guaranteed; the record shows what was measured. A result past the
error limit is refused.

## Limits

- Morph targets, tangents, skins and animation are refused, not dropped silently.
- Each triangle must have three distinct positions, even when its corners use
  different vertex indices. A repeated position would make edge counts ambiguous.
- A mesh with a second UV set (`TEXCOORD_1`) must also have `TEXCOORD_0`.
- Referenced positions, UVs and colors must be exactly representable as 64-bit floats.
  This matters for Python inputs with large integers or extended-precision values.
- At most 500,000 source triangles. The default vertex limit is 1,000,000 per level,
  so a source with three separate vertices per triangle fits at most 333,333 triangles.
  The source estimate of 3,500 bytes per triangle plus 600 bytes per vertex must also
  fit the default 2 GiB memory budget. For example, 500,000 triangles and 900,000
  vertices exceed it.
- Self-intersections are not checked. When the surface error exceeds a thin wall's
  thickness, its sides can cross while `watertight` and `two_manifold` remain true.
  These flags measure connectivity. The error measures shape, excluding texture stretching.
- Measurements are taken before the file is written. The exporter then allows a relative
  coordinate change of up to 1e-3 of an edge. Export fails if rounding changes
  which corners coincide exactly or merges distinct UV or color values at a shared
  position, including across different meshes. Export also fails if a triangle
  with nonzero UV area flattens or reverses in either decoded UV set.
