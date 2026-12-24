# LOD tiers

`scripts/model3d_lod.py` writes a model at several levels of detail and measures how far
each reduced level lies from the source. LOD0 is the source geometry. By default LOD1 keeps
50% of the triangles and LOD2 20%.

```sh
python scripts/model3d_lod.py --file PART.glb --destination output/new-part-lods
```

It needs `requirements-rig.txt`, and Pillow for textured models. The input is a GLB, glTF
or OBJ file, or a packed `.blend` file. The destination must be new. It receives `lod0/`,
`lod1/`, `lod2/` and `lods.json`; the original file bytes stay in `lod0/source/`. The record
is also printed. Failures print a JSON error to stderr and exit with status 2.

From Python, `generate_lods(geometry, ratios=(.5, .2))` returns the levels and their
measurements, `export_lods` publishes them, and `split_normals_by_angle(mesh, angle_rad)`
rebuilds normals on its own.

## How a level is made

1. Vertices within `--weld-tolerance` (one micrometer) are merged, so STL-style facets with
   separate corners can simplify. A part never merges over more than a hundred-thousandth of
   its size. Different UV or color values at one position stay separate.
2. Quadric-error edge collapse removes the cheapest vertex next. A vertex always moves onto
   an existing neighbor, so every position, UV and color in a level also occurs in the source.
3. Normals are rebuilt last, and split where faces meet at more than `--crease-angle-deg`
   (35 degrees). The authored normals are not used.

These never change:

- Open boundaries. Meshes with different materials therefore still meet without cracks.
- Nonmanifold edges, vertices that join separate fans of triangles, and edges with
  conflicting winding. They are counted, not repaired.
- The layout of UV and color seams. Vertices can slide along a seam but not leave it.
  `--seam-weight` sets how strongly a seam also keeps its shape.

A collapse that would turn a face over, fold a UV chart, or join separate parts of the
surface is refused. A closed 2-manifold source therefore gives closed 2-manifold levels.
Every level starts again from the source, and ties are broken by vertex index, so the same
input gives the same result on one platform.

## When a level stops early

A level stops when no valid collapse is left, or when the next one would pass the error
limit: `--max-error-ratio`, 5% of each mesh's bounding-box diagonal by default. The level is
still written, with `target_met: false`. A 12-triangle box, for example, stays a box at
every level. Simple parts and meshes with many open edges often miss their target.

## Record

`lods.json` follows `profiles/model3d-lod.schema.json`; `model3d_lod_contracts.validate_lods`
also checks that its numbers agree. Paths are relative to the record. Lengths are in meters
and angles in radians. Each level lists its file with size and SHA-256, its counts, and the
same measurements for every mesh:

- `max_error_m` is the largest distance found between the two surfaces, searched in both
  directions, also inside triangles. `error_bound_m` is a proven upper limit for that
  distance. It is usually higher by up to 0.4% of the mesh diagonal, or 1% of the error,
  because the search stops there. The error limit is applied to `error_bound_m`.
- `watertight` means zero `boundary_edges`. `two_manifold` means zero `nonmanifold_edges`
  and `pinch_vertices`. All are measured after welding, so splits for UVs or normals do not
  count as open edges.
- `open_boundary_preserved` compares the open edges with those of the source, position by
  position.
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
- At most 500,000 triangles. Edge collapse runs in Python: a 200,000-triangle sphere takes
  about a minute.
- Self-intersections are not checked, and the error measures shape only. It says nothing
  about texture stretching or how a level looks.
- Measurements are taken before the file is written. The exporter then allows a relative
  coordinate change of up to 1e-3 of an edge, as for every Model3D export.
