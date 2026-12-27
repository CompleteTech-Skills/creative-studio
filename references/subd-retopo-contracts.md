# Subdivision, retopology and displacement contracts

Three strict, versioned records describe work on a control cage:

- `subd-surface-spec`: how to subdivide a cage with Catmull-Clark rules.
- `quad-retopo-report`: what was counted on a quad mesh, or on a mesh that was only audited.
- `multires-displacement-spec`: how to bake a sculpt into a map over the subdivided cage.

This foundation only validates records. No subdivision, retopology or bake runs yet, and
nothing here reads or changes a mesh.

```sh
python scripts/subd_retopo.py capabilities
python scripts/subd_retopo.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the operations, all with
`available: false`, and the limits.

`validate` needs `requirements-rig.txt`. It checks one record, then the size and SHA-256
of every file the record declares. Paths are relative to `--root`, which defaults to the
record's directory. It does not decode geometry, so it reports `geometry_inspected: false`.
Failures print a JSON error to stderr and exit with status 2.

Definitions live in `scripts/subd_retopo_contracts.py`. `python scripts/generate_schemas.py`
writes the matching files in `profiles/`, and CI runs it with `--check`. Lengths are in
meters. Every field is required except `extensions`, a list of namespaced payload files as
in the Model3D records. `validate` checks those files but does not interpret them.

## Subdivision spec

- `cage` names the cage file and its `vertices`, `edges`, `faces` and `face_corners`, the
  sum of the corners of all faces. The cage must be manifold, may be open, and uses every
  vertex. Creases refer to its vertices by index from 0.
- `level` is 1 to 5.
- `edge_creases` lists `vertices`, the two ends with the lower index first, and `weight`.
  `vertex_creases` lists `vertex` and `weight`. Neither list may repeat an item. An edge or
  vertex that is not listed is smooth.
- `uv_boundary` uses the OpenSubdiv names for the edge of a UV island. `edge_only` keeps
  the outline on its own curve, `edge_and_corner` also keeps the corners of the outline in
  place, and `none` applies neither rule.
- `limits` caps the `faces`, `vertices` and `memory_bytes` of the result. No value may
  exceed the ceilings that `capabilities` prints.

A `weight` runs from 0, smooth, to 1, sharp at every level. It is Blender's crease scale,
not the sharpness of OpenSubdiv and OpenUSD, which runs from 0 to 10 and drops by 1 at
each level. `crease_sharpness` converts with `10 * weight * weight`, as Blender does. In
Blender 4.5.3 the weight is the value of the mesh attribute `crease_edge` or
`crease_vert`; `MeshEdge.crease` no longer exists. A weight of 0.5 is therefore sharpness
2.5, fully sharp for two levels and partly for the third.

`subdivided_counts` gives the exact result size. The first level makes one quad for each
face corner, and each later level multiplies the faces by four. A cube at level 2 has 96
faces and 98 vertices. A spec that exceeds its budget fails with `MODEL3D_TOPOLOGY_LIMIT`
before anything is allocated.

## Retopology report

A report binds `source` and `output` by path, size and SHA-256 and names the tools used.
`target_faces` is the requested face count. Null means that the run only audited `source`:
`output` is then null too, and `result` describes the source. `symmetry_axis` is the
requested mirror axis, or null for none. `preserve_sharp` says whether the run was asked to
keep sharp edges, and is null for an audit. A `failed` run has no `output` and no `result`.

`result` holds these values, which must agree with one another:

- `triangles`, `quads` and `ngons`, the faces with three, four and more corners, and
  `face_corners`, their sum of corners.
- `boundary_edges` have one side and `non_manifold_edges` more than two.
- `interior_vertices` touch neither kind of edge. In a closed manifold mesh that is every
  vertex.
- `interior_valence4_vertices` are the interior vertices with four edges.
  `singularity_poles` are the other interior vertices.
- `quad_ratio` is quads divided by all faces. `interior_valence4_ratio` is null when there
  is no interior vertex. Both run from 0 to 1.
- `signed_volume_m3` is the enclosed volume, or null when not measured. Only a closed,
  manifold, consistently wound mesh has one. To record how much volume a subdivision or a
  retopology loses, audit both meshes and compare.

The record sets no quality threshold. A caller decides which ratios are good enough.

## Displacement spec

- `base_cage` and `sculpt` are the two meshes. `surface` is the subdivision spec that sets
  the level and creases of the base. `validate` reads it and refuses one made for another
  cage.
- `channels` is `height`, one value along the surface normal, or `vector`, three values.
- `space` is `tangent` or `object`. A height is always `tangent`.
- `bit_depth` is `float32_exr` or `uint16_png`. PNG values are divided by 65535.
- `scale_m` and `midlevel` turn a stored value into meters:
  `displacement = (value - midlevel) * scale_m`. Float maps store signed values, so their
  `midlevel` is 0. Use 0.5 in a PNG that needs both directions.
- `image` sets the `width` and `height` in pixels and `margin_px`, the dilation around each
  UV island.

A valid record is a consistent claim. It does not prove that an operation ran or that a
count is correct.
