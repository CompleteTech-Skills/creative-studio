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
`available: false`. Its `limits` describe legacy requests; `record_limits` describes
the file-bound records below.

`validate` needs `requirements-rig.txt`. It reads `--file` as a local regular file (which may
be a symbolic link to one). For the file-bound records below it checks the size and SHA-256
of every file the record declares, using portable paths without symbolic links. This includes
the cage and extension files named in a displacement record's subdivision spec. All declared
paths use the same `--root`, which defaults to the top-level record's directory. Repeated paths
must agree on size and hash and count once toward the 1 GiB total. The command does not decode
geometry, so it reports `geometry_inspected: false`.
Failures print a JSON error to stderr and exit with status 2.

Definitions live in `scripts/subd_retopo_contracts.py`. `python scripts/generate_schemas.py`
writes the matching files in `profiles/`, and CI runs it with `--check`. Lengths are in
meters. Every field is required except `extensions`, a list of namespaced payload files as
in the Model3D records. `validate` checks those files but does not interpret them.

Earlier v1 requests also validate. A subdivision request uses `max_output_polygons`
and a displacement request uses `base_cage_ref`, `sculpt_ref`, `encoding` and `scale`.
These requests have a 1 MiB record limit. For them, `validate` checks the request fields
and reports `references_verified: false`. A file-bound displacement spec requires a
file-bound subdivision spec.

## Subdivision spec

- `cage` names the cage file and its `vertices`, `edges`, `faces` and `face_corners`, the
  sum of the corners of all faces. The cage must be manifold, may be open, and uses every
  vertex. Creases refer to its vertices by index from 0. Both cages and reports
  count one edge per distinct pair of endpoints. Each face is a simple polygon
  with no repeated vertex.
- `level` is 1 to 5 and sets the number of refinement steps.
- `limit_surface` selects positions at that level. With `false`, use the refined vertices.
  With `true`, evaluate their exact Catmull-Clark limit positions. The connectivity stays
  the same. Blender approximates the limit, so state the modifier's `quality` setting
  when comparing results, especially for creased edges.
- `boundary` controls the positions of vertices on open borders. `edge_only` smooths
  along the border, including corners. `edge_and_corner` holds corners with a single
  incident face in place. These map to OpenUSD `interpolateBoundary` values `edgeOnly`
  and `edgeAndCorner`, respectively, and Blender `boundary_smooth` values `ALL` and
  `PRESERVE_CORNERS`.
- `edge_creases` lists `vertices`, the two ends with the lower index first, and `weight`.
  `vertex_creases` lists `vertex` and `weight`. Neither list may repeat an item. An edge or
  vertex that is not listed is smooth.
- `limits` caps the output `faces` and `vertices` and the operation's `memory_bytes`.
  No value may exceed the ceilings that `capabilities` prints.
- `uv_boundary` controls UV interpolation separately on each island. The following
  table gives the equivalent OpenUSD and Blender settings.

| `uv_boundary` | UV interpolation | OpenUSD `faceVaryingLinearInterpolation` | Blender `uv_smooth` |
| --- | --- | --- | --- |
| `none` | Keep cage UVs fixed and linearly average new edge and face UVs | `all` | `NONE` |
| `edge_only` | Smooth along the island outline, including corners | `none` | `ALL` |
| `edge_and_corner` | Smooth along the outline and keep island corners fixed | `cornersOnly` | `PRESERVE_CORNERS` |

OpenUSD's `none` allows full smoothing. Here `none` disables UV smoothing.
In both smoothing modes, UVs stay sharp wherever a crease or `boundary` keeps the mesh sharp.

A `weight` runs from 0, smooth, to 1, sharp at every level. It is Blender's crease scale,
not the sharpness of OpenSubdiv and OpenUSD, which runs from 0 to 10 and drops by 1 at
each level. `crease_sharpness` converts with `10 * weight * weight`, as Blender does. In
Blender 4.5.3 the weight is the value of the mesh attribute `crease_edge` or
`crease_vert`; `MeshEdge.crease` no longer exists. A weight of 0.5 is therefore sharpness
2.5, fully sharp for two levels and partly for the third.

`subdivided_counts` gives the exact result size. The first level makes one quad for each
face corner, and each later level multiplies the faces by four. A cube at level 2 has 96
faces and 98 vertices. Its minimum storage is 2,712 bytes, allowing 12 bytes per vertex
(three float32 coordinates) and 16 per quad (four uint32 indices). If these counts or
minimum storage exceed the budget, validation fails with `MODEL3D_TOPOLOGY_LIMIT` before
mesh allocation. The operation must enforce `memory_bytes` throughout the run, including
temporary storage and attributes.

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
  is no interior vertex. Both run from 0 to 1 and must match the fractions from
  the counts to within an absolute tolerance of 1e-9.
- `signed_volume_m3` is the enclosed volume, or null when not measured. Only a closed,
  manifold, consistently wound mesh has one. To record how much volume a subdivision or a
  retopology loses, audit both meshes and compare.

The record sets no quality threshold. A caller decides which ratios are good enough.

## Displacement spec

- `base_cage` and `sculpt` are the two meshes. `surface` is the subdivision spec that sets
  the shape and refinement of the base. `validate` reads it and refuses one made for another
  cage.
- `channels` is `height`, one value along the surface normal, or `vector`, three values.
- `space` is `tangent` or `object`. A height is always `tangent`.
  For a `tangent` vector, read RGB in Blender Vector Displacement order using the cage's
  first UV set. Red follows the tangent (+U), green the surface normal and blue the
  bitangent toward increasing V (up in the image). For an `object` vector, RGB follows
  the X, Y and Z axes of the cage file, respectively.
- `bit_depth` is `float32_exr` or `uint16_png`. PNG values are divided by 65535.
- `scale_m` and `midlevel` turn a stored value into meters:
  `displacement = (value - midlevel) * scale_m`. Float maps store signed values, so their
  `midlevel` is 0. Use 0.5 in a PNG that needs both directions.
- `image` sets the `width` and `height` in pixels and `margin_px`, the dilation around each
  UV island. Uncompressed pixels must fit within 256 MiB regardless of compression.
  Multiply width by height, by one channel for height or three for vectors, and by
  four bytes per value for EXR or two for PNG.

Validation checks necessary relationships among the counts, such as whether there are
enough distinct edges to support the reported valences. Some allocation checks use a
bounded search; when its work or memory limit is reached, validation falls back to
the necessary bounds already checked. It cannot prove that a mesh
with all the stated properties exists, that a count is correct or that an operation ran.
