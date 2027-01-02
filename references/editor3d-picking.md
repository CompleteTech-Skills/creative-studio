# Editor3D triangle-mesh picking

`scripts/editor3d_pick.py` connects raster pixel clicks to
`editor3d_selection.select` for admitted triangle meshes using
`camera3d_math.screen_ray` and the current evaluated camera matrices.

## Coordinate conventions

- **World space:** canonical right-handed, Y-up, meters, XYZW quaternions
  (`rig_contracts.COORDINATES`).
- **Camera space:** right-handed, `+X` right, `+Y` up, `-Z` forward. The
  camera's evaluated `view_matrix` must invert its rigid `world_matrix`.
- **Raster pixels:** origin `(0, 0)` at the top-left corner, `+X` right,
  `+Y` down. `width` and `height` are exact integers in `1..16384`. Pixels
  must lie within `[0, width] x [0, height]`.
- **Normalized device coordinates (NDC):** `[-1, 1]^3`, with `z = -1` at the
  near clip plane and `z = +1` at the far clip plane.
- **Transform rule:** each mesh binding declares `positions_space`:
  - `'local'` requires a finite 4x4 affine `world_matrix` (bottom row
    `[0, 0, 0, 1]`), which is applied **exactly once** to transform vertices
    into world space.
  - `'world'` forbids `world_matrix`, preventing double transformation of
    already-evaluated world positions.

## Clipping, visibility, and tie breaking

- Rays are constructed from `camera3d_math.screen_ray(pixel, world_matrix,
  projection_matrix, width, height)`. The clipping interval is `[0, t_max]`
  where `t_max = ||unproject(pixel, 1, ...) - origin||`.
- When `near_clip_m` and `far_clip_m` are supplied on the camera dictionary,
  both must satisfy `0 < near_clip_m < far_clip_m` and match the unprojected
  near/far depths of the evaluated camera matrices.
- Intersections use double-sided vectorized Möller–Trumbore ray-triangle
  tests. Hits outside the clipping interval are ignored.
- Hidden bindings (`visible=False`) are excluded before intersection testing.
- Visible nonselectable nodes still participate in occlusion: if the nearest
  visible hit belongs to a node with `selectable=False`, nothing behind it is
  selected and the result is an explicit miss with
  `miss_reason="nonselectable"` and `blocked_by_node=<node_id>`.
- Equal-distance ties (within `1e-9` meters) break deterministically by
  `(editor_node_id, native_node_id, mesh_id, triangle_index)` in
  `pick_and_select` (and `(native_node_id, mesh_id, triangle_index)` in
  `pick_triangles`).

## Selection behavior and results

`pick_and_select` validates the active project/scene/node/session snapshot via
`editor3d_contracts.validate_runtime_state` and applies one of `'replace'`,
`'add'`, or `'toggle'` through `editor3d_selection.select`:

- **Hit on a selectable node:** returns `status="hit"`, `hit=True`,
  `selected_node`, `native_node_id`, `mesh_id`, `triangle_index`,
  `hit_point`, `distance_m`, `operation`, and the updated `session`.
- **Miss (`no-hit` or `nonselectable`):** returns `status="miss"`,
  `hit=False`, `miss_reason`, `selected_node=None`, `blocked_by_node`,
  `hit_point=None`, `triangle_index=None`, `distance_m=None`,
  `native_node_id=None`, `mesh_id=None`, `operation`, and a validated
  `session` (cleared for `'replace'`, unchanged for `'add'`/`'toggle'`).

## Budgets and binding validation

- Default limits: `MAX_CANDIDATES = 256`, `MAX_VERTICES_PER_MESH = 200_000`,
  `MAX_TRIANGLES_PER_MESH = 200_000`, `MAX_TOTAL_TRIANGLES = 500_000`.
- Strict validation rejects unknown binding fields, non-finite positions,
  boolean/float or out-of-range triangle indices, duplicate
  `(native_node_id, mesh_id)` pairs, mismatched `geometry_sha256` digests,
  foreign or stale snapshot fields (`project_id`, `scene_id`,
  `base_revision`, `base_project_sha256`), and active-scene nodes whose
  `node_type` is not in `{'mesh', 'primitive', 'instance', 'character'}`.

## Exclusions

- Bone handles are excluded (`node_type='bone'` bindings are rejected).
- No general spatial acceleration index (BVH, octree, etc.) is included.
- No browser viewport UI or client-side event handling is included.
