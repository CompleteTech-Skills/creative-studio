# Collision proxies

`scripts/model3d_colliders.py` writes simple convex shapes that enclose a model, for use as
colliders in rigid-body physics. By default every connected surface gets its own convex hull.

```sh
python scripts/model3d_colliders.py --file PART.glb --destination output/new-part-colliders
```

It needs `requirements-rig.txt`, and Pillow for textured models. The input is a GLB, glTF
or OBJ file, or a packed `.blend` file. The destination must be new. It receives:

- `model/model.glb` (or `--format gltf` or `obj`): one mesh per proxy, with names that end
  in `_col`.
- `physics.json`: the same proxies as the `mass` and `colliders` fields of a dynamic
  `PhysicsBody` from `physics_contracts`.
- `colliders.json`: the record. It is also printed.

Failures print a JSON error to stderr and exit with status 2. From Python,
`generate_colliders(geometry)` returns the meshes and measurements, `export_colliders`
publishes them, and `physics_body` returns the physics fields.

## One proxy for what

| `--parts` | A proxy covers |
|---|---|
| `component` (default) | One connected surface. Surfaces of one object that share a corner point, within a micrometer, are one part. |
| `object` | One glTF node or OBJ object, with all its materials. |
| `model` | Everything. |

A model may have at most 64 proxies, the limit of one compound shape in the physics
contract. A model with more separate surfaces is refused; use `object` or `model`.

**A convex shape fills every hollow.** A ring becomes a disk, and an L-shaped bracket loses
its notch. Nothing splits one connected concave part into several hulls. To see how much was
filled, compare `volume` with `source_volume`, which is null for an open surface. Model such
a part as separate convex pieces when its hollow matters.

## Shapes

- `--shape hull` (default) is the convex hull. It is computed with exact integer arithmetic
  and needs no geometry library. The result is always closed, convex and wound outward, and
  has only true corner points: a finely divided box gives 8 vertices.
- `--shape obb` is an oriented box, flush with a face and an edge of the hull. It is the
  smallest such box found, tried on the 512 largest hull triangles.
- `--shape aabb` is the axis-aligned box.

A flat, thin or needle-like part has no usable volume. It is extended on both sides to
`--min-thickness` (0.1 millimeter) and marked `thickened`. Give a larger value when the
solver step needs one.

## Record

`colliders.json` follows `profiles/model3d-colliders.schema.json`;
`model3d_collider_contracts.validate_colliders` also checks that its numbers agree. Files
are bound by size and SHA-256. `source` names the input file and its hash; the file itself
is not copied. For each proxy, and for all together:

- `volume` in cubic meters, `mass_kg` for `--density` (1000 kg/m3 by default), and
  `center_of_mass` in model coordinates.
- `inertia_approx` in kg m2 about that center of mass, along the model axes. It is that of
  the solid proxy, not of the part. Proxies that overlap count twice.
- `boundary_edges` is always 0.
- `max_outside_m`: proxies use coordinates that a GLB stores exactly, so the input is first
  rounded to a fine grid. This is a proven limit for how far a corner of the source can lie
  outside its proxy: under a micrometer within 2 meters of the origin. It grows with
  that distance.

## Use in a physics world

Set the body's `mass` and `colliders` from `physics.json`, and its `transform` to that of
the model. The world needs a `geometry` asset whose ID is the record ID, and a physical
material with the ID given by `--material`. Several proxies become one `compound` shape.
Set `mass` to zero for a static or kinematic body.

This is contract data. The native Blender and PyBullet backends accept only one box or sphere
per body so far, so they refuse these shapes; see [physics backends](../physics-backends.md).

## Limits

- Models with a skeleton, animation or morph targets are refused, because a fixed proxy
  cannot follow them.
- Points that no triangle uses are ignored.
- A hull keeps all its corner points, so a dense round part gives a dense hull. A sphere
  with 20,000 points takes a few seconds and keeps them all. At most 100,000 are accepted.
  Use a box, or simplify the model first; see its record for the vertex counts.
- Coordinates must lie within 1000 kilometers of the origin.
