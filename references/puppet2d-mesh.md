# 2D puppet mesh deformation

[`puppet2d_mesh.py`](../scripts/puppet2d_mesh.py) bends one flat sprite with 2D bones. It triangulates the visible silhouette, gives each mesh vertex weights for up to four bones, moves the vertices and draws the textured triangles into a new transparent PNG. Use it for an elbow, tail or torso that has to curve. The [production renderer](production-rendering.md) still rotates rigid layers and does not call it.

Only Pillow is required; NumPy is not used.

## Bend a sprite

```bash
python scripts/puppet2d_mesh.py --sprite arm.png --rig arm-rig.json \
  --rotate forearm=45 --pad 30 --output work/arm-bent.png
```

```json
{"bones": [
  {"id": "upper", "head": [30, 50], "tail": [100, 50]},
  {"id": "forearm", "head": [100, 50], "tail": [170, 50], "parent": "upper"}
]}
```

- Bones are in source pixels, X right and Y down, in the pose the sprite was drawn in.
- `--rotate` turns a bone about its head, in degrees, clockwise on screen and relative to its parent. Repeat it for more bones.
- `--pad` adds transparent pixels on every side. The printed summary has `"clipped": true` when the posed mesh still leaves the canvas.
- Bones later in the list draw over earlier ones where a limb folds. Parents may come in any order.
- The output must be a new `.png` file. Review the result visually; a finished command says nothing about how the pose looks.

| Option | Default | Effect |
| --- | --- | --- |
| `--triangle-size` | 16 | Longest outline edge and interior grid spacing, in pixels. Smaller bends more smoothly and draws more slowly. |
| `--alpha-threshold` | 0 | Pixels at or below this alpha stay out of the mesh. Raise it for sprites with speckled alpha. |
| `--falloff` | 4 | 1 to 16. Higher keeps limbs stiffer and the bend tighter. |
| `--blend` | `linear` | `linear` is linear blend skinning, which pinches a sharp elbow. `dual-quaternion` keeps the limb's width there. |

## Use it from Python

`deform_sprite` does everything in one call. For several poses, mesh and bind once:

```python
mesh = build_mesh(image, triangle_size_px=12)
weights = bind_bones(mesh, bones)
for angle in range(0, 50, 5):
    vertices = deform_vertices(mesh, weights, pose_bones(bones, {"forearm": angle}))
    frame = render_mesh(image, mesh, vertices, order=draw_order(mesh, weights))
```

## What the mesh guarantees

- **Coverage:** every pixel above the alpha threshold is inside the mesh, which extends at most 1.5 pixels past them. Holes one or two pixels across are filled with mesh; their pixels stay transparent.
- **Connection:** pixels that touch only at a corner stay attached there. Separate parts stay separate, but a bone near two parts influences both, because weights use straight-line distance.
- **Rest pose:** without rotation, the output pixels equal the source pixels above the threshold.
- **Color:** each output pixel averages 16 nearest-pixel samples weighted by alpha, so edges gain no dark fringe and shared triangle edges leave no seam.

Input is limited to 2,000,000 pixels, 8,192 pixels per side, 128 bones, 20,000 vertices and 400,000 outline pixel edges. Anything beyond a limit, an empty sprite or a malformed rig fails with an error and writes nothing.
