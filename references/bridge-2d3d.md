# 3D-to-2D sprite bridge: contracts and shared camera

This is the first part of the 3D-to-2D bridge ([issue #589](https://github.com/CompleteTech-Skills/creative-studio/issues/589)).
It decides how a rigged character or Model3D prop is framed for a 2D sprite
atlas: one orthographic camera size, one ground line and one pixel scale for
every state. It measures the real source but does not render, compose an atlas,
or approve artwork. Rendering is [#590](https://github.com/CompleteTech-Skills/creative-studio/issues/590) and
atlas compilation is [#591](https://github.com/CompleteTech-Skills/creative-studio/issues/591).

```bash
python -m pip install -r requirements-rig.txt
python scripts/bridge_2d3d.py capabilities
python scripts/bridge_2d3d.py plan --spec examples/bridge-2d3d/humanoid-game-npc.json --root .
```

`capabilities` needs no optional package. `plan` reads a rig with NumPy and
jsonschema only; a Model3D source also needs Pillow, because its own validator
decodes textures. Neither command imports the 2D engine. Results are JSON on
stdout. A failure prints a JSON error to stderr, with a code such as
`BRIDGE_STATE_MISMATCH`, and exits with status 2.

## The spec

`bridge-3d-to-2d-spec` ([schema](../profiles/bridge-3d-to-2d-spec.schema.json)) binds:

- **source:** a rig directory with its rig signature (`rig_sha256` in rig receipts),
  or a `model3d-asset` document with its canonical JSON hash (`document_sha256`
  from `model3d.py validate`). A Model3D source is static, so every clip is null.
- **profile:** the built-in `codex-v1` (null path) or any profile file, such as
  `states compile` output. The hash is the canonical JSON hash of the document as
  written; it is not the `profile_sha256` that the 2D engine computes after
  filling in defaults. `capabilities` prints the one for `codex-v1`.
- **states:** exactly the states of that profile, each with a clip (null means
  the neutral pose), a view and a root-motion policy.
- **framing:** `margin_px`, a margin in cell pixels, and the framing review.
- **output:** supersampling from 1 to 4 and the filter used to scale down.
- **provenance:** always `3d-rendered`. These frames are never `$imagegen` artwork.

Both record types carry an `id` and `version`, and may list `extensions`:
namespaced payload files, as in the Model3D records. The bridge checks their form
but does not read them.

Paths are portable and start at `--root`, or beside the spec without it.

## Views

Rigs face +Z. Azimuth says where the camera stands around +Y, and elevation
raises it, up to 90 degrees for a top-down view.

| View | Azimuth | Camera side | Character faces |
| --- | ---: | --- | --- |
| `front` | 0 | +Z | the viewer |
| `left_profile` | 90 | +X | screen left |
| `back` | 180 | -Z | away |
| `right_profile` | 270 | -X | screen right |

The `side` camera of `rig_render.py` stands on +X, so it shows the left profile.
A state with `directional` motion whose name ends in `-right` or `-left` is
rejected when its view shows the character facing any other way.

## Shared framing

Each clip is sampled on the deformed mesh at the frame times that the atlas
will use. A looping clip leaves out its end, which repeats the first frame.
The world box around all samples, plus the world origin, is projected into every
view. The largest scale that keeps all of it inside the margin becomes the only
scale. The origin is the ground pivot: it lands on the same pixel in every state,
and spare height goes above the character. Models should stand on the origin,
because distance from it counts as content.

`in-place` root motion subtracts horizontal travel in each frame, so a run does
not slide across its cell; jumps and crouches keep their height. A renderer must
add the planned `root_offset_m` to the model. `embedded` keeps the travel, and
the camera then widens to hold it.

The plan contains the bounds, viewport (orthographic size, pixels per meter,
pivot and clip planes), and per state the world-to-camera matrix, projected
pixel bounds and frame times. The camera uses the same Y-up, -Z-view convention
as `camera3d_math.py`; `camera3d_blender.py` converts it to Blender.

## Framing review

A spec starts with a `pending` review. `plan` then refuses with
`BRIDGE_FRAMING_UNREVIEWED` and prints the proposed bounds, viewport and
`framing_sha256`. After checking them, copy that hash into the review, name the
reviewer and set `approved`. The hash covers the measured bounds, rounded to a
micrometer, and everything in the spec except the review, so any later change
needs a new review (`BRIDGE_FRAMING_STALE`). This approves camera framing only.

## The receipt

`bridge-sprite-sheet-receipt` ([schema](../profiles/bridge-sprite-sheet-receipt.schema.json))
is what a renderer records with `build_receipt(plan, frame_hashes)`: sampled
times, view matrices, pixel bounds and one hash per generated frame, bound to the
spec, framing, source and profile. Its artwork review is always `pending`.
`validate_receipt` checks it against the spec and profile. It cannot see the
image files, so a valid receipt does not prove what they contain.

## Checks

```bash
python scripts/generate_schemas.py --check
python -m unittest discover -s tests -p 'test_rig_bridge_contracts.py' -v
python scripts/test_rig_gate.py compatibility
```

The example uses a synthetic engineering rig, and its approval is marked
`synthetic-test`. No person has reviewed it as artwork.
