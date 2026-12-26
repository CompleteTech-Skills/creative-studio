# 2D vector puppet clip contract

A `vector-puppet-clip` is a strict, versioned record of keyframes that move the bones and
shape keys of one `vector-puppet-rig`. A player and a Lottie exporter read the same file and
must reach the same pose. This foundation validates the record. It does not sample a curve,
morph a path or write a Lottie file.

```sh
python scripts/vector_clip2d.py capabilities
python scripts/vector_clip2d.py validate --file examples/vector-rig2d/mascot-wave.clip.json
python scripts/vector_clip2d.py validate --file CLIP.json --rig RIG.json
```

With `--rig`, the clip must name that rig's `id`, and every bone and shape key it drives must
exist there. Only the rig's kind and IDs are read, so the result reports
`rig_contract_valid: null`: validate the rig on its own as well.

`capabilities` needs only the Python standard library. `validate` also needs `jsonschema`,
from `requirements-delivery.txt` or `requirements-rig.txt`. No numeric, image or 3D package is
used. Failures print a JSON error to stderr and exit with status 2. When an error identifies a location,
its `asset` is a JSON Pointer. The empty string identifies the document root. Errors omit
unknown field names, repeated keys, rejected values and the local path.

Definitions live in `scripts/vector_clip2d_contracts.py`. `python scripts/generate_schemas.py`
writes `profiles/vector-puppet-clip.schema.json`, and CI runs it with `--check`. A clip may
carry `extensions`, a list of namespaced payload files as in the Model3D records. Every other
field is required.

## Time

| Field | Meaning |
| --- | --- |
| `rig` | The `id` of the rig the clip was made for. |
| `fps` | A rational rate from 0.001 to 1000, such as 30000/1001, with both terms written as integers. |
| `duration_frames` | A whole number of frames. The clip shows frames 0 to `duration_frames - 1`. |

A key's `frame` may be fractional. To get Animation3D ticks, read the frame as an IEEE 754
binary64 number and multiply by 1,000,000 in binary64. Round the product to the nearest
integer with ties to even. For example, frames 0.0000005, 0.000001 and 0.0000015 map to
ticks 0, 1 and 2. Each track's ticks must be strictly increasing.

The end is exclusive, but a key may sit exactly on it. That key is never shown. It shapes the
last segment, so a loop can end on the value it starts from.

## Tracks

A track drives one `property` of one `target`, and no two tracks drive the same one. The
property says which of the rig's lists holds the target, so a bone and a shape key may share
an ID.

| `property` | `target` | Value | At rest |
| --- | --- | --- | --- |
| `translation` | bone | `[x, y]` in SVG user units, each within +/-1,000,000 | `[0, 0]` |
| `rotation` | bone | Degrees, within +/-360,000 | `0` |
| `scale` | bone | `[x, y]` factors, each within +/-1,000 | `[1, 1]` |
| `opacity` | bone | 0 to 1 | `1` |
| `weight` | shape key | 0 to 1 | `0` |

A property without a track stays at rest, so a clip with no tracks is the rest pose. Values
are absolute, not added to an earlier pose. Before its first key a track has that key's value,
and after its last key it keeps that one.

A scale of 0 is allowed and hides the artwork, as in a pop-in. A negative scale mirrors it.

## Easing

Each key describes the segment from itself to the next key. The last key has none, so its
`easing` and both handles are null.

| `easing` | Between the two keys |
| --- | --- |
| `hold` | The value stays, and jumps on the next key's frame. |
| `linear` | The value changes evenly. |
| `cubic-bezier` | The curve below. Both handles are given; for the other modes both are null. |

The names are those of `easing_modes` in `lottie-export-profile`. A handle is a point
`{time, value}` in a square where the key is (0, 0) and the next key is (1, 1). `handle_out`
leaves the key and `handle_in` arrives at the next one, as in CSS
`cubic-bezier(out.time, out.value, in.time, in.value)`. For a time `x`, solve the curve's time
for its parameter, take the curve's value `y` there, and the property is
`value + y * (next value - value)`.

- `time` is from 0 to 1, so time never runs backward along a segment.
- `value` may leave 0 to 1 to overshoot. Validation checks the curve at the endpoints
  and at each turning point. Each property component must stay in range, allowing one
  billionth of its range for rounding. Readers clamp that last rounding error.
- Handles are shares of their segment. Changing the frame rate or stretching the clip moves
  the keys and leaves the handles as they are.
- Both axes of `translation` and `scale` share one curve, so a translation runs along a
  straight line between two keys. An arc needs keys along it.

## Converting an `nla-fcurve`

For each segment, use the starting key's `handle_right` for `handle_out` and the **next**
key's `handle_left` for `handle_in`. Store both on the starting clip key. Convert each
absolute point `(f, v)` using the same start `(f0, v0)` and end `(f1, v1)`.

- `time = (f - f0) / (f1 - f0)`
- `value = (v - v0) / (v1 - v0)`

For example, a rotation goes from 30 degrees at frame 10 to 10 degrees at frame 30.
With the first key's right handle at (15, 25) and the second key's left handle at
(26, 12), the first clip key is

```json
{"frame": 10, "value": 30, "easing": "cubic-bezier",
 "handle_out": {"time": 0.25, "value": 0.25},
 "handle_in": {"time": 0.8, "value": 0.9}}
```

Some segments need adjustment before conversion.

- Compute null `AUTO_CLAMPED` and `VECTOR` handles first.
- For equal endpoint values, use linear easing for a constant segment. Split a bump
  at its turning points before dividing by the change in value.
- Clamp time shares to [0, 1] only if a change in motion is acceptable. Value shares
  outside [-1,000, 1,000], negative key frames and repeating extrapolation have no
  direct counterpart.
- X and Y curves need matching key frames and easing to share a `translation` or
  `scale` track.
- Going back to `nla-fcurve`, `hold` has no direct counterpart.

## Pose

The pose `P` of a bone is `translate(translation) x rotate(rotation) x scale(scale)`, so scale
applies first. It acts about the bone's pivot, inside the rest matrix. The world matrix is

`parent world x matrix x translate(pivot) x P x translate(-pivot)`

- Translation is along the bone's own axes, after its rest `matrix`.
- Y points down, so a positive rotation is clockwise on screen, as in SVG and Lottie. Angles
  are not wrapped: from 0 to 720 is two full turns.
- Children inherit all three through the parent's world matrix.

`pose_matrix()` in the contract module returns `translate(pivot) x P x translate(-pivot)`. At
rest it is exactly the identity, and every bone keeps the rig's own world matrix.

`opacity` multiplies the fill and the stroke opacity of each path of that bone. As in Lottie,
child bones do not inherit it: to fade a limb, give each of its bones a track. It is not SVG
group opacity, so overlapping paths of a half-faded bone show through each other.

`weight` moves a path toward the target outline of the shape key. This record does not say how
two shape keys that move the same path at the same time combine.

## Writing a Lottie file

The pose maps onto Lottie's own transform without approximation. The anchor is the pivot, the
position is `pivot + translation`, the rotation stays in degrees and the scale is multiplied by
100. The opacity of a fill or stroke is its own times the bone's, times 100. The handles become
the key's `o` and `i`, with `time` as `x` and `value` as `y`, and `hold` is `h: 1`. The clip runs
from `ip: 0` to `op: duration_frames`. The rest `matrix` is not part of a clip.

A clip holds no size, layer names or allowed easing modes. Those are in a separate
`lottie-export-profile`, which an exporter takes as its own argument. Where its `fps` differs
from the clip's, multiply every frame by profile rate / clip rate to keep the length in seconds.
`validate` lists the `easing_modes` a clip uses, for comparison with those the profile allows.
