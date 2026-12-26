# NLA curve and timeline contracts

Two strict, versioned records describe nonlinear animation: a scalar Bezier F-curve and a
timeline of clip strips on ordered tracks. This foundation validates them. It does not
sample a curve, blend strips, resolve a clip, or read or write glTF or Blender data.

```sh
python scripts/nla_animation.py capabilities
python scripts/nla_animation.py validate --file examples/nla/walk-wave.timeline.json
```

`capabilities` needs only the Python standard library. `validate` needs Pillow and
`requirements-rig.txt`. It checks one document on its own, so it reports
`clips_resolved: false` and `payloads_verified: false`. Failures print a JSON error to
stderr and exit with status 2.

Definitions live in `scripts/nla_contracts.py`. `python scripts/generate_schemas.py`
writes `profiles/nla-fcurve.schema.json` and `profiles/nla-timeline.schema.json`, and CI
runs it with `--check`. Either record may carry `extensions`, a list of namespaced payload
files as in the Model3D records. Their paths are checked, their bytes are not read.

Frames may be fractional or negative, up to 10,000,000 either way. Values stay within
+/-1e9. Frames closer than one subframe tick (1/1,000,000 frame) count as equal.

## `nla-fcurve`

Each keyframe has a `frame`, a `value`, a `handle_mode` and two handles. A handle is an
absolute `{frame, value}` point, not an offset from its key.

| `handle_mode` | Handles |
| --- | --- |
| `AUTO_CLAMPED` | Both null. The evaluator computes a smooth handle that does not overshoot. |
| `VECTOR` | Both null. The evaluator points each handle at the neighboring key. |
| `FREE` | Both given, independent of each other. |
| `ALIGNED` | Both given, on one straight line through the key. Their lengths may differ. |

Beyond the schema:

- Keyframes are in increasing order, more than one tick apart.
- A given left handle lies between the previous key and its own key in time, and a right
  handle between its own key and the next. Time then never runs backward along a segment,
  so the curve has one value per frame. The outer handles of the first and last key shape
  no segment.
- `extrapolation_before` and `extrapolation_after` are `HOLD`, `CYCLE`, `CYCLE_OFFSET`
  (each cycle starts where the last one ended) or `PING_PONG`. Anything but `HOLD` needs
  at least two keyframes.

## `nla-timeline`

`fps` is a rational rate within 0.001 to 1000. `tracks` run from bottom to top, and each
holds strips in any order.

| Strip field | Meaning |
| --- | --- |
| `clip_id` | The clip to play. Whether it exists is not checked. |
| `start_frame`, `end_frame` | The timeline interval. It must be longer than one tick. |
| `scale` | Timeline frames per clip frame, 0.001 to 1000. A scale of 2 plays at half speed. |
| `repeat` | How many times the clip plays. It may be fractional. |
| `blend_in_frames`, `blend_out_frames` | Fade lengths in timeline frames. Together they fit inside the strip. |
| `blend_mode` | `REPLACE`, `ADD` or `MULTIPLY`, applied to the tracks below. |
| `influence` | Strip weight from 0 to 1. |
| `muted` | A muted strip contributes nothing. |

The record does not hold clip lengths, so validation cannot tell whether
`scale` x `repeat` x clip length matches the interval.

Strips on one track may overlap only as a crossfade. The later strip starts and ends after
the earlier one, both use the same blend mode, and the earlier blend-out and the later
blend-in each cover the whole overlap. Their fade weights then never add up to more than 1.
Any other overlap leaves the weights in conflict and is rejected; put those strips on
separate tracks. Muted strips are ignored by this check, so an alternative take can stay
in place, but unmuting it can make the timeline invalid.
