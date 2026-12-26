# Procedural walk, trot and tripod gaits

`scripts/rig_procedural_gait.py` turns a path on the ground into an animation clip
for a four- or six-legged rig. It needs a rig fitted with the `quadruped` or
`winged-creature` template (or one with the same leg roles) and skin weights, and
the packages in `requirements-rig.txt`.

```bash
python scripts/rig_procedural_gait.py --run-dir output/fox --request gait.json --destination clip.json
python scripts/rig.py animate --run-dir output/fox --file clip.json
```

```json
{"id": "hill-trot", "gait": "trot", "path_m": [[0, 0], [0, 1.5], [0.6, 2.8]]}
```

The first command prints what it used and measured, or an error on stderr with exit
code 2. From Python, `generate_gait(rig, id, path_m, ...)` returns `clip`, `contacts`
and `metrics`.

## Request

| Field | Meaning | Default |
| --- | --- | --- |
| `id`, `path_m` | Clip ID, and the `[x, z]` points the root bone walks through, in meters | required |
| `gait` | `walk`, `trot` or `tripod` (six legs only) | `walk` |
| `terrain` | Ground height grid: `width_m`, `depth_m` and square `heights_m` rows, centered on the origin like `Heightfield` | flat, y = 0 |
| `speed_mps`, `cycle_s` | Speed, and the time from one landing of a foot to its next | from the leg height |
| `duty` | Part of the cycle a foot stays on the ground, 0.2 to 0.9 | walk 0.7, others 0.5 |
| `lift_m` | How high a foot rises above the ground it crosses | from the leg height |
| `fps` | Keys per second | 24 |
| `loop` | Fit whole cycles so that the clip repeats | false |

In Python, `terrain` is any function `y(x, z)` or a `scene3d_terrain.Heightfield`.
It must reach about one stride and one body length past both ends of the path.
Speed, cycle and duty are rounded to whole frames; `metrics` has the values used.

| Gait | Landing order |
| --- | --- |
| `walk` | Rear, (middle,) front on the left, then the same on the right |
| `trot` | Diagonal pairs; each middle leg lands with the opposite front leg |
| `tripod` | Front and rear of one side with the middle of the other |

## What the motion does

- Each foot has one fixed target per stance. It turns with the path, lies along the
  ground, and rests on its lowest skinned vertex.
- Between stances the foot follows a cycloid above the highest terrain in its way. On
  uneven ground it lifts straight up first and comes straight down last.
- The root bone stays on the path. The first bone shared by all legs (the pelvis in
  the templates) crouches just enough to bring every foothold within reach, and
  tilts with the ground under the feet.
- `foot_contact` and `foot_release` events mark each landing and lift-off inside the
  clip. A foot that is already down at time 0 has no landing event.

The finished channels are measured three times between every two keys. A clip is
refused when a planted ankle is more than 2 mm off (`GAIT_SLIP`) or a foot is below
the ground (`GAIT_GROUND`). `foot_gap_m` is how far the feet are held above the
ground to allow for the sag between keys, at most 2 mm. Footholds out of reach give
`GAIT_REACH`. A trot at its default speed needs about 24 fps on smooth ground, and
can need 48 on steps higher than a tenth of the leg.

## Limits

- The clip lists no `contacts`. The contact solver aims knees at the pole's rest
  position, which stays at the start of the path, so knees would bend backwards once
  the character has walked past it. The solved legs are in the keys instead. The
  records are returned as `contacts` for tools that need the stance times and targets.
- The clip starts and ends at full speed. There is no start, stop, gallop, or turn on
  the spot, and a path that doubles back within one body length is refused.
- Spine, head, tail and wings keep their rest pose. Layer other motion with
  `blend_poses`, but not on the bones between the root and the feet.
- The ground is only checked under the foot's vertices. A spike thinner than the
  space between them can be missed, and legs and body are not checked at all.
- The measurements say nothing about whether the motion looks natural.
