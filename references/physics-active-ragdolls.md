# Active ragdolls: limbs that react to a hit and recover

`scripts/physics_active_ragdoll.py` pushes the limbs of a rigged character with real impulses
while springs at the joints pull them back to an existing clip. The result is a new clip with
ordinary rotation keys, so playback, rendering and export need no solver. It uses NumPy only;
Blender is not involved, and PyBullet is optional.

```bash
python scripts/rig.py demo --archetype humanoid --fps 24 --destination output/hero
python scripts/physics_active_ragdoll.py validate --file examples/physics-3d/humanoid-shoulder-hit.json
python scripts/physics_active_ragdoll.py bake --file examples/physics-3d/humanoid-shoulder-hit.json \
  --run-dir output/hero --clip wave --destination output/wave-hit.json
python scripts/rig.py animate --run-dir output/hero --file output/wave-hit.json
```

`bake` reads the run and writes one new file; it never replaces a file or changes the run. The
new clip is named `wave.ragdoll` unless `--id` says otherwise. From Python, call
`bake_active_ragdoll(rig, clip, config)`, which returns `{clip, report}`. Errors are JSON on
stderr with exit status 2.

## The document

An `active-ragdoll-config` document has `schema_version`, `id`, `version`, `bones`, `impulses`,
an optional `extensions` list as in the Model3D records, and:

| Field | Meaning |
| --- | --- |
| `substeps` | Solver steps for each key frame, 1 to 64. `fps x substeps` sets the length of a step. |
| `gravity` | World-space vector in m/s², Y up. The springs must carry this weight, so the limbs sag by it. Use zero when the clip already looks right standing still. |

Each entry of `bones` describes one simulated bone and the joint at its head:

| Bone field | Unit | Meaning |
| --- | --- | --- |
| `kp` | N·m/rad | Stiffness: the pull toward the clip's pose. |
| `kd` | N·m·s/rad | Damping, measured against the clip's own motion. |
| `max_torque_nm` | N·m | The most the joint can exert. A lower value lets go under a hard hit. 0 makes the joint limp. |
| `alpha` | 0 to 1 | Share of the simulated rotation in the new clip; 0 keeps the source. The simulation itself does not change. |
| `mass_kg`, `radius_m` | kg, m | The bone as a solid rod from its head to its tail. Its length comes from the rig. |

An entry of `impulses` hits one listed bone at `time_s` with `impulse_n_s`, a world-space vector
in newton-seconds (mass times change of speed). `along` is the place on the bone: 0 is the head,
1 the tail.

Bones that are not listed follow the clip exactly. A listed bone hangs from its parent, or from
nothing when it is the root. A bone between two listed bones must be listed too. Children that
are not listed ride along, but their weight is not counted; add it to the listed bone.

## Choosing values

- For one bone, `kp` = (2π x frequency)² x its inertia, about mass x length² / 3 for the bone
  alone. Count the limbs that hang from it. `kd` = 2 x sqrt(`kp` x inertia) returns without
  swinging past; less lets it swing.
- Springs lag behind fast motion, so the limbs leave the clip a little even without a hit. Bake
  once with an empty `impulses` list to see how much, and raise `kp` if it is too much.
- Try more `substeps` until `max_deviation_rad` stops changing. A long step damps a hard hit too
  much, above all next to a short, light bone. The example at 24 fps peaks at 0.52 rad with 8
  substeps, 0.78 with 32 and 0.86 with 64; the PyBullet motors below give 0.96.
- Leave time after the hit. The report's `final_deviation_rad` is how far the last pose still is
  from the clip.

## What the solver does

- All connected listed bones are solved together, so a hit on the hand moves the elbow, the
  shoulder and what carries them, each by its own weight and leverage.
- The bones start at the clip's pose with the clip's speed. The body above them moves in straight
  lines and arcs between key frames, and its motion shakes the limbs.
- A step finds the motion closest to the one the bones had that keeps the joints together. That
  never adds energy, and the springs are implicit, so extreme gains and impulses stay finite.
- The rig's own hinge, ball, swing-twist and locked limits hold at every step. A joint at its end
  passes the rest of a hit on to the limb above, without bouncing.

The same input gives the same keys on the same machine and library versions; other platforms may
differ by rounding.

## Output

The new clip is the source with the rotation tracks of the listed bones replaced. All other
tracks, events and contacts are untouched. It does not loop, because a reaction plays once. Its
provenance says `Physics-baked active ragdoll`, names the solver, and holds the hashes of the rig,
the source clip and the document.

| Report field | Meaning |
| --- | --- |
| `max_deviation_rad` | Largest turn of a bone away from the source clip, measured on the finished keys. |
| `final_deviation_rad` | The same at the last key. |
| `max_torque_nm` | Largest torque of any joint. It never exceeds that joint's limit. |
| `torque_limited_steps` | Solver steps in which a joint was at its limit, counted for each separate limb. |

## PyBullet motors

`--solver pybullet --python <interpreter>` runs the same bones as jointed bodies in PyBullet
3.2.7, with a torque motor at every joint. It is a second opinion from an independent engine. Set
up the interpreter as in [the backend guide](physics-backends.md). The worker starts like the
rigid-body one: Python `-I`, `DIRECT` mode, a private folder, one at a time.

Its motors hold a torque for a whole step, so the worker divides each step until the stiffest
joint is resolved. That takes about a minute for the example. It refuses gains that would need
more than 400,000 steps, a clip that moves or scales a listed bone along its parent, and a motion
that reaches a joint limit of the rig, which the motors do not have.

## Refused

- A bone the rig lacks, or one that an aim or copy constraint or a contact of the clip already
  drives.
- An impulse at or after the end of the clip, or on a bone that is not listed.
- A listed bone, or a bone above one, whose scale differs between axes.
- More than 500,000 solver updates (substeps x frames x bones). On one test machine each took
  between 0.1 ms in a large tree and 1 ms for a single bone, so the longest bakes take between
  1 and 9 minutes.
- More than 190,000 new keys (bones x frames), or a finished clip over 32 MiB. A rig run could
  not load it. Use a lower `--fps` or fewer bones.

Not covered: a body that falls, steps or keeps its balance, contact with the ground, props or
other limbs, and learned controllers.
