# Spring chains: follow-through for tails, ears, scarves and hair

`scripts/physics_spring_chain.py` makes chains of bones trail, overshoot and settle behind
an animated body. It reads one existing rig clip and returns a new one with ordinary
rotation keys, so playback, rendering and export need no solver. It uses NumPy only; Blender
is not involved.

```bash
python scripts/physics_spring.py validate --file examples/physics-3d/quadruped-spring-chains.json
python scripts/physics_spring.py bake --file examples/physics-3d/quadruped-spring-chains.json \
  --run-dir output/pet --clip walk --fps 24 --destination output/walk-spring.json
python scripts/rig.py animate --run-dir output/pet --file output/walk-spring.json
```

The example fits the built-in `quadruped` template. `bake` reads the run and writes one new
file; it never replaces a file or changes the run. The new clip is named `walk.spring` unless
`--id` says otherwise. From Python, call `bake_spring_chains(rig, clip, config)`, which returns
`{clip, report}`. Errors are JSON on stderr with exit status 2.

## The document

A `physics-spring-chain` document has `schema_version`, `id`, `version`, `chains`,
`colliders`, an optional `extensions` list as in the Model3D records, and:

| Field | Meaning |
| --- | --- |
| `substeps` | Solver steps for each key frame, 1 to 64. 8 suits most clips at 24 fps. |
| `preroll_loops` | Warm-up cycles before a looping clip is recorded, 0 to 32. Other clips ignore it. |
| `seam_blend` | Last part of a looping clip, 0 to 0.5 of its length, that is blended onto the first key. 0.15 is a good start; 0 turns it off. |

Each chain lists `bones` from its base to its tip. Each bone must be a child of the one before.

| Chain field | Unit | Meaning |
| --- | --- | --- |
| `stiffness` | 1/s² | Pull toward the source pose. A bone swings freely at `sqrt(stiffness) / 2π` Hz: 40 is about 1 Hz, 160 about 2 Hz. |
| `damping` | ratio | 1 returns as fast as possible without swinging past, 0 swings on. It acts on motion relative to the parent bone. |
| `drag` | 1/s | Resistance of still air. It also bends a chain that moves at a steady speed. |
| `gravity` | m/s² | World-space vector. The source pose is taken as the pose without this pull, so a chain already drawn hanging needs little or none. |
| `max_angle_rad` | rad | Largest turn of each bone away from its source pose, below π. |
| `radius_m` | m | Thickness used against colliders. |

A collider is a sphere, or a capsule when `end_m` is not null. `start_m` and `end_m` are
points in the frame of its `bone` and move, turn and scale with it. `radius_m` is in meters
and does not scale. Every collider acts on every chain.

## What the solver does

- Each bone is one point at its tail on a stick of fixed length. Only these end points
  collide, so a small collider can pass between two of them.
- The source clip sets the pose the spring pulls toward. Motion already on the chain is kept.
- The body moves in straight lines and arcs between key frames. The step is implicit in the
  spring and damping terms: a sudden jump cannot make it diverge, and more substeps mean
  slightly less extra damping.
- The rig's own hinge, ball, swing-twist and locked limits are applied at every step, and
  hold over the chain's `max_angle_rad` and over colliders.
- Only swing is simulated. Twist about a bone's own length stays as in the source.
- A clip that does not loop starts at its first pose with the speed the body has there.

Keys fall on whole frames, `frame / fps`, plus one at the end of a clip whose length is not a
whole number of frames. Only the solver steps of that last partial frame are shorter.

The same input gives the same keys on the same machine and library versions; other platforms
may differ by rounding. The clip's provenance records its creation time and the hashes of the
rig, the source clip and the document.

## Output

`baked` (default) is the source clip with the rotation tracks of the chain bones replaced.
All other tracks, events and contacts are untouched, and no unsimulated bone gets new keys.

`additive` holds only the chain tracks, relative to the source pose. Evaluate it with
`constraints=False` when the chain bones have joint limits, then layer it with
`blend_poses(rig, base, overlay, weight, additive=True)`; weight 1 restores the baked pose.

The report measures the finished keys:

| Field | Meaning |
| --- | --- |
| `max_angle_rad` | Largest turn away from the source pose. |
| `max_penetration_m` | Deepest overlap of a bone tail with a collider at a key; null without colliders. Above zero, the limits or the bone's reach left no way out. |
| `loop.residual_rad` | Largest gap between the first and last key before the blend. If it is not small, add warm-up loops, damping or drag. |
| `loop.seam_rad` | The same gap in the finished clip. |

`loop` is null for a clip that does not loop.

## Refused

- A bone the rig lacks, a broken chain, or a chain or collider that hangs from a bone another
  chain moves.
- A chain bone that an aim or copy constraint, or an active contact of the clip, already drives.
- A looping clip whose own chain bones do not return to their first pose.
- More than 500,000 solver updates. That is substeps x frames x cycles x bones, counted once
  more for each collider; expect roughly a quarter of a millisecond for each.

Not covered: wind, collisions between chains or with meshes, and cloth.
