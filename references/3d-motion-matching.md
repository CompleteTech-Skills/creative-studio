# Motion matching

`scripts/animation3d_motion_match.py` finds the frame in a set of native rig clips that
best continues a character's present pose along a wanted path, and joins the two clips
without a step in position or velocity. It needs the optional rig environment
(`requirements-rig.txt`). It is a plain search over measured features. Nothing is trained.

```python
from animation3d_motion_match import find_match, index_motions, steady_trajectory, transition_clip

database = index_motions(rig, ['idle', 'walk', 'turn-left', 'stop'])
match = find_match(database, 'idle', 0.5, steady_trajectory(1.2))  # walk forward at 1.2 m/s
rig.clips['idle-to-walk'] = transition_clip(database, 'idle', 0.5, match, 'idle-to-walk',
                                            lead_s=0.5, duration_s=2)
```

## Index

`index_motions` measures every frame of each clip, at the clip's own frame rate, in the
character's ground frame: the root bone's XZ position, with its heading as +Z.

| Group | Feature |
| --- | --- |
| `pelvis_velocity` | Pelvis velocity |
| `foot_position`, `foot_velocity` | Each foot relative to the pelvis |
| `trajectory_position`, `trajectory_facing` | Root position and heading 0.2 s and 0.4 s later |

- **Clips:** they must belong to this rig and skeleton version, with embedded root motion.
  Retarget others first. An in-place clip is refused, because it has no path to match.
- **Loops:** a looping clip goes on into its next round, and a loop that ends turned keeps turning.
- **Ends:** a clip that does not loop can only be entered while at least 0.4 s of it is left.
- **Bones:** the pelvis and feet are found by role (`pelvis`, `foot.*`, `paw.*`). Name them with
  `pelvis=` and `feet=` on other rigs. Without a pelvis role the root bone is used.
- **Bounds:** 64 clips and 10,000 frames. Each frame is evaluated with its constraints and
  contacts, which takes roughly 10 to 50 ms for the shipped 57-bone humanoid.

The database keeps its own copy of the clips. Index again after changing one.

## Match

`find_match(database, source, source_time, trajectory)` compares the pose of `source` at
that time, and the wanted trajectory, with every indexed frame. Each group's squared error
is divided by how much the group varies in the database, then weighted. The trajectory
groups weigh 10 and the pose groups 1 (`DEFAULT_WEIGHTS`), so the wish picks the clip and
the pose picks the frame in it. `weights=` overrides them.

It returns `clip_id`, `frame_index`, `blend_duration_s`, `cost` and `clip_costs`, the
least cost in each clip. The blend lasts 0.1 to 0.4 s, longer for a pose further away.
Among equal costs the source clip comes first, then the first clip by ID and its first
frame. Only the listed groups count: an arm gesture that starts from rest looks like
standing, so index only clips that may be chosen.

`steady_trajectory(speed_mps, turn_rad_s)` returns the targets for a constant walk. For any
other path give two `{position_m: [x, z], facing_rad}` targets in the present ground frame.

## Transition

`transition_clip` returns one validated native clip: `lead_s` seconds of the source, then
`duration_s` seconds of the target, by default only the blend.

- **Pose:** at the switch, each channel's difference in value and in velocity is measured,
  added to the target, and faded out by a quintic curve over the blend (inertialization).
  Value and velocity are therefore continuous there, and after the blend the target plays unchanged.
- **Travel:** the character goes on from where it stands. On the floor the difference in
  speed fades, not the distance, so a walk starts without overshooting its own speed.
- **Keys:** the saved clip has linear keys at `fps`, by default the higher rate of the two
  clips. Like in any linear clip, speed changes in small steps from key to key, and the
  switch adds no larger one.
- **Events** keep their moments. Contacts are baked into the pose, as in `bake_clip`.

## Limits

- **Feet can slide during the blend.** The blend works on joints and does not hold a planted
  foot. In shipped fixtures a foot near the floor slid up to 8 cm while a walk stopped.
- The result can briefly pass a joint limit that both clips respect. Live constraints of the
  rig still apply when the clip is evaluated.
- The floor is flat: a height difference between the clips fades out like any other channel.
- It plans one switch per call and does not judge how the motion looks.
