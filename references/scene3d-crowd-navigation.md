# Crowd navigation

`scripts/scene3d_crowd_nav.py` walks up to 64 characters from their starts to their
goals on one flat floor, around static obstacles and around each other. It needs the
optional rig environment (`requirements-rig.txt`). It calculates root motion only: it
adds no footsteps, renders nothing and does not judge how the walk looks.

```python
from scene3d_crowd_nav import animation_tracks, plan_crowd, rig_root_clip, scene_obstacles

obstacles = scene_obstacles(graph, exclude=['hero', 'guard'])  # a scene3d_graph.SceneGraph
plan = plan_crowd([
    {'id': 'hero', 'start_m': [-4, 0, -4], 'goal_m': [4, 0, 4], 'agent_radius_m': 0.35, 'max_speed_mps': 1.4},
    {'id': 'guard', 'start_m': [4, 0, 4], 'goal_m': [-4, 0, -4], 'agent_radius_m': 0.35, 'max_speed_mps': 1.4},
], obstacles, fps={'numerator': 24, 'denominator': 1})
tracks = animation_tracks(plan, 'hero', 'hero')      # Animation3D, world space
clip = rig_root_clip(rig, plan, 'hero', 'hero-path')  # or a native rig clip
```

## How it plans

1. **Route:** each agent gets an 8-connected A* path over an XZ grid of cells that keep
   clear of every obstacle. The route is then pulled taut: from each point it goes straight
   to the furthest later point in a clear line, tested against the exact boxes.
2. **Avoidance:** once per frame, every agent picks the velocity nearest to its route
   among those that avoid the others for the next two seconds (ORCA half-planes, each
   agent taking half of the correction).
3. **Jams:** in a crowd everyone drifts to the same side, so opposing agents circle each
   other instead of stopping face to face. An agent that still makes no progress leads for
   a few seconds, and the others give way to it. An agent already at its goal also steps
   aside, then returns.
4. **Check:** each step is tested as a straight line between two frames, and cancelled if
   it would come too close. Standing still is always safe.

## Output

`plan_crowd` returns `fps`, `duration_frames`, `minimum_separation_m`,
`minimum_obstacle_clearance_m` and `agents`. The two minimums cover the motion between
frames too. Separation is the least distance between two centers, and clearance is the
least gap between an agent's edge and an obstacle. Each is null when there was nothing to
measure.

Every agent has its `id`, `arrival_frame`, planned `route_m` and `samples`: one
`{time, transform}` for each frame and one for the terminal boundary. Transforms are
canonical: meters, +Y up, XYZW quaternion, unit scale, character facing +Z.

- `animation_tracks(plan, agent_id, node_id)` returns validated translation and rotation
  tracks for a scene node.
- `rig_root_clip(rig, plan, agent_id, clip_id)` returns a validated clip that moves only
  the root bone. It needs a whole-number frame rate and at most 120 seconds.

## Behavior and limits

- **Clearance:** centers stay at least the sum of both radii apart, and at least one radius
  from every obstacle, when the samples are played back linearly. Reducing keys or adding
  other motion afterwards can break this: the spare room is at most 1% of the radius,
  and `minimum_separation_m` shows what is left of it.
- **Obstacles:** world axis-aligned boxes, fixed for the whole plan. A rotated or concave
  object blocks its whole box, so model a room as separate wall nodes. `scene_obstacles`
  reads the authored base pose, skips hidden nodes, and refuses a solid node whose
  bounds are unknown.
- **Height:** boxes no higher than `step_height_m` (0.02) above the floor, or starting at
  `agent_height_m` (2) or higher, do not block. All starts and goals share one Y.
- **Gaps:** a gap can be missed when it is less than about one grid cell wider than the
  agent. A cell is half the agent's radius; `cell_m` changes it.
- **Heading:** follows the walking direction, turning at most `max_turn_rad_s` (15 degrees
  a frame at 24 fps). During a sharp turn the character briefly moves sideways. Speed has
  no acceleration limit; agents only brake for their goal.
- **Failure:** a goal with no route, or a jam that is not cleared within `max_duration_s`
  (120), raises `RigError`. No partial plan is returned.
- **Repeatability:** the same input gives the same result. Another platform's math library
  can differ in the last digits, which a crowd can amplify into another valid plan.
- **Bounds:** 64 agents, 10,000 obstacles of which 1,024 may stand in the walking area,
  1,048,576 grid cells, 10,000 frames and 10 to 120 fps.
