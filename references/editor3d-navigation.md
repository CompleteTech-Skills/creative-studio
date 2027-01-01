# Editor3D viewport navigation

`editor3d_navigation` provides stateless navigation operations for an
`editor3d-session`. The session's `viewport` is the view rig transform; these
operations do not create or modify an authored scene camera. Supply the orbit
pivot explicitly on every operation so the same session can be navigated around
different points without storing hidden editor state.

The viewport uses the repository's canonical right-handed, Y-up, meter
coordinates, XYZW quaternions, and local -Z viewing direction. Use the same
pixel width and height used to display the viewport. Pan distances are derived
from the Camera3D projection at the pivot depth, so the same pixel delta moves
farther in world space for a perspective view when the pivot is farther away.
Changing the viewport dimensions updates the projection aspect used for that
calculation.

```python
from camera3d_math import projection_matrix
from editor3d_navigation import orbit, pan, dolly, front_view, top_view

# Use the Camera3D optics and render settings for this viewport size.
render = {**render, 'width': 1280, 'height': 720}
projection = projection_matrix(optics, render)

# Each call returns a validated copy. The input session remains unchanged.
view = orbit(session, [0, 1, 0], azimuth=0.12, elevation=-0.08,
             project=project, scenes=scenes, nodes=nodes)
view = pan(view, 24, -12, [0, 1, 0], projection, 1280, 720,
           project=project, scenes=scenes, nodes=nodes)
view = dolly(view, 1, [0, 1, 0], project=project, scenes=scenes,
             nodes=nodes)

# Axis-aligned views retain the explicit pivot.
view = front_view(view, [0, 1, 0], distance=5,
                  project=project, scenes=scenes, nodes=nodes)
view = top_view(view, [0, 1, 0], distance=5,
                project=project, scenes=scenes, nodes=nodes)
```

`ORBIT_STEP_RADIANS`, `PAN_STEP_PIXELS`, and `DOLLY_STEP_FACTOR` provide numeric
increments for keyboard controls; pass azimuth/elevation directly to `orbit`,
and integer steps to `dolly`. Dolly enforces supported distance limits. Each
pan projection must be computed from render settings whose width and height
match the width and height passed to `pan`. Each
operation validates its session against the supplied current project, scene,
and node runtime state, rejecting stale sessions. Operations also reject
non-finite values and singular view/projection inputs. Returned session
copies retain `selection`, `playhead`, active scene, and all other session data;
only `viewport` changes.

`front_view` and `top_view` are useful reset operations when the current view has reached
a pole. Orbiting clamps pitch short of the pole so its camera up direction stays
well defined. These functions manipulate only the session viewport and do not
save state, issue scene commands, or persist an orbit pivot.
