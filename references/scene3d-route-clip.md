# Scene3D routed root clips

`scene3d_route_clip` converts an accepted `RouteResult` from
[`scene3d_crowd_nav`](../scripts/scene3d_crowd_nav.py) into translation keys
for the root of a supplied native rig. Routing and crowd steering remain owned
by the navigation module; this adapter does not change a route or invent one.

## Coordinate and time conversion

A route path contains world-space `(x, z)` waypoints in meters in the
right-handed, `+Y`-up Scene3D coordinate system. The clip adapter turns each
waypoint into a root position while preserving the root's rest-pose world-space
Y height, so a rig with a translated rest root travels along the requested
world path while retaining its authored rest height. The root is the
parentless skeleton node, so its translation channel is expressed directly in
world coordinates; its rest rotation and scale remain unchanged. Only root
translation is animated, and the rest pose of its children is retained.

Callers supply a positive speed in meters per second and a positive frame rate
in frames per second. Route segment lengths determine duration and key times;
the adapter does not assume a default speed or frame rate. The frame rate is
recorded in the clip; key times preserve the requested speed exactly. Linear
interpolation between adjacent keys therefore follows each route segment and
cannot shortcut across a corner or obstacle. Duplicate consecutive points are
collapsed without changing the path; a route consisting of one distinct point
yields a stationary clip.

The converter accepts only a successful route result. A `no-route` result is
reported as a validation error; it never substitutes a direct line between the
endpoints. Invalid route data, nonpositive or nonfinite speed or frame rate,
and routes that exceed the configured duration or key limits are rejected with
a validation error.

## Root travel and foot animation

Root translation describes where the character travels through the scene. It
does not animate a gait, lift or plant feet, or prevent foot sliding. Combine
this clip with a separately authored or selected locomotion animation when
foot motion is needed. Keep gait phase, contacts, and stride matching in the
animation system; do not encode them as extra root-path keys.

## Validation

Validate the generated native clip with the rig animation validator, then
sample it through forward kinematics at each route corner and at intermediate
frame times. For obstacle routes, check that sampled root positions remain
clear, segment speed equals the requested speed, and the final root reaches the
route endpoint. Repeat conversion to check identical output, and include a rig
whose rest root is translated to verify
that world waypoints and rest height survive the coordinate conversion.
