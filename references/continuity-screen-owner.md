# Spatial screen checks with a native rig

`ScreenDirectionOwner` is a host-registered `OwnerAdapter` for the
`spatial-screen-checks` capability. It uses the existing native rig loader and
animation evaluator, forward kinematics, and Camera3D projection math. It does
not add a scene evaluator, renderer, image analysis, or cross-shot editor.

## Registration and inputs

The trusted host constructs `ScreenDirectionOwner(root, rig_path,
evidence_folder, clip_path, joint_id, times, camera, placement)`. `camera` has
exactly `world`, `projection`, `width`, and `height`; `placement` is a finite
4×4 joint-local-to-world matrix. The binding names the saved clip, joint, two
distinct sample times, camera, and placement/calibration data. The host
also registers the owner in `Admission` under the existing host policy. The
check must bind the owner's exact source pointer and expected input/output
types, and `Admission.run(request)` performs the capability probe and admitted
execution. Constructing the owner performs a real probe; the admitted request
runs the same measurement again while holding the native reservation.

The rig manifest and all referenced native dependencies are hash checked. The
clip ID must resolve in that rig, the joint must be an actual skeleton joint,
and both times must be finite, distinct, and within the clip's supported
interval. The supplied placement is a finite 4×4 joint-local-to-world
transform, applied to the FK joint-local position. The camera binding supplies
its rigid world transform, optics/projection, and raster width and height.
Calibration is explicit and immutable for both samples. Missing calibration
registers the owner as unavailable, so `Admission.run` reports a blocked check;
the adapter never substitutes a guessed camera or default framing. Invalid
matrix or raster values are rejected during registration.

## Coordinates and measurement

Rig and Camera3D math share right-handed world coordinates in meters: +X is
right, +Y is up, and +Z is actor forward. Rig rotations are normalized XYZW
quaternions and matrices use column-vector composition. Camera local -Z is
viewing forward. Camera3D maps NDC to top-left-origin raster pixel-edge
coordinates, with raster Y increasing down. Inputs must already use these
domains; the adapter does not infer unit, axis, image-origin, or time-rate
conversions.

At each exact sample time, native animation evaluation produces the clip pose
and native FK computes the selected joint's position. The supplied
joint-local-to-world placement is applied, then Camera3D
projects the point using the same camera calibration. The pixel displacement
is the second projected pixel minus the first, in raster coordinates. Times
are the native rig clip's seconds values; they are not silently interpreted as
frames or retimed.

The report records the source identities (rig manifest and clip/joint binding),
calibration identity and values used, both requested sample times, both
measured world positions, both projected pixel positions, and measured pixel
displacement. Only fields computed from these bound inputs are reported. The
owner makes no claim about occlusion, visibility, rendered appearance, or
human approval.

## Direction and limits

Direction is left unresolved when the displacement is below one pixel, when
the dominant raster axis leads the other axis by less than one pixel, or when
either projection is unusable. These one-pixel thresholds are included in the
measurements. A point behind
the camera or a projective division failure is unusable; it does not become a
screen direction. Camera rotation is part of the supplied world transform and
is applied by Camera3D, not approximated from world-axis motion.

The owner holds the native rig job lock for probe and execution, checks the
bound inputs, and uses the request's memory and disk reservation with bounded
native loading. Evidence is retained through the existing continuity evidence
pointer mechanism. The result is a two-sample projected motion measurement for
one rig, one clip, one joint, and one fixed calibrated view. It does not
establish continuity across shots or cameras and does not edit source assets.

Tests exercise admission with known opposing motions, camera rotation,
stationary and behind-camera cases, missing calibration, and changed input
bytes. Numerical success proves only the tested projection and input-binding
behavior; artistic interpretation and any production acceptance remain with
the owner/reviewer.
