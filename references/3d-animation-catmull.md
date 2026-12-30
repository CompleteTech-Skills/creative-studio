# Native Animation3D Catmull–Rom tracks

This reference describes the track interpolation boundary in the [Animation3D foundation](3d-animation-contracts.md). It covers sampling registered native rig targets only; it does not add a scene or rendering evaluator.

## Supported targets

The declared `catmull-rom` mode is admitted only for native bone `translation` and `scale` tracks, whose values are three component vectors, and native morph `weight` tracks, whose values are scalars. A segment uses the interpolation mode on its left key, as with the existing track sampler. The final key has no outgoing segment, so its mode does not select a segment.

Scene conversion continues to reject Catmull–Rom tracks. Bone rotations, quaternion tracks, boolean tracks, and all other target properties remain unsupported for this mode. Declaring the mode on an unsupported target is a contract error.

## Controls and timing

For a segment from key `i` to key `i+1`, the sampler passes four values to `animation3d_math.catmull_rom`: keys `i-1`, `i`, `i+1`, and `i+2`. At the start of a track, the missing preceding control repeats the first key value. At the end, the missing following control repeats the final key value. A two-key track therefore repeats each endpoint once.

The interpolation fraction is computed from exact frame positions, including subframe ticks: `(sample - left) / (right - left)`. The subtraction and ratio use exact frame positions first; only the local fraction is converted for the math call. This preserves precision when frame numbers are large and close together. Unequal key spacing affects the segment fraction; the four control values are supplied in key order to the existing `catmull_rom` helper.

Catmull–Rom does not consume tangent, ease, handle, tension, continuity, or bias controls. Such unused curve controls remain invalid under track validation, as do unused tangents. No implicit control is silently ignored.

## Bounds

Every key still passes its target property validation. The sampled result also passes the same checks: bone scales must remain positive, and native morph weights must remain in `[-2, 2]`. A registered scalar target's optional narrower minimum and maximum are checked on the interpolated result as well as on the track's default and key values. Overshoot outside those limits is rejected with the existing range error.

These checks establish contract and numerical behavior for a returned channel value. They do not establish visual quality or production approval.
