# Offline cinematic depth atmosphere

`cinematics3d_atmosphere` connects a validated depth-atmosphere effect to already decoded cinematic color and depth passes. It is an offline, in-memory adapter: it does not decode EXR, invoke a renderer, or alter the source buffers. The caller remains responsible for obtaining and correctly converting native passes before calling it.

The color input must be a matching `rgba` pass in scene-linear sRGB. RGB is scene-linear and alpha association is explicitly selected as `straight` or `premultiplied`. The depth input must be a matching `depth` pass containing Euclidean camera distance in meters, not normalized mist, clip-space Z, or a normalized depth ramp. Both passes must refer to the same render dimensions, camera, frame and view layer. Missing depth, mismatched pass layouts and unsupported effect scopes are rejected rather than guessed or synthesized.

For a visible sample at scene position `P` and camera position `C`, the depth value is `length(P - C)` in meters. The upstream scene/renderer adapter must convert native depth encodings to this metric camera distance before calling this function. Recompute the distance for the active camera; moving the camera changes the depth values even when scene points remain fixed. The function consumes decoded distance values and does not calculate positions or perform camera transforms.

The call signature is:

```python
apply_depth_atmosphere(
    render, effect, layout, buffers, *, scatter_rgb,
    alpha='straight', budget_bytes, visibility=None,
    background_distance=None,
)
```

`layout` and `buffers` are the decoded pass layout and buffers admitted by `cinematics3d_pass_admission.admit_passes`. `scatter_rgb` is an explicit scene-linear RGB triplet. `alpha` names the association of the RGBA input. Fully transparent RGBA pixels are left unchanged; fractional alpha is preserved but does not scale optical depth. `visibility` optionally names a matte pass whose [0, 1] coverage gates the effect. `background_distance` optionally identifies the depth sentinel used for transparent background pixels; such pixels are excluded from distance calculations. The output is a separate in-memory color result.

Pass admission happens before the color result is created. The byte budget covers decoded channel payloads plus the conservative detached validator output allowance. This is a bounded payload admission check, not a bound on total process memory, renderer memory or GPU allocations. Callers should choose a budget that leaves room for other live arrays and the output.

For a visible sample the underlying haze operation uses exponential extinction:

`T = exp(-density * distance_m * coverage)`

`result_rgb = source_rgb * T + scatter_rgb * (1 - T)`

Density has units inverse meters. Fractional visibility scales optical depth; zero visibility leaves the source pixel unchanged. Transparent background sentinels are kept out of the distance calculation. Alpha is preserved according to the explicitly selected straight or premultiplied association. A disabled effect returns a validated copy without extinction. Density zero also returns the source color unchanged.

The caller should disable or omit the renderer's native mist contribution for this pass before applying this adapter. Applying native mist and this depth effect to the same pixels compounds extinction and does not represent one haze operation. Keep the native depth pass available as input while avoiding duplicate mist application.

This adapter provides camera-distance atmospheric perspective only. It does not implement true volumetric scattering, participating media, light shafts, shadowed volumes, renderer integration, EXR decoding or visual acceptance. Offline unit tests do not establish renderer behavior or artistic approval.
