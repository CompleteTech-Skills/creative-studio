# Numerical Render3D pass consistency

`render3d_pass_consistency.py` is a diagnostic for a matched combined, depth,
and normal EXR frame. It supplements independent image verification by
measuring whether depth and normal data agree over a caller-selected opaque
foreground region. It does not change the verifier's acceptance policy,
render previews, or the meaning of a completed render.

## Inputs and identity

The diagnostic decodes all three files through
`render3d_verify.decode_image`. The numbered EXR basenames supply the frame identity; the caller supplies
dimensions, an opaque foreground selection, and a nonnegative normal-length
tolerance. Each pass must identify the same numbered frame and have the same
dimensions. The underlying verifier captures and SHA-256 hashes each file; all
three verified hashes are included in the diagnostic report. This
prevents comparing adjacent frames or stale pass files. All decoding and
retained arrays share one caller-provided bounded memory allowance. An
insufficient allowance is an explicit failure; it is not treated as a partial
measurement.

Only supported single-part, non-deep scanline EXRs and the supported HALF or
FLOAT channel encodings can be measured. The underlying decoder performs the
file-envelope, channel, sampling, dimensions, and finite-value checks. Missing
channels, unsupported encodings, invalid identity, mismatched dimensions, missing verified hashes, and empty selected regions
fail explicitly. The diagnostic does not
invent a conversion for unsupported layouts.

## Measurement rules

The caller's foreground region defines the pixels to measure. Within it, the
combined pass alpha separates fully opaque pixels from partial-coverage edge
pixels. Fully transparent background and partial coverage are counted and
reported separately; neither is included in depth or normal statistics.
This avoids treating filtered silhouettes as fully covered surface samples.
There must be at least one selected, fully opaque sample for the report to be
valid.

Depth extrema are raw depth samples over that opaque set. Zero-depth samples
are counted and included in the extrema; the tool does not silently discard
them. The independent verifier already rejects negative depth, while this
diagnostic exposes zero values for the caller to inspect.

Normal vectors are measured as supplied. No normalization, clamping, sign
flip, or display mapping is applied. For each opaque pixel with components
`x`, `y`, and `z`, the diagnostic computes Euclidean length
`sqrt(x*x + y*y + z*z)` and its absolute error `abs(length - 1)`. It reports
the largest error and the number of pixels whose error is strictly greater
than the caller's tolerance. Equality with the tolerance is within tolerance.
The tolerance is a measurement parameter, not a verifier policy or a claim
about a renderer's expected precision. Signed components remain signed, and
the check does not reject ordinary short or overlong vectors merely because
their length differs from one; it reports how many exceed the selected
tolerance. Component-range or nonfinite failures remain decoder/verifier
responsibilities.

Combined-pass values above one and signed normal values are preserved. The
diagnostic is numeric and makes no color-space, alpha-association, scene-linear
interpretation, or visual-quality judgment. A zero vector has length error
one and is therefore reported according to the selected tolerance, even
though each of its components may individually be within the verifier's
allowed component range.

## Interpretation and limits

A Python caller imports `analyze_passes` from `scripts/render3d_pass_consistency.py` and provides three paths, the shared EXR output contract, `[width, height]`, a boolean NumPy foreground mask, and a tolerance. The function returns one JSON-compatible report containing frame identity, verified file hashes, coverage counts, and measurements.

The result is a diagnostic of decoded values from the identified files. It
does not establish that the image was rendered by Blender, that the foreground
selection matches the intended geometry, that depth units are physically
meaningful, or that normals use the expected coordinate space. It does not
replace visual review or production approval. A caller must choose a region
and tolerance suitable for its renderer and output contract.

The shared memory allowance bounds diagnostic-controlled decode workspace and
retained channel arrays according to the decoder's accounting. As documented
for `decode_image`, this is not a hard operating-system resident-memory bound
for native decoder libraries; process isolation remains the controller's
responsibility.
