# Preparing transparent PNG frames for silent video

The normal `silent_video.build_source()` path admits opaque 8-bit RGB/RGBA
PNG frames. It rejects transparent pixels so the opaque H.264 and VP9 profiles
cannot silently discard alpha. Artists who want a defined matte can opt into
`scripts/silent_video_composite.py` before calling the existing source builder.
This preparation step leaves the original frames untouched and produces a
separate opaque sequence for admission.

## Input contract

Provide an ordered list of PNG paths and an explicit opaque sRGB background
(RGB channel values from 0 through 255). The frames must be straight-alpha,
8-bit sRGB PNGs. RGB PNGs and fully opaque RGBA PNGs are valid inputs too.
Each frame must pass the existing PNG precision, color and size checks before
pixel decoding. The conversion permits transparency only for this operation;
the ordinary source builder continues to reject it.

Inputs with conflicting or non-sRGB color metadata, invalid PNG structure,
unsupported precision, mismatched dimensions, odd dimensions, or dimensions
outside the silent-video limits fail. Convert other color spaces to sRGB
before preparation. HDR, EXR, resizing, transparent masters, and implicit or
transparent backgrounds are outside this step.

## Conversion and use

The converter interprets the straight-alpha color samples as sRGB, converts
them to linear light, composites each pixel over the selected opaque sRGB
background, and encodes the result back to sRGB once. It writes opaque PNG
frames into a newly created destination directory. It does not overwrite an
existing destination or modify the source sequence. If conversion or
publication fails, temporary output is cleaned up and no partial prepared
sequence is returned.

Use the prepared ordered paths with the existing source builder and preserve
the original rational frame rate:

```python
from silent_video import build_source
from silent_video_composite import prepare_transparent_frames

record = prepare_transparent_frames(root, ordered_png_paths,
                                    destination=new_directory,
                                    background=(0, 0, 0))
source = build_source(new_directory,
                      [frame["output_path"] for frame in record["frames"]],
                      fps=original_fps, origin="synthetic")
```

The returned dictionary is a separate provenance record with `schema_version`,
`kind`, `background_srgb`, `alpha_convention`, `conversion`, and ordered
`frames`. Each frame records its index, source path and SHA-256, and output
path and SHA-256. Keep that record alongside the resulting source inventory;
the source inventory alone describes only the opaque prepared files. Neither record claims artistic
approval or verifies that the chosen background is appropriate for the scene.

The conversion is opt-in. Directly passing transparent input to
`build_source()` still fails with the existing opaque-profile error. Video
encoding, codec behavior, frame rate, and source-builder contracts are
unchanged.
