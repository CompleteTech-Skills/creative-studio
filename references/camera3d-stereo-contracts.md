# Stereo and 360 panorama contracts

Two strict, versioned records extend [Camera3D](camera3d-contracts.md) to stereo pairs,
cubemaps, VR180 and 360 panoramas. This foundation only validates them. It does not
calculate an eye image, reproject a panorama, pack two eyes or render.

```sh
python scripts/camera3d_stereo.py capabilities
python scripts/camera3d_stereo.py validate --file examples/camera3d/stereo-rig.json
python scripts/camera3d_stereo.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the layouts, limits and
axes below and looks for Blender (`HATCH_BLENDER`, a file path, overrides `PATH`) without
starting it.

`validate` needs `requirements-rig.txt`, but not NumPy or Pillow. It checks one record,
then the bytes of every file the record declares. A referenced camera or rig must itself be
valid and have the declared kind, id and version. The files that a camera names in turn,
such as its optics, belong to a [Camera3D registry](camera3d-contracts.md) and are not
opened. Paths start from `--root`, which defaults to the record's folder.
Within that root, the input and all references share one set of paths. A file
cannot also serve as a directory, even under different capitalization. Repeated
references to a file must agree on its spelling and SHA-256.

Failures print a JSON error to stderr and exit with status 2. An error names the place in
the record. It never repeats a rejected value, an unknown field name or a local path.

Definitions live in `scripts/camera3d_stereo_contracts.py`. `python scripts/generate_schemas.py`
writes the matching files in `profiles/`, and CI runs it with `--check`. Every field is
required except `ipd_m` and `extensions`, a list of namespaced payload files as in the
Model3D records. A part that does not apply is null. Whole numbers must be written without
a decimal point.

## Standalone request compatibility

The command also accepts the original v1 requests with the same two kinds. A standalone
rig has only `schema_version`, `kind` and the six rig settings below, including `ipd_m` but excluding `camera`.
It requires a positive convergence distance beyond the near clip in both modes.
A standalone panorama has only `schema_version`, `kind`, `layout`, `width`, `height` and
`horizon_level_stabilization`. These requests need only the standard library.
They cannot serve as referenced documents or mix in document fields.

A document-only field such as `id`, `camera` or `view_width_px` selects Camera3D
validation, even in a mixed record. Otherwise the command recognizes a standalone
request by its kind or its rig or panorama settings. Success reports `valid: true`.
Validation failures, including missing or unknown fields, start with
`Validation failed:` and exit with status 1. File and JSON decoding errors use
the structured errors above. In Python, `schemas()`, `validate()` and `load()` keep
the standalone interface. Use `contract_schemas()` and `validate_contract()` for
the Camera3D documents below. The generated profiles describe those documents.

## Axes, eyes and units

Field names end in their unit: `_m` meters, `_rad` radians, `_deg` degrees, `_px` pixels.

Camera axes are those of Camera3D: +X right, +Y up, **-Z forward**. World axes are
right-handed with +Y up, and the actor faces +Z.

The left eye always comes first:

| Eye | Fixed position in camera axes | Side by side | Top and bottom | Red-cyan anaglyph |
| --- | --- | --- | --- | --- |
| left | `(-ipd_m / 2, 0, 0)` | left half | upper half | seen through the red filter |
| right | `(+ipd_m / 2, 0, 0)` | right half | lower half | seen through the cyan filter |

`camera3d_stereo_contracts.eye_offsets_m(rig)` returns these positions and applies the
default eye distance. For turning eyes, pass the longitude in radians as the second argument.

## `stereo-camera-rig`

| Field | Meaning |
| --- | --- |
| `camera` | Reference to the `camera3d-camera` halfway between the eyes, or null when the caller supplies it |
| `projection_mode` | `off_axis` or `parallel` |
| `ipd_m` | Distance between the eyes, 0.000001 to 10. 0.063 when left out |
| `convergence_distance_m` | Distance to the zero-parallax plane for flat views or sphere for panoramas. Null for `parallel` |
| `comfort_max_disparity_deg` | Largest comfortable angular disparity, above 0 and at most 180 |
| `near_clip_m`, `far_clip_m` | Clip distances of both eyes. They replace those in the camera's optics |

For flat views, both modes keep the camera axes parallel. Neither turns the eyes inward, because
that shifts the image corners vertically.

- `off_axis` shifts each eye's image sideways, on top of the camera's own lens shift, so that
  every point on the convergence plane lands on the same pixel for both eyes. The plane is
  perpendicular to the viewing direction, `convergence_distance_m` in front of the eyes.
  Closer points appear in front of the screen and farther ones behind it. The plane must lie
  beyond `near_clip_m`, which is at least 0.000001.
- `parallel` leaves both images unshifted, so only points at infinity coincide.

For this flat pair, the disparity of a point at distance `d` straight ahead is the difference between two angles
at which the eyes meet: `2 atan(ipd_m / 2d)` for the point, minus the same angle for the
convergence distance, or minus zero for `parallel`. The limit applies to its absolute value.

## `pano360-spec`

| Field | Meaning |
| --- | --- |
| `camera` | Reference to a `camera3d-camera`, or to a `stereo-camera-rig` for a layout with two eyes. Null when the caller supplies it or the images already exist |
| `layout` | How the views form the output, see below |
| `view_projection` | What one view covers, see below |
| `eye_placement` | `fixed` or `turning` for two eyes, otherwise null |
| `view_width_px`, `view_height_px` | Size of one view as it is rendered: one cube face, one eye or the whole panorama |
| `packing` | `full` or `half` for `stereo_sbs` and `stereo_tb`, otherwise null |
| `horizon` | Leveling of a panorama, null for flat views |

| `layout` | Views | `view_projection` | Output for views of W x H |
| --- | --- | --- | --- |
| `equirectangular_2_1` | whole sphere | `equirectangular` | one image, W x H |
| `cubemap_6` | +X, -X, +Y, -Y, +Z, -Z | `perspective`, 90 degrees each way | six images, W x H each |
| `vr180_sbs` | left, right | `half_equirectangular` or `fisheye_equidistant` | one image, 2W x H |
| `stereo_sbs` | left, right | `perspective` or `equirectangular` | one image, 2W x H, or W x H with `half` |
| `stereo_tb` | left, right | `perspective` or `equirectangular` | one image, W x 2H, or W x H with `half` |
| `anaglyph` | left, right | `perspective` or `equirectangular` | one image, W x H |

`half` squeezes each eye to half its width side by side, or half its height top and bottom.
That side must be an even number of pixels. `output_size_px(spec)` returns the number of
images and their size.

| `view_projection` | One view covers | Shape |
| --- | --- | --- |
| `perspective` | a flat view with the lens of the camera, or a cube face | free, square for a cube face |
| `equirectangular` | longitude -180 to 180 degrees, latitude -90 to 90 | W = 2H |
| `half_equirectangular` | longitude -90 to 90 degrees, latitude -90 to 90 | W = H |
| `fisheye_equidistant` | the front half of the sphere, as a circle that touches all four sides | W = H |

Pixels are square. No side of a view or of the output may exceed 16384 pixels, and all views
together may not exceed 268435456 pixels.

### Directions

The center of a panorama looks along -Z. For longitude `lon` and latitude `lat`, the
direction is `(cos lat sin lon, sin lat, -cos lat cos lon)`: longitude grows to the right
and latitude grows upward. The center of the pixel in column `x` and row `y`, counted from
zero at the top left, is at

```text
lon = ((x + 0.5) / W - 0.5) * span    span = 2 pi, or pi for half_equirectangular
lat = (0.5 - (y + 0.5) / H) * pi
```

In `fisheye_equidistant`, the distance from the image center grows in proportion to the
angle from -Z and reaches the edge of the circle at 90 degrees.

Each cube face is the plain view of a camera at the center of the cube:

| Face | Looks along | Up in the image | Right in the image |
| --- | --- | --- | --- |
| +X | +X | +Y | +Z |
| -X | -X | +Y | -Z |
| +Y | +Y | +Z | +X |
| -Y | -Y | -Z | +X |
| +Z | +Z | +Y | -X |
| -Z | -Z | +Y | +X |

OpenGL and WebGL cube textures store mirrored faces, so faces from them need converting.

### Stereo eye placement and rays

For `equirectangular_2_1` and `cubemap_6`, set `eye_placement` to null. For a stereo
layout, choose by the projection of each eye.

| Projection | Required `eye_placement` |
| --- | --- |
| `perspective` | `fixed` |
| `equirectangular` | `turning` |
| `half_equirectangular` or `fisheye_equidistant` (VR180) | `fixed` for a physical lens pair or `turning` for spherical stereo |

Fixed eyes use the positions in the eye table at every pixel. Turning eyes follow
longitude so that the left eye stays on the viewer's left even when looking backward.
For a pixel at longitude `lon`, use `eye_offsets_m(rig, lon)`. The right eye lies at
`(ipd_m / 2) * (cos lon, 0, sin lon)` and the left eye at the opposite offset.
For turning eyes, scale both offsets equally toward zero as the absolute latitude
approaches 90 degrees. At either pole both eyes coincide at the camera center,
independent of longitude.

For either placement in a spherical view, let `d` be the unit direction of the pixel
defined above and `e` the eye offset after any pole adjustment. Start the ray at `e`
relative to the camera center.

- With `parallel`, use direction `d` for both rays.
- With `off_axis`, aim each ray at `convergence_distance_m * d` relative to the
  camera center. Its direction is `normalize(convergence_distance_m * d - e)`.
  The two rays meet on a sphere whose radius must exceed `near_clip_m`.
  For both VR180 projections with fixed eyes, the sphere must also contain
  both eyes strictly inside it. Otherwise distinct pixels can share a ray.
  Validation checks `convergence_distance_m > ipd_m / 2` when resolving the rig.
  Consumers must apply the same check to caller-supplied fixed `off_axis` VR180
  rigs, using 0.063 m when `ipd_m` is omitted.

### Horizon

`horizon.level` false keeps the panorama fixed to the camera, tilt included. True removes the
camera's pitch and roll in every frame, so that the horizon stays straight and level. The
heading does not change.

When `level` is true, resolve one tilt source per frame.

| `camera` | `tilt_rad` | Source |
| --- | --- | --- |
| Camera or rig reference | null | Use the camera rotation. Follow a rig to its camera, using the caller's camera if the rig leaves it null. |
| null | null | Use the caller's camera rotation, including animation. |
| null | pitch and roll | For mono, use the fixed measured tilt of existing images. For stereo, use the measured tilt to level a rig before rendering. |

A camera or rig reference together with explicit tilt is invalid when leveling.
When `level` is false, `tilt_rad` may record a measured tilt or be null.

`pitch` turns the camera about its +X axis: positive looked up. `roll` turns it about its +Z
axis, which points back at the viewer: positive raised the camera's right side. Roll applies
first, so a level direction `v` lies at `Rz(-roll) Rx(-pitch) v` in the tilted images.

Level a stereo panorama by turning the rig before it renders. Turning two finished images
would tilt the line between the eyes and add vertical disparity. Refuse a stereo leveling
request when only finished images are available and there is no rig that can be leveled
before rendering, even when measured tilt is supplied.

### Checks for consumers

- Refuse leveling if the required camera or measured tilt is unavailable. Validation
  cannot check what the caller will supply. This version has no heading adjustment.
- Resolve the optics before solving a stereo pair and reject orthographic cameras.
- For turning eyes, the renderer must define the pole merge angles and taper.
  This version has no fields for those angles.
- Blender ignores convergence for fixed eyes in a panorama. For fixed `off_axis`
  VR180, an adapter must implement the ray rule above or refuse the request.

A valid record is a consistent request. It does not prove that anything was rendered, that a
pair is comfortable to watch or that a headset accepts the result.
