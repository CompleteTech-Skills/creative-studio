# LookDev photometry contracts

Three strict, versioned records describe measured light for LookDev: an IES luminaire, a
light spectrum and the settings of an exposure scope. This foundation validates records. It
does not parse an `.ies` file, integrate a spectrum, draw a scope or meter a scene.

```sh
python scripts/lookdev_photometry.py capabilities
python scripts/lookdev_photometry.py validate --file examples/lookdev-photometry/luminaire.json
python scripts/lookdev_photometry.py validate --file SPEC.json --root PROJECT_ROOT
```

`capabilities` needs only the Python standard library. It lists the records, conventions,
allowed names and limits, and what is not built yet. It looks for no external tool, because
nothing here starts one.

`validate` needs `requirements-rig.txt`, but not NumPy or Pillow. It checks one record, then
the size and SHA-256 of every file the record declares. Those paths start from `--root`, which
defaults to the record's folder. Failures print a JSON error to stderr and exit with status 2.
An error names the place in the record, such as `/d_lambda_nm`. It never repeats a rejected
text, an unknown field name or a local path.

## Records

Definitions live in `scripts/lookdev_photometry_contracts.py`. `python scripts/generate_schemas.py`
writes the matching files in `profiles/`, and CI runs it with `--check`.

| Kind | Contents | Example |
| --- | --- | --- |
| `ies-luminaire-spec` | What an IES LM-63 file must contain, and the light it gives | `examples/lookdev-photometry/luminaire.json` |
| `spectral-illuminant-spec` | Power of a light at each wavelength, observer and color space | `examples/lookdev-photometry/daylight-d65.json` |
| `exposure-scope-config` | Scopes to draw, exposure of the image and clipping levels | `examples/lookdev-photometry/exposure-scope.json` |

Every field is required except `extensions`, a list of namespaced payload files as in the
Model3D records. A nullable field is null when it is not known or does not apply. An `.ies` file
may have 8 MiB, any other file 256 MiB, and all files of one record 1 GiB together.

Version 1 can grow only by optional fields, so that existing records stay valid. A missing one
means "not stated". The `conventions` block never changes: a field that needs another axis or
reference states it itself. Anything else needs a new `schema_version`.

## `ies-luminaire-spec`

| Field | Meaning |
| --- | --- |
| `standard` | `LM-63-1995` or `LM-63-2002`, as in the first line of the file |
| `source` | Path, SHA-256 and size of the `.ies` file, or null when there is none yet |
| `candela_multiplier` | The multiplier in the file's header, above zero |
| `luminous_flux_lm` | Total light that leaves the luminaire, in lumens, above zero, or null |
| `tilt_policy` | `none` for `TILT=NONE`, `include` for `TILT=INCLUDE` |
| `symmetry` | How the horizontal angles repeat, see below |

The record states what the file must say. A reader refuses a file that disagrees with it. It
applies the multiplier once, because the record repeats the header and adds no second factor.
`TILT=` followed by a file name has no policy, so a reader refuses that too.

`luminous_flux_lm` is not the lumen value in the header of the file. The header gives the rated
light of each bare lamp, and part of that stays inside the luminaire. The header uses -1 when
the candela values were measured directly, without a rated lamp. That is not a flux, so write
the measured total or null here, never -1.

Angles are those of Type C photometry, in degrees. The vertical angle is 0 straight down
(nadir), 90 level and 180 straight up for a luminaire that hangs as it was measured. Files of
Type A or B use other axes and are not covered.

| `symmetry` | First and last horizontal angle in the file |
| --- | --- |
| `axial` | only 0 |
| `quadrant` | 0 and 90 |
| `bilateral` | 0 and 180, or 90 and 270 |
| `full` | 0 and 360 |

## `spectral-illuminant-spec`

| Field | Meaning |
| --- | --- |
| `first_wavelength_nm`, `last_wavelength_nm` | Ends of the grid, from 380 to 780 |
| `d_lambda_nm` | Distance between two neighboring weights, 0.1 to 20 |
| `weights` | One number for each wavelength, zero or above, in rising order |
| `observer` | `CIE_1931_2DEG` or `CIE_1964_10DEG` |
| `target_colorspace` | `Linear_Rec709` or `ACEScg` |

The two ends must be a whole number of steps apart. A step that is not exact in decimal
notation needs about ten digits, such as 3.3333333333.
`lookdev_photometry_contracts.wavelengths_nm(spec)` returns the wavelength of each weight.

Weights are power per nanometer in any unit, so only their ratios count. The light has no power
outside its grid. If a measurement stops before 380 or 780, extend it before writing the record
unless the light really ends there.

The example is CIE standard illuminant D65 at 10 nm. CIE defines the values between its
published ones by straight lines, so a consumer can move it to a 5 nm grid without loss.

## `exposure-scope-config`

| Field | Meaning |
| --- | --- |
| `scope_modes` | One or more of `false_color_ire`, `rgb_waveform` and `vectorscope` |
| `ev100` | Exposure value at ISO 100, -50 to 50, or null |
| `camera_settings` | `f_stop`, `shutter_s` in seconds and `iso` together, or null |
| `crushed_max_ire`, `clipped_min_ire` | Levels at which a pixel counts as crushed or clipped, 0 to 100 |

`ev100` and `camera_settings` say how the image was made. Its pixels already contain that
exposure, so a scope reads them as they are and does not scale them again. When both are given,
`ev100` must be within 0.2 of `log2(f_stop^2 / shutter_s) - log2(iso / 100)`. The slack is for
the rounded numbers on cameras: f/11 at 1/15 second is called EV 11 and works out as 10.83. The
camera settings are the exact source. `ev100_from_camera` in the contracts module calculates it.

IRE is 100 times the sRGB-encoded signal, so black is 0 and the largest value of an sRGB image
is 100. Middle gray, 0.18 in linear light, is 46.1. The camera curve of Rec. 709 would put it at
40.9 and is not used here. A linear image can go above 100. Convert an ACEScg image to linear
Rec. 709 first.

A pixel is clipped when its highest channel reaches `clipped_min_ire`, and crushed when its
highest channel is at or below `crushed_max_ire`. A saturated red highlight therefore counts as
clipped, although its luma is low.

## What the records leave open

- The direction in the scene that horizontal angle 0 points to. Whoever builds the light states it.
- Lamp tilt factors for `include`. They depend on how the luminaire is mounted.
- How white is adapted for ACEScg, whose white is not D65, and how the brightness of a spectrum is scaled.
- The 24 patches of a color chart. No record holds them yet.
- The colors and limits of the false-color bands between crushed and clipped.

A valid record is a consistent description. It does not prove that a file is well formed, that
a measurement is right or that an image is well exposed.
