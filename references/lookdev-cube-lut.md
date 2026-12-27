# LookDev `.cube` 3D LUTs

`lookdev_cube_lut.py` reads, writes, applies and generates 3D LUTs in the Adobe
Cube text format that DaVinci Resolve and most grading tools exchange. It works on
bytes and NumPy arrays and never opens a file, starts a program or loads
OpenColorIO. NumPy comes from `requirements-rig.txt`.

```python
from pathlib import Path
from lookdev_cube_lut import apply_cube, generate_cube, parse_cube, serialize_cube

look = generate_cube('agx_punchy_curve', size=33)
Path('punchy.cube').write_bytes(serialize_cube(look))

look = parse_cube(Path('punchy.cube').read_bytes())
display = apply_cube(look, scene_linear_rgb, pixel_encoding='linear-srgb', lut_encoding='log2-srgb')
```

Failures raise `RigError` with a `CUBE_*` code. Parser messages give a 1-based
line number except for input type and total byte-size errors. Missing rows or a
missing size point to the last line. Conflicting or invalid domains name the
relevant headers and their lines.

## Accepted files

- `LUT_3D_SIZE` from 2 to 65, then exactly N³ rows of three plain decimal numbers,
  red changing fastest. `CubeLUT.table` keeps that order as `table[b, g, r]`.
- Optional `TITLE "..."`, `DOMAIN_MIN` and `DOMAIN_MAX`, or Resolve's
  `LUT_3D_INPUT_RANGE low high` in place of the two domain lines. Each keyword
  appears once, before the table. Without a domain the table covers `[0, 1]`.
- Values may be negative or above 1. They must be finite and within ±1e9.
- Printable ASCII with LF or CRLF line endings, `#` comment lines and blank lines.
  Every line, the last one included, needs a line ending: without it a number cut
  short by a partial copy would look valid. A shortened table is rejected.
  Removing optional trailing comment or blank lines can still leave a valid file.

The parser refuses 1D and combined 1D/3D files, unknown or repeated keywords,
missing or extra rows, `nan`, `inf`, and any domain whose minimum is not below its
maximum in every channel. A file holds at most 32 MiB, 300,000 lines and 250 bytes
per line.

`serialize_cube` writes the shortest decimals that read back as the same numbers,
so parsing and writing its output again gives identical bytes. Comments from a
source file are not kept.

## Applying a LUT

`apply_cube` splits each lattice cell into six tetrahedra. Equal normalized RGB
coordinates use only the table's diagonal. Gray pixels have equal normalized
coordinates when the channels share a domain. With different channel domains,
gray can sample off-diagonal vertices. The function takes float32 or float64 RGB,
or RGBA with straight alpha, which is copied.

A `.cube` file does not record color encodings, so the caller states them:
`pixel_encoding` for the image and `lut_encoding` for the table's input. If they
differ, the pixels are converted first. The lookup clamps the converted
coordinates to the LUT's domain. The result is in the table's own output encoding.

| Encoding | Meaning |
| --- | --- |
| `linear-srgb` | Scene-linear light, Rec.709/sRGB primaries |
| `srgb` | The same primaries with the sRGB transfer curve |
| `log2-srgb` | `(log2(linear) + 12.47393) / 16.499999`, clamped to `[0, 1]`; code 0 is black |

## Generated LUTs

`generate_cube(kind, size=17 | 33 | 65)` samples a formula. `GENERATORS` lists the
encodings, and the file's `TITLE` repeats them.

| Kind | Input | Output | Formula |
| --- | --- | --- | --- |
| `identity` | any | same as input | none |
| `srgb_to_acescg_matrix` | `linear-srgb` | linear ACEScg | sRGB (D65) to AP1 (D60) matrix, Bradford adaptation |
| `aces_filmic_tonemap` | `log2-srgb` | `srgb` | Stephen Hill's fit of the ACES RRT and sRGB ODT, no extra exposure |
| `agx_punchy_curve` | `log2-srgb` | `srgb` | The three.js AgX fit with the original AgX config's punchy look (CDL power 1.35, then saturation 1.4) |

Filament's punchy look uses a different curve and computes luma before applying
the power. At 18% scene-linear gray it gives about 0.344. This formula gives
about 0.389.

`domain_max` extends the first two to linear values above 1. The tone maps take
log input because an evenly spaced linear table spends almost no samples on
shadows. In another application, put the matching `log2-srgb` shaper in front of
them: applied directly to linear or sRGB pixels they give a wrong picture.

The identity and matrix tables are exact to about 1e-10. The tone maps are curved,
so a table only approximates them. Against the formula, on 200,000 random colors
spread evenly over the encoded input, in units of the `[0, 1]` sRGB output:

| Size | Mean error | 99th percentile | Largest |
| --- | --- | --- | --- |
| 17 | 0.004 | 0.045 | 0.13 |
| 33 | 0.0011 | 0.017 | 0.09 |
| 65 | 0.0004 | 0.006 | 0.06 |

The largest errors are in saturated colors, where one channel clips to black. Use
65 where that matters.

Both tone maps are published approximations. They are not the ACES reference
transforms and do not match the AgX looks in Blender's OpenColorIO configuration.

## Limits

There is no OpenColorIO configuration parsing, 1D LUT, inverse LUT or image file
input here. Tables of the same kind can differ in a last decimal between machines
because `log2` and `pow` do.

## Validation

`python -m unittest discover -s tests -p 'test_rig_lookdev_cube_lut.py' -v`

The suite checks lookups against a separately written six-case tetrahedral formula,
the ACEScg matrix against one derived from the published primaries, and the tone
maps against reference colors computed outside NumPy.
