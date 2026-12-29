# Procedural HDR environments

`scripts/lookdev_hdri_gen.py` makes equirectangular environment maps from a recipe: a
preset, a width and a few numbers. It needs only Python, also to write the Radiance `.hdr`
and OpenEXR `.exr` files. It uses no photo, model or network, and does not judge how a
scene looks.

```sh
python scripts/lookdev_hdri_gen.py presets
python scripts/lookdev_hdri_gen.py generate --preset physical_sky_day --name noon --output noon \
  --parameter sun_elevation_degrees=60 --parameter turbidity=4
```

The standalone Python function `studio_softbox_3point(width, height)` keeps its original
panel positions and returns top-down RGB rows for `encode_rgbe(image)`. These functions
accept arbitrary aspect ratios up to 32,767 pixels wide and 1,048,576 pixels total.
Use the versioned preset below to reproduce a generated report.

Success prints a JSON report, failure prints a JSON error to stderr and exits with status 2.
An option that cannot be parsed, such as `--width abc`, prints plain usage text instead,
also with status 2.

`--output` is a new folder, which appears only when it is complete. An existing path is
never replaced. Use a real parent directory without symlinks or `..` components. On Windows,
use a local drive. An empty `.hdri-*` folder remains beside the output because removing it
by name could delete another writer’s replacement. The output contains these files.

| File | Content |
| --- | --- |
| `environment.hdr` | Radiance RGBE, run-length coded |
| `environment.exr` | Uncompressed RGB, 32-bit float, or 16-bit with `--exr-bits 16` |
| `environment-hdr.json`, `environment-exr.json` | A `texture3d` record for each file, with the role `environment` |
| `report.json` | The recipe, and the measured values of each file |

Widths go from 128 to 2048 in steps of 16, 1024 by default, and the height is half the
width. The generator caps width at 2048. The default limits in `lookdev_textures.py`
also allow larger images, including a 2560 × 1280 uncompressed RGB float EXR.
Values are scene-linear with sRGB primaries.

## Presets

| Preset | Content |
| --- | --- |
| `studio_softbox_3point` | Warm key softbox, cool fill card, sharp rim strip, dark neutral floor |
| `physical_sky_day` | Clear sky, solar disk and a gray matte ground |
| `calibration_checker_dome` | Rings of known luminance for exposure and reflection checks |

**Studio.** The image center is where the camera stands, seen from the subject. The key is
right of the camera and above it, the fill left of it, and the rim strip behind the subject.

**Sky.** `sun_elevation_degrees`, `sun_azimuth_degrees`, `turbidity` and `ground_albedo` are
adjustable. A white matte surface that faces the sun outside the atmosphere has radiance 1.
The sky is light scattered once by air (Rayleigh) and haze (Mie, Henyey-Greenstein) at 680,
550 and 440 nm, which stand for red, green and blue. Light scattered more than once is left
out, so the real sky is brighter, above all near the horizon with a low sun. The solar disk
is 0.533 degrees wide. Where it covers only part of a pixel, the pixel gets that share, so
the sunlight in the map does not depend on the width. The ground reflects the measured light
of the sky and the sun evenly. At low sun elevations with heavy haze, even the peak luminance
can fall below 1 in this model.

**Checker dome.** Eight rings of 22.5 degrees go from the bottom to the top. Ring `n`, from
0, has the luminance `2^(n - 3)`, so 1/8 to 16 in steps of one stop. Each ring has 16 cells.
Counted from the left edge, cell `s` is lit when `n + s` is even and has 3/16 of the ring's
luminance otherwise. Every format stores these values exactly.

## Directions

Both formats sample the equirectangular map at pixel centers. The EXR omits the optional
`envmap` attribute because OpenEXR’s latitude-longitude convention places samples at
the poles and repeats the first meridian in the last column.

Rows go from the top (up) to the bottom (down). Azimuth 0 is the image center, 90 degrees
is to its right, and the left and right edges meet at the back. In Blender, with a default
`Environment Texture`, center is +X, right is -Y and up is +Z.

## Measured values

The report describes the stored pixels of each file, so the two files differ slightly.

| Value | Meaning |
| --- | --- |
| `peak_luminance` | Highest Rec. 709 luminance of a pixel |
| `peak_channel`, `minimum_channel` | Highest and lowest value of a channel |
| `sphere_irradiance` | Radiance integrated over all directions. A quarter of it is the mean irradiance of a surface over all orientations. |
| `plane_irradiance` | Irradiance of a surface that faces the center, right, back, left, up or down |

Each pixel counts as a patch of constant radiance, and its solid angle and cosine are
integrated in closed form. A renderer that blends between pixels differs a little.

The same recipe and EXR bit depth give the same `.hdr` and `.exr` bytes on Python builds that use
IEEE 754 binary64 without extended precision in intermediate calculations. The `.exr` uses uncompressed
scanlines to avoid differences between zlib builds. RGBE keeps 8 bits per channel with one
exponent per pixel, so a channel may be off by 1/255 of the brightest channel of its pixel.
Each file is decoded and compared with the image before it is returned.

The records hold the recipe as JSON in `description`, and its SHA-256 in
`provenance.source_hashes`. Only `created_at` comes from the clock, unless `--created-at` is
given. The license is `NOASSERTION` unless `--license` is given.

## Python

Run these examples from the repository root. The first creates a new set in
`textures/noon`, so that folder must be absent.

```python
from pathlib import Path
from scripts.lookdev_hdri_gen import synthesize, texture_records, write_set

Path('textures').mkdir(exist_ok=True)
spec, files = synthesize('physical_sky_day', width=512, parameters={'turbidity': 4})
records = texture_records(spec, files, 'noon', folder='textures/noon')
write_set('textures/noon', spec, files, records)
files['exr'].measured['plane_irradiance']['up']['luminance']
```

`folder` is the path of the set below the project root, as a `light3d` registry expects it.

To reproduce the image bytes with the recorded generator version, read the EXR bit depth
separately from the pixel recipe. The recipe hash covers only the recipe.

```python
import json
from pathlib import Path
from scripts.lookdev_hdri_gen import synthesize

report = json.loads(Path('textures/noon/report.json').read_bytes())
recipe = report['recipe']
spec, files = synthesize(recipe['preset'], width=recipe['width'], parameters=recipe['parameters'],
                         exr_bits=report['files']['exr']['bit_depth'])
```

### Yaw and exposure

`transform(rows, *, yaw_degrees=0, exposure_stops=0)` accepts the top-down rows of
interleaved scene-linear RGB doubles returned by `render` and `decode_hdr`. Width must
be twice the height and at most 2048 pixels, with three values per pixel in every row.
It returns fresh `array('d')` rows, including when both settings are zero.

Yaw must be finite and wraps every 360 degrees. Positive yaw moves content toward
increasing azimuth, so +90 degrees moves a light at the center to the right. Fractional
column shifts blend adjacent columns in linear light, including across the longitude seam.
Exposure accepts −32 to +32 stops inclusive and multiplies each channel by
`2 ** exposure_stops`. Input channels must be finite and nonnegative. The output limit
per channel is `255 * 2**119`, the largest decoded RGBE value. Invalid arguments or
out-of-range output raise `RigError`.

```python
from scripts.lookdev_hdri_gen import measure, recipe, render, transform

rows = render(recipe('physical_sky_day', width=128))
adjusted = transform(rows, yaw_degrees=90, exposure_stops=1)
measure(adjusted)['sphere_irradiance']['luminance']
```

The offline tests cover yaw direction, seam interpolation and irradiance scaling for
the HDRI yaw and exposure portion of issue #87. [LookDev HDRI tests](../tests/test_rig_lookdev_hdri_gen.py)
