# Procedural PBR texture sets

`scripts/lookdev_procedural_textures.py` makes seamless texture sets from a recipe: a
pattern, a seed, a size and a few numbers. It uses no image pack, model or network. It does
not unwrap a mesh, bake a surface or judge how a material looks.

```sh
python scripts/lookdev_procedural_textures.py patterns
python scripts/lookdev_procedural_textures.py generate --pattern woven_fabric \
  --name denim --output denim --seed 7 --parameter over=3 --parameter under=1 \
  --color-low 0.55,0.55,0.5 --color-high 0.02,0.04,0.12
```

`patterns` lists every parameter with its default, range and meaning, and needs no extra
package. `generate` needs NumPy, Pillow and `jsonschema`; `requirements-rig-test.txt` pins
all three. Success prints a JSON report, failure prints a JSON error to stderr and exits
with status 2.

`--output` is a new folder, which appears only when it is complete. An existing path is
never replaced. Use an existing parent directory without symlinks or `..` components.
Publication leaves an empty `.textures-*` staging directory beside the output because
removing it by name could delete a replacement. The output holds a PNG and a
`texture3d` record for each map:

| Map | Role | Content |
| --- | --- | --- |
| `base_color` | `base-color` | 8-bit sRGB |
| `normal` | `normal` | Tangent normals, OpenGL +Y |
| `roughness`, `metallic` | the same | Grayscale data |
| `height` | `height` | Grayscale, 0 to 1. Multiply by `relief_meters` for real height. |
| `ao` | `occlusion` | Cavity shading, 1 is open |

## Patterns

| Pattern | Use |
| --- | --- |
| `brushed_metal` | Scratches along U |
| `grid_tile` | Tiles with joints |
| `wood_grain` | Straight grain along U |
| `woven_fabric` | Plain weaves and twills, set by `over`, `under` and `step` |
| `micro_noise` | Concrete, stone, cast surfaces. High `contrast` gives patches, such as a patina. |

For `grid_tile`, each bevel is at least one texel wide, even when `bevel` is zero.
The joint and both bevels must leave a flat top with at least one texel sample
on every tile. A narrow top can fall between samples when the center of the tile
is halfway between texels.

For `woven_fabric`, read across a weft row. In each repeat, `over` consecutive warp
threads lie above the weft and `under` lie below it. Each new row shifts the repeat
right by `step` warp positions.

Each pattern gives a height and a tone. The tone, from 0 to 1, moves the color from
`--color-low` to `--color-high`, and roughness and metallic from their `_low` to their
`_high` parameter. Colors are linear sRGB.

Sizes go from 16 to 4096 texels per side, 512 by default. A pattern with fewer than 4 texels
per feature is refused. Finer noise layers are left out below 2 texels per cell, and their
average takes their place. The default limits of `lookdev_textures.py` accept up to
4,194,304 pixels, so reading a larger map there needs explicit `Limits`.

## Real size

`--tile-size-meters` is the width of one repeat, and texels are square. Normals and cavity
shading come from `relief_meters` over the real texel size, so a material keeps its slopes
at another resolution. Relief above 128 texels is refused: steeper normals would lose
their outward direction in 8 bits.

Cavity shading looks along eight directions and takes the cosine-weighted share of sky
above the highest point in each direction. Zero `ao_radius` leaves the map fully open.
A positive radius sets the reach as a fraction of the texture width, rounded down with a
one-texel minimum. The shading samples at steps of 1, 2, 4 and so on within that reach.
It is an approximation from the height map alone.

## Repeat and reproducibility

The pattern arithmetic itself is periodic. Each run computes one extra row and column and
compares them with the first ones. `edge_delta` is the largest difference, in 8-bit steps,
and a set with a value other than 0 is not written. The first and last columns of an image
are neighbors in the tiled texture, not copies.

A recipe gives the same pixels on every platform. Patterns use integer hashing and
correctly rounded IEEE 754 arithmetic. To convert linear colors to 8-bit sRGB, the
generator compares each channel with 255 fixed binary64 thresholds. These are the
linear values halfway between adjacent codes in sRGB space. A value exactly on a
threshold takes the higher code.

`pixels_sha256` in the report is the digest of the raw pixels. The PNG digest in the
records is repeatable with the same Pillow build, but another build may compress the
same pixels differently.

The records hold the whole recipe as JSON in `description`, and its SHA-256 in
`provenance.source_hashes`. Only `created_at` comes from the clock, unless `--created-at`
is given. The license is `NOASSERTION` unless `--license` is given.

## Python

Run this recipe example with `scripts/` on Python's module search path.

```python
from lookdev_procedural_textures import synthesize, texture_records, write_set

spec, maps = synthesize('micro_noise', seed=4, tile_size_meters=.5, parameters={'contrast': 6})
records = texture_records(spec, maps, 'patina', folder='textures/patina')
write_set('textures/patina', maps, records)
```

Pass the unchanged recipe and all six maps to `texture_records`. Each map stores
its original name in `key` and its recipe digest in `recipe_sha256`. Both Python
functions check the seam result, the PNG bytes and a checksum covering the name,
recipe digest, pixel digest and PNG digest. These checks detect accidental edits.

`write_set` verifies the exact PNG and JSON bytes before publishing them.
The six records must agree on the folder, ID prefix, version and provenance.
Each must describe the original recipe and use repeat wrapping and mipmap filtering.

`folder` is the path of the set below the project root, as a `material3d` registry expects it.
An empty `folder` makes paths relative to the output directory. The registry accepts
up to 64 MiB of payloads in total, so a large set may exceed its limit.
In a `material3d` height slot, use `relief_meters` as the strength.

The separate `generate_texture_set` fixture API for brushed metal and woven fabric
uses NumPy random phases, duplicates the boundary samples and returns RGBA base
color. The pixel guarantees above apply to `synthesize` and the `generate` command.
From the checkout root, import the fixture directly with
`from scripts.lookdev_procedural_textures import generate_texture_set`.

`procedural_maps` in `lookdev_textures.py` is older and unchanged. Its patterns repeat only
at some scales and frequencies, and it uses `sin` and NumPy's random generator.
