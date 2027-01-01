# PBR preset texture maps

`pbr_preset_maps` adapts the optional `texture_recipe` in the existing metal and
polymer preset records to the repeatable patterns in
[`lookdev_procedural_textures`](lookdev-procedural-textures.md). It returns the
generated maps and the standard `texture3d` records from
`lookdev_procedural_textures.texture_records`; it does not bind shaders or render
materials. A preset with `texture_recipe: null` has no texture set: the adapter
reports that explicitly and does not invent a recipe.

## Recipe mapping

| Preset recipe pattern | Procedural pattern | Interpretation |
| --- | --- | --- |
| `micro_brush`, `polish_marks` | `brushed_metal` | Directed fine marks. Estimated strand count is tile size divided by four times physical spacing; depth and roughness variation set relief and tone variation. |
| `grain`, `cast_grain` | `micro_noise` | Cast or granular surface variation. Grain size sets noise cell scale. |
| `patina` | `micro_noise` | Patchy oxidized surface. Patch size sets cell scale. This is a surface-map approximation, not a copper/oxide mixture. |
| `twill` | `woven_fabric` | Warp and weft repeat, with the requested over/under repeat. |
| `stipple` | `micro_noise` | Distributed small surface marks. The square root of the dot count estimates cells along each tile axis. |

The generator supports `brushed_metal`, `woven_fabric` and `micro_noise` for
these mappings. Brush count is estimated from tile size divided by four times
physical spacing; grain and patch counts divide tile size by feature size. The
source generator requires four texels per feature, so the adapter raises output
dimensions when needed to represent these counts. Twill thread count is raised
to the generator minimum and rounded up to a closed weave; its over/under value
sets the weave repeat and row shift. Depth sets relief, while roughness
variation sets a range around the preset roughness.
Metallic values remain fixed to the preset's metallic fraction. Recipe seed and
tile size in meters pass through unchanged, so
the repeat's physical scale is retained. The adapter also carries each preset's
base color, metallic fraction and roughness intent into the map channels. The
conductor and dielectric values come from the preset; generating a map does not
reclassify a material or calibrate its reflectance.

Recipe parameters must be finite, positive where they describe lengths, and
within the procedural pattern's representable ranges. The adapter rejects
unknown patterns, unknown fields, invalid ranges and recipes that cannot fit at
the requested resolution. It does not silently clamp values. Woven recipes
must close at the requested repeat, and all patterns must meet the generator's
minimum feature sampling and relief limits. Consult the procedural texture
reference for its resolution, weave and relief constraints.

The mapping from physical spacing, grain size, patch size and dot count to
procedural feature counts is an **estimate**. The source preset recipe values
are illustrative estimates, not measurements of a physical specimen. Generated
maps therefore provide reproducible look development inputs, not measured
material data or approval of a rendered appearance. Record contents retain the
original recipe and provenance through `texture_records`.

## Python use

Use the adapter's preset-to-map entry point with a preset record and requested
resolution. It returns the adapted specification and maps, along with records
when a project-relative texture folder is supplied. Use the shared preset
validation and texture-record helpers for architecture adapters so validation
and provenance remain consistent with the source libraries.

```python
from pbr_library_metals import metal_presets
from pbr_preset_maps import generate_preset_maps

spec, maps, records = generate_preset_maps(
    metal_presets()[0], width=32, height=32, folder='textures/aluminum')
```

`generate_preset_maps` returns the validated procedural specification, the six
maps and their `texture_records`. `validate_preset` and `texture_records` are
also exported for architecture adapters that need to share these contracts.
The example resolution is for small previews and tests; a usable output still
depends on the mapped features fitting the requested dimensions.
