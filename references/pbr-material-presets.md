# PBR material presets

A `pbr-material-preset` record holds the physical values of one material, where each
value came from and which values are estimates. The validator checks the physical bounds and
evidence rules below. It does not render, write textures or edit a model.

```sh
python scripts/pbr_library_contracts.py validate --file examples/pbr-library/reference-silver-polished.json
```

`validate` needs `requirements-rig.txt`. Failures print a JSON error to stderr and exit
with status 2. The output lists the estimated values. `sources_verified` is always false,
because validation never opens a link or checks that a source says what is claimed.

Definitions live in `scripts/pbr_library_contracts.py`. `python scripts/generate_schemas.py`
writes `profiles/pbr-material-preset.schema.json`, and CI runs it with `--check`.

## Fields

| Field | Meaning |
| --- | --- |
| `category` | `metals`, `polymers`, `arch` or `soft_optics` |
| `base_color_linear`, `base_color_space` | Linear-sRGB (D65) color. For a metal it is the reflectance at normal incidence. |
| `metallic`, `roughness` | `metallic` ranges from 0 to 1 and `roughness` from 0.001 to 1. |
| `ior` | Index of refraction, 1.0001 to 3.5 (1.0 to 3.5 for bare metal), at the helium d line (587.56 nm) unless the evidence note says otherwise |
| `specular_ior_level` | Blender's "Specular IOR Level", 0.001 to 0.5. 0.5 leaves the reflectance to `ior`. It is half of `specular.strength` in `material3d`. |
| `subsurface`, `clearcoat`, `sheen` | The same spelling and units as in `material3d`, without texture references |
| `anisotropy` | `strength` and `rotation_radians`. The tangent direction belongs to the mesh. |
| `transmission` | `weight`, plus the Beer-Lambert `attenuation_distance_meters` and `attenuation_color`, or null for both. Thickness belongs to the model. |
| `density_kg_m3` | Density, up to 23,000 |
| `texture_recipe` | Pattern name, seed, real size of one tile and numeric parameters for a procedural texture generator. Nothing reads it yet. |
| `agx_luminance_range` | See below |
| `evidence`, `references` | See below |

Every field is required. `ior`, `density_kg_m3`, `texture_recipe` and the five lobes
(`subsurface`, `transmission`, `clearcoat`, `sheen`, `anisotropy`) may be null. Null means
that the preset claims nothing: the value was not measured or does not apply. Leave a null
lobe off when rendering. Lobe weights (including anisotropy strength) and clearcoat
roughness range from 0.001 to 1. The lower bounds keep these settings above zero
when converted to 32-bit floats.

A preset may also carry `extensions`, a list of namespaced payload files as in the Model3D
records. `validate` checks their size and SHA-256 under `--root`, and does not interpret them.

## Physical bounds

Luminance is `0.2126 R + 0.7152 G + 0.0722 B` of the linear base color. The limit depends
on what the base color measures:

| Role | When | Luminance |
| --- | --- | --- |
| `albedo` | Every other material, including partly metallic or partly transmissive ones | 0.015 to 0.88 |
| `metal-reflectance` | `metallic` is 1 | 0.015 to 0.99 |
| `transmission-tint` | `metallic` is 0 and `transmission.weight` is 1 | 0.015 to 1 |

`subsurface.color` always uses the albedo limits, regardless of its weight or the base color role.
The albedo limits are close to the 30 to 240 sRGB range (0.013 to 0.871 linear) in Adobe's
[PBR guide](https://www.adobe.com/learn/substance-3d-designer/web/the-pbr-guide-part-2).
They do not fit the other two roles. Measured silver reflects about 0.985 and aluminum
about 0.91, and clear glass has a white tint.

`agx_luminance_range` is the lowest and highest base color luminance that the material may
reach, texture variation included. It uses the same scene-linear scale, before the AgX view
transform. It must contain the base color and stay inside the limits above, so round it
outward. It does not show that a render avoids clipping, which also depends on the lighting.

Other rules:

- A material with `metallic` below 1 needs an `ior` of at least 1.0001. A bare metal may leave it null,
  because its index is a complex number.
- A bare metal cannot have transmission or subsurface scattering.
- The Blender adapter also rejects subsurface scattering with transmission or any metal.
- glTF volume attenuation needs a positive thickness supplied by the model.

## Evidence

Each physical value that is not null has one `evidence` entry with a note:

| Basis | Use |
| --- | --- |
| `published` | The source states this value. Needs a reference. |
| `derived` | Calculated from published data. Needs a reference, and the note says how. |
| `estimated` | Chosen by judgment. References are optional. |
| `convention` | A shading-model default, not a measurement: only `metallic` 0 or 1, or `specular_ior_level` 0.5 |

`agx_luminance_range` and `texture_recipe` are authoring choices and take no entry. Every
listed reference must support at least one value. Names, notes and citations must
each contain a non-whitespace character.

One entry covers the entire field, including all color channels or all values in a
lobe. If any part is an estimate, mark the field `estimated` and explain in the note
which parts have sources. For example, a measured attenuation color with a guessed
transmission weight makes `transmission` an estimate.

## Reference presets

`examples/pbr-library/` has three worked examples, one for each luminance role. They show
how to record sources, and are not part of a material library.

| Preset | From sources | Estimated |
| --- | --- | --- |
| Polished silver | Color from the optical constants of Johnson and Christy (1972); density from NIST | Roughness |
| Fused silica | Index from the Sellmeier equation of Malitson (1965); density from Corning | Tint, transmission, roughness |
| Matte neutral gray | Color from X-Rite's L\*a\*b\* value for ColorChecker Neutral 5 | Roughness, index |

The tests recompute the index and the gray color from the published numbers. They compare
the silver color with the reflectance at three measured wavelengths.

## Registry

`PresetRegistry(presets)` validates a list and rejects duplicate IDs, ignoring case.
`ids(category=None)` returns sorted IDs and `get(id)` returns a copy. `luminance`,
`base_color_role` and `estimated_fields` are available to code that builds on presets.

## Author an untextured `material3d`

With `scripts/` on the Python import path, pass your existing `provenance` and
`render_policy` records for this material. The opaque converter accepts `metals`,
`polymers` and `arch` only. It rejects transmission and extension payloads instead
of dropping them. For explicitly dimensioned transmissive glass, see
[glass preset binding](pbr-glass-binding.md) and its separate opt-in converter.

```python
from pbr_library_contracts import PresetRegistry
from pbr_library_material3d import material3d_from_preset
from pbr_library_metals import metal_presets

def brushed_aluminum(*, provenance, render_policy):
    preset = PresetRegistry(metal_presets()).get("brushed_aluminum_6061")
    return material3d_from_preset(
        preset, provenance=provenance, render_policy=render_policy
    )
```

The new dictionary keeps the preset `id` and `version` and shares no mutable data
with the inputs. Both records pass contract checks, but the material's
`validation_status` remains `unvalidated`: this is not render approval.

- Linear-sRGB channels (0–1) pass through with alpha 1. Metallic, roughness and
  supplied IOR keep their values and bounds above. A null bare-metal IOR leaves
  the surface default (1.5) in place; it does not describe the conductor's complex index.
- `specular.strength` is twice `specular_ior_level` (0.001–0.5 becomes 0.002–1).
- Clearcoat, subsurface, sheen and anisotropy retain their preset units, including
  subsurface radii in meters and anisotropy rotation in radians (0–2π). The tangent
  direction stays `[1, 0]`.

Keep the preset alongside the material for `density_kg_m3`, evidence, references and
`texture_recipe`. Estimates remain estimates. The converter does not generate textures.
