# Stylized look settings

`normalize_settings(preset, settings=None)` in `scripts/lookdev_stylized_nodes.py`
validates settings without importing Blender. It returns a fresh JSON-compatible
dictionary containing that preset's accepted fields and independent defaults.
Unknown fields and fields belonging to another preset are rejected. Numeric
values must be finite Python integers or floats; booleans are not numeric inputs.

## Units and validation

`base_color` is linear-sRGB RGBA. `absorption_color` and `edge_tint` are
linear-sRGB RGB. Color channels and dimensionless factors are clamped to the
inclusive range `[0, 1]`. A color must have exactly the specified number of
channels, each supplied as a finite number.

`scale` and `pattern_scale` are frequencies in inverse object-coordinate units.
They are dimensional settings and are rejected outside `[0.001, 1000]` rather
than clamped. `ior` is a dimensionless optical index and is rejected outside
`[1.5, 2.4]`. `stroke_angle` is in degrees, is rejected outside `[0, 180]`, and
includes both endpoints.

## Presets

Defaults are shown below. Fields not listed for a preset are not accepted by
that preset.

| Preset | Accepted fields and defaults |
| --- | --- |
| `polymer_clay` | `base_color=[0.8,0.8,0.8,1.0]`; `roughness=0.53`; `scale=80.0`; `micro_bump=0.15`; `subsurface=0.08`; `sheen=0.1` |
| `plush_velvet` | `base_color=[0.8,0.8,0.8,1.0]`; `roughness=0.8`; `scale=120.0`; `edge_brightening=0.3`; `sheen=0.5`; `woven_normal=0.15` |
| `wooden_toy` | `base_color=[0.8,0.8,0.8,1.0]`; `roughness=0.65`; `scale=8.0`; `grain=0.35`; `clearcoat=0.2`; `edge_wear=0.1` |
| `frosted_glass` | `absorption_color=[0.82,0.94,1.0]`; `micro_frost_roughness=0.22` |
| `crystal` | `ior=1.8`; `edge_tint=[0.72,0.88,1.0]` |
| `metallic_foil` | `crinkle=0.28`; `anisotropy=0.65` |
| `halftone_dots` | `pattern_scale=24`; `paper_grain=0.18`; `edge_darkening=0.12` |
| `crosshatch_ink` | `pattern_scale=18`; `stroke_angle=45`; `paper_grain=0.16`; `edge_darkening=0.1` |
| `watercolor_wash` | `pattern_scale=7`; `paper_grain=0.32`; `edge_darkening=0.24` |

For the first three presets, `base_color` uses four channels; `roughness`,
`micro_bump`, `subsurface`, `sheen`, `edge_brightening`, `woven_normal`,
`grain`, `clearcoat`, and `edge_wear` are bounded dimensionless factors. For
`frosted_glass`, both absorption channels and `micro_frost_roughness` are
bounded factors. `crystal.edge_tint` channels are bounded factors. Both foil
settings are bounded factors. For all three print presets, `paper_grain` and
`edge_darkening` are bounded factors.

## Validation and shader builders

Validation describes the offline settings contract. It does not imply that a
shader builder exists or that a material has been rendered. The current module
provides Blender node builders for `polymer_clay`, `plush_velvet`, and
`wooden_toy`. The glass, foil, and print presets above currently have validated
settings only; shader builders, style registration, and render calibration
remain separate work requiring live Blender testing.
