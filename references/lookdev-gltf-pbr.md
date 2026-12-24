# Extended glTF materials

`scripts/lookdev_gltf_pbr.py` turns `material3d` records into glTF 2.0 materials with the
Khronos `KHR_materials_*` extensions. The GLB and glTF exporters check them strictly on request.
Nothing is rendered.

```python
from lookdev_gltf_pbr import apply_materials
from model3d_interchange import export_mesh

# material slot -> exact reference from a LookDev Registry; payloads as given to Registry
geometry, report = apply_materials(geometry, registry, {0: reference}, payloads)
export_mesh(geometry, 'exports/lamp', extensions=True)
```

`apply_materials` returns a copy. The report lists the extensions in use and, per material, the
texture slots that were left out because their value is zero. Images that only a replaced
material used stay in the geometry.

`extensions=True` works on `export_mesh`, `export_geometry` and `export_gltf`. It checks every
material, including imported ones, against the ranges and fields of the Khronos schemas, and
writes `extensionsUsed` from what the materials really use. Without it, or for materials without
extensions, the files are the same as before. OBJ is refused.

## Mapping

| `material3d` | glTF | Image channel |
| --- | --- | --- |
| `base_color`, `opacity`, alpha mode and cutoff | `baseColorFactor`, `alphaMode`, `alphaCutoff` | RGB, A |
| `metallic`, `roughness` | `metallicFactor`, `roughnessFactor` | B, G of one image |
| `normal`, `occlusion` | `normalTexture`, `occlusionTexture` | RGB, R |
| `emission` | `emissiveFactor`, `KHR_materials_emissive_strength` | RGB |
| `ior`, `specular` | `KHR_materials_ior`, `KHR_materials_specular` | none |
| `transmission` | `KHR_materials_transmission` | R |
| `volume`, `thickness` slot | `KHR_materials_volume` | G |
| `clearcoat` and its roughness and normal | `KHR_materials_clearcoat` | R, G, RGB |
| `sheen` color times weight, roughness | `KHR_materials_sheen` | RGB, A |
| `anisotropy` | `KHR_materials_anisotropy` | B |
| `iridescence` | `KHR_materials_iridescence` | R |

- An extension is written only if it changes the material.
- A slot multiplies its surface value, and its strength is part of the factor. Without a
  surface value the slot stands alone, except `thickness` and `iridescence`, which need one.
- Slot placement becomes `KHR_texture_transform` unchanged. Wrap and filter become a sampler.
- The anisotropy angle keeps its sign, because both sides count counterclockwise.
- Emission strength is written unchanged, although glTF counts it in candela per square meter.

## What is refused

| Case | What to do |
| --- | --- |
| Subsurface, height, displacement, node graph | glTF has no equivalent here |
| A value in another image channel | Pack the image. A gray image works for R, G and B. |
| Roughness and metallic in two images, or only one of them mapped while the other factor is above zero | Pack them with `lookdev_textures.pack_channels` |
| Opacity in another image than the base color | Combine them into one RGBA image |
| Anisotropy image with directions in R and G | Set R to 255 and G to 128 |
| Film thickness limits that differ | The contract has no thickness map, so use equal limits |
| Volume without transmission, or with a double-sided material | Change the surface |
| Linear color images, WebP, HDR and EXR | Convert to sRGB PNG or JPEG |
| Normal, clearcoat normal and anisotropy maps on different UV sets | Use one set |
| Anisotropy on a mesh without tangents, if the mesh has no first UV set or the anisotropy map uses the second | Add tangents |

Images are decoded and compared with their `texture3d` record before use. Errors contain no
local path.

## Verification

```sh
python -m unittest discover -s tests -p 'test_rig_lookdev_gltf_pbr.py' -v
```

No test is skipped. If the Khronos validator from `tools/rig` is installed, each exported file
must also pass it without errors or warnings; the interoperability gate requires it.
