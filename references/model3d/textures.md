# Put pictures on a model

`scripts/model3d_materials.py` gives parts of a model a plain material and binds PNG or JPEG
pictures to it. It needs the packages in `requirements-rig.txt` and Pillow. Every call returns an
edited copy of the `Geometry`; the one you pass in and the picture bytes stay as they are.

```python
import sys; sys.path.insert(0, 'scripts')
from pathlib import Path
from model3d_interchange import export_mesh
from model3d_materials import assign_material, bind_texture
from rig_import import load_character_model
from rig_models import TextureImage

geometry = load_character_model('robot.glb').geometry
geometry = assign_material(geometry, ['body'], {'name': 'Painted metal',
    'pbrMetallicRoughness': {'metallicFactor': 1.0, 'roughnessFactor': 1.0}})
slot = geometry.by_id()['body'].material
picture = TextureImage('body color', 'image/png', Path('body.png').read_bytes())
geometry, report = bind_texture(geometry, slot, picture, 'base-color')
export_mesh(geometry, 'output/robot-textured')
```

The model needs UVs already; nothing here makes them.

## Materials

`assign_material(geometry, mesh_ids, material)` takes the plain glTF values: `name`,
`baseColorFactor`, `metallicFactor`, `roughnessFactor`, `emissiveFactor`, `alphaMode`,
`alphaCutoff` and `doubleSided`. Colors are linear, from 0 to 1. Anything else is refused, material
extensions too. If an equal material exists it is used again, so two parts can end up sharing one.
Give them different names to change them separately. The old material stays in the file.

## Pictures

`bind_texture(geometry, material_slot, image, role, texcoord=0, wrap='repeat', replace=False)`
returns the copy and a report.

| Role | What the picture holds | Multiplied by |
|---|---|---|
| `base-color` | color, in sRGB | `baseColorFactor` |
| `emissive` | glow color, in sRGB | `emissiveFactor` |
| `normal` | direction, green pointing up (OpenGL) | |
| `occlusion` | red: how much ambient light arrives | |
| `metallic-roughness` | green: roughness, blue: metalness | `roughnessFactor`, `metallicFactor` |
| `orm` | the last two in one picture | as above |

- **Factors stay.** `report['factors']` shows them. With `metallicFactor` 0, as in the built-in
  primitives, the metalness in a picture does nothing. If a factor hides the whole picture, the call
  is refused. A missing `emissiveFactor` means black in glTF, so it is set to white.
- **Every part with that material** changes. `report['parts']` lists them.
- **A role that is taken** needs `replace=True`. The old picture leaves the file unless something
  else uses it. `report['replaced']` keeps its old settings, such as a texture transform, because
  the new picture starts without them.
- **`wrap`** says what happens outside the 0 to 1 range of the UVs: `repeat`, `mirror` or `clamp`.
  OBJ files can only hold a repeated `base-color` picture.

## What is refused

| Picture or model | Why |
|---|---|
| Color picture that isn't in sRGB (ICC profile, PNG color chunks, Exif) | glTF ignores the note and shows wrong colors |
| CMYK JPEG | not valid in glTF |
| Transparent `base-color` picture on an `OPAQUE` material | the transparency would be ignored |
| Gray picture as `normal`, `metallic-roughness` or `orm` | usually a height map or a single map; one even color is fine for the last two |
| Picture stored turned, with an Exif note | programs disagree on turning it back |
| More than 16,777,216 pixels, or a side over 16,384 | too large for one texture |
| Together more than `memory_bytes` or `source_bytes` in `limits` allow | by default four 4096 x 4096 pictures, or 256 MiB |
| Part without the UV set, or with set 1 but not set 0 | not valid in glTF |
| Damaged, animated or other files, or a wrong MIME type | |

16-bit, gray, palette and odd-sized pictures are fine. Color notes on data maps are ignored, as glTF
does. The Khronos validator warns about any embedded ICC profile, also an sRGB one; that is
harmless. For many large pictures export GLB: a `.gltf` file above roughly 25 MB is refused when it
is read back.

## Not checked

Whether the picture fits the UVs, whether a normal map points green up or down, and how the result
looks. If a part has tangents, they must belong to the UV set of its normal map. A person has to look
at a render.
