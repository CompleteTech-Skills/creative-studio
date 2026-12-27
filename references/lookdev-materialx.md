# MaterialX translation

`scripts/lookdev_materialx.py` writes a `material3d` record as a MaterialX document, and
reads one material of a MaterialX document as a `material3d` record. It does not compile
or render a shader.

```sh
python scripts/lookdev_materialx.py export --input MATERIAL3D.json --output MAT.mtlx
python scripts/lookdev_materialx.py import --input MAT.mtlx --output MATERIAL3D.json
```

Both commands need `requirements-rig.txt`. Import also needs Pillow when the document has
images without a texture record. Success prints a JSON report, failure prints a JSON error
to stderr and exits with status 2. Existing files are kept unless `--overwrite` is given.

| Option | Meaning |
| --- | --- |
| `--shader` (export) | `standard_surface` (default) or `open_pbr_surface` |
| `--materialx-version` (export) | `1.39` (default) or `1.38`. MaterialX 1.38 does not define `open_pbr_surface`, so that pair is refused. Import reads both versions. |
| `--root` | Project folder that holds the texture records and images. Default: folder of the input. |
| `--strict` | Fail if a value has no exact equivalent |
| `--material` (import) | Name of the `surfacematerial`, needed when the document has several |
| `--created-at` (import) | UTC time for the provenance. The rest of the result depends only on the input files. |

Image paths in a document are relative to the document. A material with textures must
therefore be written in the project folder, or in a folder above all its images.

## Diagnostics

Each entry of `diagnostics` names a field and has one of these states:

| State | Meaning |
| --- | --- |
| `carried` | MaterialX cannot state the value on its own. The document keeps it for this tool, and other tools ignore it. |
| `approximated` | The shader has a similar value that behaves differently |
| `assumed` | The value was translated under an assumption, such as a unit |
| `dropped` | The value is not in the result |

`--strict` accepts only `assumed`.

Carried values, the texture references, the resource ID and version, the render policy, the
attribution and the license are stored as JSON in the `hatch_material3d` attribute of the
`surfacematerial`. Remove the attribute if a document should not contain them. Import
uses a carried value only if it still gives the same shader inputs, so an edit made in
another tool wins.

## Mapping

| `material3d` | `standard_surface` | `open_pbr_surface` |
| --- | --- | --- |
| `base_color`, `metallic`, `roughness`, `ior` | `base_color`, `metalness`, `specular_roughness`, `specular_IOR` | `base_color`, `base_metalness`, `specular_roughness`, `specular_ior` |
| `specular` | `specular`, `specular_color` | `specular_weight`, `specular_color` |
| `opacity` times base color alpha | `opacity` | `geometry_opacity` |
| `transmission` | `transmission` | `transmission_weight` |
| `volume` distance and color | `transmission_depth`, `transmission_color` | the same names |
| `subsurface` | `subsurface`, `subsurface_color`, `subsurface_radius` | `subsurface_weight`, `subsurface_color`, `subsurface_radius` and `_scale` |
| `emission` | `emission`, `emission_color` | `emission_luminance`, `emission_color` |
| `clearcoat` | `coat`, `coat_roughness`, `coat_normal` | `coat_weight`, `coat_roughness`, `geometry_coat_normal` |
| `sheen` | `sheen`, `sheen_color`, `sheen_roughness` | `fuzz_weight`, `fuzz_color`, `fuzz_roughness` (approximated) |
| `anisotropy` | `specular_anisotropy`, `specular_rotation` | `specular_roughness_anisotropy`, rotated `geometry_tangent` |
| `iridescence` | `thin_film_thickness` (nm), `thin_film_IOR` | `thin_film_weight`, `thin_film_thickness` (µm), `thin_film_ior` |

- `MASK` becomes an `ifgreatereq` node with the cutoff. `BLEND` uses the opacity directly.
- The film uses the maximum thickness. Standard Surface has no film weight.
- The coat has an index of 1.5 and does not darken the layers below, as in glTF. For OpenPBR
  this is written as `coat_ior` 1.5 and `coat_darkening` 0.
- Emission strength is written unchanged, although its unit differs. Distances assume that one
  scene unit is one meter.
- `height`, `displacement`, `occlusion`, the `thickness` slot, `double_sided` and the film weight
  for Standard Surface are always carried when they are set. `graph` and `variants` are dropped.

### Textures

A slot multiplies its surface value, as in glTF. Without a surface value the slot stands
alone. Color images carry their color space, data images are read as vectors or floats, and
one channel is taken with an `extract` node. UV sets and transforms are written as separate
scale, rotate and offset nodes. MaterialX V points up, so the offset is converted.

On import an existing texture record is used if it still matches its hash, the image path,
the role, the encoding and the sampling. Otherwise the image is decoded and a new
`texture3d` record is written beside the material, as `NAME.SLOT.texture3d.json`.

### Reading other documents

Import understands constants, `image`, `multiply`, `convert`, `dot`, `extract`, `swizzle` with
one channel, `normalmap`, `texcoord`, `place2d` and simple UV arithmetic, nodegraph inputs,
`fileprefix`, and the `lin_rec709` and `srgb_texture` color spaces. Any other input is reported
as dropped, and the default of the shader definition is used. A document without the
`hatch_material3d` attribute gets the license `NOASSERTION`.

## Safety

Documents are limited to 8 MiB, 20,000 elements and 32 levels. `DOCTYPE`, entities, includes
and namespaced elements are refused. So is every file reference that is absolute, has a
scheme or a drive, uses `..` or a backslash, or is not portable, even if the material does
not use it. Errors do not repeat names, keys or paths from the input.

## Use from Python

`export_material(material, read)` returns the bytes and the report. `import_material(payload,
read, created_at=...)` returns the material, the new texture records by path, and the report.
`read(path, limit)` returns the bytes of a project file; `project_reader(folder)` makes one for
a folder.

## Verification

```sh
python -m unittest discover -s tests -p 'test_rig_lookdev_materialx.py' -v
```

The tests do not need the MaterialX library. The exported fixtures were also checked by hand
with its Python package: `validate()` and GLSL generation succeed in 1.39.2 for both shaders and
in 1.38.10 for Standard Surface. No renderer was compared with a Hatch render.
