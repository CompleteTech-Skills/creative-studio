# Compressed LookDev mip assets

`lookdev_mip_assets.py` builds an in-memory set of PNG derivatives from exact
source bytes. It composes the strict `decode_texture`, area-filtered `mipmaps`
and `encode_png` operations in `lookdev_textures.py`. The source bytes are
read-only input and are not rewritten or published.

```python
from lookdev_mip_assets import build_mip_assets

assets = build_mip_assets(source_bytes, role="base-color", encoding="srgb")
```

The returned mapping records the SHA-256 of the exact source, the requested
role and encoding, the generator name, and the operation version. `levels`
contains the encoded base image followed by each mip through 1×1. Each level
has its PNG bytes, width, height, encoded byte length and SHA-256. The result is
deterministic for the same source bytes, role, encoding and operation version.
It does not create a cache, write files or retain data between calls.

## Output roles and filtering

Output is explicitly eight-bit PNG. Supported roles are `base-color`,
`emission`, `sheen-color`, `environment`, `normal`, `metallic`, `roughness`,
`occlusion`, `height`, `displacement`, `opacity`, `transmission`, `thickness`,
`clearcoat`, `clearcoat-roughness`, `sheen-roughness`, `anisotropy` and
`iridescence`. Color roles require either `srgb` or `linear-srgb`; scalar and
normal data roles require `data`. Other texture roles are rejected, even if
their inputs can be decoded by the texture module.

Color textures are decoded to linear-sRGB before mip filtering. RGB filtering
accounts for straight alpha and keeps alpha linear; `srgb` is encoded back to
sRGB in each PNG. Data roles are filtered without a color transform. Tangent
normal vectors are renormalized after filtering using the existing OpenGL
positive-Y convention. Odd dimensions use the existing area filter, which
includes the full source domain.

Eight-bit PNG cannot represent HDR values. The builder rejects decoded RGB
values outside [0,1] instead of clipping them. Quantization on encode is
expected; callers comparing levels should allow one eight-bit code value for
rounding.

## Budgets and reuse

The existing `lookdev_textures.Limits` controls source bytes, pixels, working
memory and output bytes. The builder additionally admits the aggregate pixels
and memory needed by the complete pyramid and caps the combined encoded bytes
of every level. A budget failure raises `RigError` without returning a partial
set. Set limits for the job before calling; a per-level encoder limit alone is
not the aggregate output budget.

Callers can reuse a result only when the exact source SHA-256, role, encoding,
generator and operation version match. They should also verify each stored
level's dimensions, byte length and SHA-256 before using retained bytes. This
defines a reuse check without introducing a cache store, lifecycle, or eviction
policy; those remain with the shared AssetLibrary.

The function produces encoded CPU-side PNG data. It does not integrate with a
renderer, select GPU texture formats, generate KTX2/Basis data, or establish
render quality or material approval.

## Validation

Run `python -m unittest discover -s tests -p 'test_rig_lookdev_mip_assets.py'`
in the optional rig test environment. The suite decodes every output and checks
odd dimensions, alpha edges, sRGB and data behavior, tangent normals, single
pixel input, deterministic metadata and bytes, source preservation, budget
rejection and HDR rejection.
