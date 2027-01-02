# Executable LookDev texture operations

`lookdev_textures.py` is an optional 3D module. Importing it requires only the
standard library and existing contracts; executing raster operations requires
the existing NumPy/Pillow/strict JPEG rig environment. No dependencies are added
to ordinary 2D installation.

`decode_texture(bytes, role=..., encoding=...)` verifies and decodes the exact
supplied bytes to float32 RGBA pixels. Raster arrays have top-down rows. Color
roles require explicit sRGB or linear-sRGB; data roles require `data`. Alpha is
linear. PNG/JPEG reuse the strict native importer container/entropy checks;
static WebP requires exact RIFF length and complete decoding. Radiance RGBE
supports canonical flat or channel-RLE scanlines with bounded headers, dimensions,
run lengths and exact exhaustion. Source exposure/color-correction headers and
legacy repeated-pixel HDR encoding reject explicitly. HDR values remain above
1.0 and cannot be silently clipped into PNG. RGB(A) scanline EXR decodes bounded
half/float channels with NONE, ZIPS and ZIP compression. Deep, tiled, multipart,
subsampled, non-sRGB primaries and other EXR compression modes reject explicitly.
The decoder follows the [OpenEXR file layout](https://openexr.com/en/latest/OpenEXRFileLayout.html).
Six fixtures independently written by OpenEXR 3.3.4 verify exact half/float pixels.
Noninterlaced 16-bit grayscale/RGB PNG with optional alpha is reconstructed at
full sample precision after the native importer verifies its container. All five
PNG row filters preserve low bits; Pillow's implicit 8-bit conversion is not used.
16-bit interlaced PNG rejects explicitly rather than silently losing precision.
To make an environment map instead of importing one, use
[`lookdev_hdri_gen.py`](lookdev-hdri.md).

`verify_texture_document(document, payload)` first validates the existing
Texture3D contract, then checks exact hash/bytes and decoded dimensions, channels,
bit depth, role and encoding. A manifest cannot certify unavailable content.
`create_blender_image(decoded, name=...)` installs actual validated pixels into a
packed float-buffer Blender image, flips top-down rows to Blender's lower-left
origin, and labels the already-linear values Non-Color to prevent a second color
transform. `create_bpy_image(bytes, ...)` is the convenience decoding wrapper.

## Procedural and derived maps

`procedural_maps(kind, ...)` returns actual base-color, height, OpenGL tangent
normal, roughness and metallic PNG bytes plus the full deterministic recipe.
Kinds: wood, stone, marble, concrete, fabric, leather, scratched-metal,
brushed-metal, clay, sand, painted-plastic, ceramic and toon-ramp. Seed, resolution,
scale, frequency, variation, turbulence and two linear RGB endpoints are explicit.
These are analytic engineering textures; they are not provider-generated assets
or material-quality approval. Normal generation accepts normalized [0,1] height
samples, converts integer arrays before arithmetic, and differentiates the field
with an explicit repeat/clamp/mirror boundary and positive-Y tangent convention.

For sets that must tile without a seam, with occlusion and texture records, use
[`lookdev_procedural_textures.py`](lookdev-procedural-textures.md).

`mipmaps(decoded)` computes an area-filtered pyramid in linear/data space,
including odd-sized inputs without dropping edge pixels. Normal maps are
renormalized after filtering. `pack_channels` packs three explicit scalar data
channels, conventionally occlusion/roughness/metallic. Source arrays/bytes are
never rewritten. PNG output is a new derivative with its own content hash;
8-bit quantization is explicit. KTX2/Basis encoding is not implemented here.

## UV operations

Colors, UVs, positions, tangents, triangle indices and numeric settings must be
real numbers that fit a float. Text, true/false and larger whole numbers reject
with a typed error instead of being converted.

`transform_uv` implements glTF scale → rotation about origin → translation and
explicit repeat/clamp/mirror/no wrapping. `validate_uvs` handles up to eight UV
sets, index coverage, degenerate and mirrored triangles, and positive-area
triangle overlaps. Pair work is bounded; incomplete overlap inspection is
returned as `overlap_complete: false`. It validates supplied glTF XYZW unit
tangents and +/-1 handedness; tangent generation stays with the rig importer.
`project_uvs` provides planar, cylindrical and spherical projections. Box and
triplanar projection need face/shader coordinates and are not silently replaced
with planar projection.

`atlas_udim` converts actual same-size/role/encoding tiles 1001–1100 into a
bounded atlas and reports the exact UV scale and missing tiles. Missing tiles
are transparent. Atlas packing is an explicit new derivative, never an in-place
rewrite of approved originals.

`convert_udim_mesh(root, manifest, uvs, triangles, limits=...)` verifies the
declared files with `verify_udim_set`, builds the atlas with `atlas_udim`, and
returns `uvs` as atlas coordinates for each indexed triangle corner plus a
`receipt` containing the atlas conversion metadata. UVs are interpreted in the
standard UDIM grid: tile 1001 is at (0, 0), U increases to the right, and V
increases upward by tile row. Atlas pixels are stored top-down, so the atlas
builder reverses the tile-row placement when writing raster rows. Each triangle
must fit wholly within one declared tile. An integer U or V edge belongs to
the tile indicated by the triangle interior; this permits shared edges without
guessing from the edge vertex alone. Missing tiles, ambiguous ownership,
triangles that cross tile boundaries, invalid indices, and nonfinite UVs reject
the conversion. The helper reads inputs without modifying them.

The mapping preserves normalized position within a tile and scales the UDIM
grid by the atlas dimensions. It does not add gutters, duplicate border texels,
or generate mipmaps. Bilinear filtering near a tile seam can therefore sample
the adjacent tile (or transparent pixels at a sparse hole), and mip filtering
can mix those samples further. Callers needing seam-safe filtering must prepare
padding and mip levels in a separately specified derivative workflow.

## Publication and limits

`Limits` bounds encoded source bytes, decoded pixels, working memory and outputs.
Default admission is 64 MiB encoded / 4,194,304 pixels / 512 MiB working memory /
256 MiB derived output. Invalid/nonfinite parameters reject before generation.
`publish_texture` writes exact originals plus attribution, license, operation
history, hash and decoded metadata to a new directory. Linux/macOS use held
no-follow directory descriptors and exclusive native rename; a racing path is
not replaced. Every ancestor of the destination must be a real directory:
symlinked components reject with `TEXTURE_PATH`, so pass an already resolved
path (on macOS the default temporary directory sits below the `/var` ->
`/private/var` symlink; use `Path(...).resolve()`). A name or parent that is too
long or cannot be encoded both in the filesystem encoding and as strict UTF-8
raises `TEXTURE_PATH`. Both checks apply to the decoded path string. On POSIX,
raw bytes that decode to lone surrogates cause rejection, including in existing
parent names. A name taken in the meantime raises `TEXTURE_EXISTS`. Other
rename failures raise `TEXTURE_PUBLISH`, with the length and encoding errors
above still reported as `TEXTURE_PATH`. These errors omit the local path.
If the filesystem refuses staging cleanup after a failure, the typed error
reports incomplete cleanup. A staging directory or files may remain and need
removal by an owner with sufficient permissions. If final descriptor cleanup
fails after rename, publication raises `TEXTURE_PUBLISH` and the published
package remains at the destination.
CI exercises publication on
Linux (Ubuntu) only; the macOS `renameatx_np` path is implemented but not
CI-verified. Windows publication to a valid new destination raises `TEXTURE_PLATFORM`
until equivalent anchored publication is provided by the asset-store owner. Decode/transform operations
are portable independently of this publication restriction.

The shared AssetLibrary remains the authority for blob deduplication, cache
storage, version lifecycle and eviction. This module does not create a second
asset index. Image-to-material provider generation, asset-cache integration,
directional tangent ground-truth comparisons and complete #85 acceptance remain
integration work; the implementation must not be presented as full parent #15
acceptance.

## Validation

Run `python -m unittest discover -s tests -p test_rig_lookdev_textures.py -v` in
the optional rig environment. The suite decodes real raster/HDR fixtures, checks
all thirteen procedural outputs and deterministic hashes, checks linear-light
and normal mip behavior, exercises packing/UV/UDIM transforms, and verifies
exact source publication and rejection of corrupt/oversized/unsafe inputs.

## Actual Blender texture gate

Enable `HATCH_LOOKDEV_TEXTURE_TEST=1`, set `HATCH_BLENDER` to the pinned Blender
4.5.3 executable and `HATCH_LOOKDEV_TEXTURE_EVIDENCE` to a new directory, then run
`python -m unittest discover -s tests -p test_rig_lookdev_texture_blender.py -v`.
The host strictly decodes a generated PNG normal map and passes those exact
validated float pixels and original hash to a trusted Blender fixture. Actual
Cycles CPU renders compare normal strength zero versus one on curved, hard-edge,
mirrored-UV, rotated-UV, nonuniform-scale and animated shape-key-deformed meshes.
Each comparison requires a measured visible pixel change; this proves execution
on those geometries. Directional ground-truth comparisons under UV reflection,
rotation and deformation, cross-engine comparisons and MikkTSpace equivalence
remain unverified. Unit checks
separately assert positive-Y derivative orientation and tangent handedness.
The map remains assigned to a real shader when the packed project is saved;
reopening must recover every decoded pixel within 1e-7 and the original hash.
Unassigned Blender images have no users and can be omitted by Blender's save;
callers must bind the returned image to a shader or deliberately retain it.
A successful process exit alone is insufficient: the test checks every render
hash, measured differences and packed-image pixel values after reopen.
