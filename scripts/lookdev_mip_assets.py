"""Build bounded, in-memory PNG mip derivatives from immutable source bytes.

The returned records retain their encoded bytes with source and per-level
digests. This module does not write a cache or change the input texture.
"""
from __future__ import annotations

import hashlib

from rig_errors import require
import lookdev_textures as textures


VERSION = "1.0.0"
GENERATOR = "lookdev-mip-assets"

# PNG derivatives are eight-bit. Keep this list explicit so a newly added
# texture role cannot accidentally become an output format contract.
OUTPUT_ROLES = frozenset({
    "base-color", "emission", "sheen-color", "environment",
    "normal", "metallic", "roughness", "occlusion", "height",
    "displacement", "opacity", "transmission", "thickness", "clearcoat",
    "clearcoat-roughness", "sheen-roughness", "anisotropy", "iridescence",
})


def _dimensions(width: int, height: int):
    """Yield base and floor-halved mip dimensions through 1x1."""
    while True:
        yield width, height
        if width == 1 and height == 1:
            return
        width, height = max(1, width // 2), max(1, height // 2)


def build_mip_assets(source: bytes, *, role: str, encoding: str,
                     limits: textures.Limits = textures.Limits()) -> dict:
    """Return deterministic eight-bit PNGs for the source and each mip level.

    ``limits.pixels`` covers the aggregate pixels across every retained level;
    ``limits.working_bytes`` admits the decode and filtering working set, and
    ``limits.output_bytes`` bounds the sum of all encoded PNGs. The exact
    caller-provided bytes are decoded once and remain untouched.
    """
    require(isinstance(role, str) and role in OUTPUT_ROLES,
            "TEXTURE_ROLE", "Texture role has no documented eight-bit mip output.")
    require(isinstance(encoding, str), "TEXTURE_ENCODING", "Texture encoding must be a string.")
    require(isinstance(limits, textures.Limits), "TEXTURE_LIMIT", "Expected texture Limits.")
    decoded = textures.decode_texture(source, role=role, encoding=encoding, limits=limits)
    require(decoded.bit_depth == 8, "TEXTURE_BIT_DEPTH", "Mip PNG assets require an eight-bit source texture.")
    np = textures._np()
    require(np.isfinite(decoded.pixels).all() and (decoded.pixels <= 1).all(),
            "TEXTURE_HDR", "Eight-bit mip output refuses values above one; HDR clipping is not implicit.")

    dims = tuple(_dimensions(decoded.width, decoded.height))
    pixel_total = sum(width * height for width, height in dims)
    require(pixel_total <= limits.pixels, "TEXTURE_LIMIT", "Aggregate mip pixel budget exceeded.")
    # Account for RGBA float buffers and the filtering intermediates retained
    # while constructing and encoding the pyramid, before allocating them.
    working_bytes = decoded.width * decoded.height * 128 + len(source)
    require(working_bytes <= limits.working_bytes,
            "TEXTURE_LIMIT", "Mip working-set budget exceeded.")

    pixels = [decoded.pixels, *textures.mipmaps(decoded, limits=limits)]
    require(len(pixels) == len(dims), "TEXTURE_MIP", "Mip generator returned an unexpected level count.")
    levels = []
    encoded_total = 0
    for image, (width, height) in zip(pixels, dims):
        require(image.shape[:2] == (height, width), "TEXTURE_MIP", "Mip dimensions do not match the admitted pyramid.")
        payload = textures.encode_png(image, encoding=encoding, limits=limits)
        encoded_total += len(payload)
        require(encoded_total <= limits.output_bytes,
                "TEXTURE_LIMIT", "Aggregate mip encoded-byte budget exceeded.")
        levels.append({
            "width": width,
            "height": height,
            "png": payload,
            "encoded_length": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        })

    return {
        "source_sha256": decoded.source_sha256,
        "role": role,
        "encoding": encoding,
        "generator": GENERATOR,
        "operation_version": VERSION,
        "levels": levels,
    }
