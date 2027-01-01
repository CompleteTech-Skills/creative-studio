"""Offline reference sampling for decoded LookDev textures.

Coordinates use glTF UV convention: (0, 0) is the lower-left corner of the
texture and V increases upward. Texel centers are at ((x + .5)/width,
(y + .5)/height); decoded row index is therefore (1-v)*height-.5. Color pixels
are already linear sRGB; data pixels retain their scalar values.
"""
from __future__ import annotations

import math

from lookdev_textures import Limits, _size, mipmaps, transform_uv
from rig_errors import require


def sample_texture(texture, uv, *, filter="bilinear", lod=0.0, wrap="repeat",
                   scale=(1, 1), offset=(0, 0), rotation=0.0, levels=None,
                   limits=Limits()):
    """Sample decoded pixels with spatial filtering and fractional mip LOD.

    ``lod`` must be within the available pyramid. ``levels`` can contain the
    arrays returned by ``mipmaps(texture)``; the base pixels are always level zero.
    Every spatial tap is wrapped independently at repeat, clamp, or mirror
    boundaries.
    """
    import numpy as np
    require(filter in ("nearest", "bilinear"), "TEXTURE_FILTER", "Filter must be nearest or bilinear.")
    require(wrap in ("repeat", "clamp", "mirror", "none"), "TEXTURE_WRAP", "Unsupported wrap mode.")
    require(isinstance(uv, (tuple, list)) and len(uv) == 2 and
            all(type(v) in (int, float) and math.isfinite(v) for v in uv),
            "TEXTURE_UV", "UV coordinates must be finite real pairs.")
    require(type(lod) in (int, float) and math.isfinite(lod) and 0 <= lod <= 32,
            "TEXTURE_LEVEL", "LOD must be finite and in 0..32.")
    first = texture.pixels
    require(getattr(first, "ndim", None) == 3 and 1 <= first.shape[2] <= 4,
            "TEXTURE_DIMENSIONS", "Decoded pixels must be HxWxC with one to four channels.")
    _size(int(first.shape[1]), int(first.shape[0]), limits)
    require(levels is None or isinstance(levels, (list, tuple)), "TEXTURE_LEVEL",
            "Mip levels must be a bounded list or tuple.")
    require(levels is None or len(levels) <= 32, "TEXTURE_LEVEL", "At most 33 mip levels are supported.")
    tail = [] if levels is None else list(levels)
    images = [first, *tail]
    expected = first.shape[:2]
    for image in images:
        require(getattr(image, "ndim", None) == 3 and image.shape[2] == first.shape[2] and
                tuple(image.shape[:2]) == tuple(expected), "TEXTURE_LEVEL",
                "Mip levels must have matching channels and pyramid dimensions.")
        require(np.isfinite(image).all(), "TEXTURE_NUMBER", "Mip pixels must be finite.")
        expected = (max(1, expected[0] // 2), max(1, expected[1] // 2))
    if levels is None:
        images = [first, *mipmaps(texture, limits=limits)]
    require(lod <= len(images) - 1, "TEXTURE_LEVEL", "LOD exceeds the available mip levels.")
    transformed = transform_uv([uv], scale=scale, offset=offset, rotation=rotation, wrap="none")[0]

    def tap(image, x, y):
        h, w = image.shape[:2]
        def index(i, size):
            if wrap == "repeat": return i % size
            if wrap == "clamp": return min(max(i, 0), size - 1)
            if wrap == "mirror":
                q = i % (2 * size)
                return q if q < size else 2 * size - 1 - q
            require(0 <= i < size, "TEXTURE_UV", "Unwrapped tap is outside texture bounds.")
            return i
        return image[index(y, h), index(x, w)].astype(np.float64)

    def at_level(image):
        h, w = image.shape[:2]
        x, y = transformed[0] * w - .5, (1.0 - transformed[1]) * h - .5
        if filter == "nearest":
            return tap(image, math.floor(x + .5), math.floor(y + .5))
        x0, y0 = math.floor(x), math.floor(y)
        fx, fy = x-x0, y-y0
        a = tap(image, x0, y0)*(1-fx) + tap(image, x0+1, y0)*fx
        b = tap(image, x0, y0+1)*(1-fx) + tap(image, x0+1, y0+1)*fx
        return a*(1-fy) + b*fy

    base_lod = min(math.floor(lod), len(images)-1)
    next_lod = min(base_lod+1, len(images)-1)
    fraction = lod-math.floor(lod) if base_lod != next_lod else 0.0
    return (at_level(images[base_lod])*(1-fraction) +
            at_level(images[next_lod])*fraction).astype(np.float32)
