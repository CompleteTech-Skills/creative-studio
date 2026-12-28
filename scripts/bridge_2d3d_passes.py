"""Encode aligned auxiliary rasters without rendering or changing receipts.

``encode_passes`` accepts an RGBA Pillow color image, H x W x 3 camera-space
normal vectors, H x W linear camera depths in meters, and H x W integer
material indices. The palette maps integer slots to 8-bit RGB triples. Camera
space is right-handed: the camera looks along -Z, so a surface facing it has
normal +Z. RGB is encoded linearly with 0 mapped to 128. Depth is mapped from
near=0 to far=255, clamped outside the supplied bounds. Transparent pixels
ignore auxiliary samples and use neutral normal RGB and black depth/ID RGB.
Every output retains the color image's exact alpha, including partial coverage.
"""
from collections.abc import Mapping
import math
from fractions import Fraction
from numbers import Integral, Rational, Real

import numpy as np
from PIL import Image


def _normalized_depth(value, near, far, span):
    """Clamp in source precision and round only the dimensionless ratio."""
    if isinstance(value, Integral):
        value = int(value)
    elif isinstance(value, Rational):
        value = Fraction(int(value.numerator), int(value.denominator))
    elif isinstance(value, np.floating):
        if not np.isfinite(value):
            raise ValueError('foreground samples must be finite')
        value = Fraction(*value.as_integer_ratio())
    else:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError('foreground samples must be finite')
    if value <= near:
        return 0
    if value >= far:
        return 1
    return (Fraction(value) - near) / span


def encode_passes(color, normals, depth, material_indices, palette, z_min_m, z_max_m):
    """Return ({normal, depth, matid} RGBA images, depth bounds in meters)."""
    if not isinstance(color, Image.Image) or color.mode != 'RGBA':
        raise ValueError('color must be an RGBA Pillow image')
    # A NumPy float64 bound can round an adjacent Python integer on comparison.
    if isinstance(z_min_m, np.float64):
        z_min_m = float(z_min_m)
    if isinstance(z_max_m, np.float64):
        z_max_m = float(z_max_m)
    try:
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in (z_min_m, z_max_m)) or z_min_m >= z_max_m:
            raise ValueError('depth bounds must be finite and increasing')
        near, far = Fraction(z_min_m), Fraction(z_max_m)
        span = far - near
        if not math.isfinite(span):
            raise ValueError('depth bounds span must be finite')
    except OverflowError as exc:
        raise ValueError('depth bounds and span must fit in a finite float') from exc
    if not isinstance(palette, Mapping):
        raise ValueError('palette must map integer slots to RGB triples')
    colors = {}
    for slot, rgb in palette.items():
        if (type(slot) is not int or not isinstance(rgb, (tuple, list)) or len(rgb) != 3
                or any(type(c) is not int or not 0 <= c <= 255 for c in rgb)):
            raise ValueError('palette must map integer slots to 8-bit RGB triples')
        colors[slot] = rgb

    width, height = color.size
    try:
        normals = np.asarray(normals, dtype=object)
        depth = np.asarray(depth, dtype=object)
        slots = np.asarray(material_indices, dtype=object)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('auxiliary rasters must be numeric') from exc
    if normals.shape != (height, width, 3) or depth.shape != (height, width) or slots.shape != (height, width):
        raise ValueError('auxiliary raster dimensions must match color')
    alpha = np.asarray(color, dtype=np.uint8)[:, :, 3]
    visible = alpha != 0
    n = normals[visible]
    d = depth[visible]
    s = slots[visible]
    if any(not isinstance(value, Real) for values in (n.flat, d.flat, s.flat) for value in values):
        raise ValueError('foreground samples must be real numbers')
    # Conversion to float64 can round an out-of-range component to ±1.
    if any(not -1 <= value <= 1 for value in n.flat):
        raise ValueError('normal components must be in [-1, 1]')
    try:
        n = n.astype(np.float64)
        slot_ids = [int(slot) for slot in s]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('foreground samples must be finite') from exc
    if any(slot != slot_id or slot_id not in colors for slot, slot_id in zip(s, slot_ids)):
        raise ValueError('unknown or non-integer visible material slot')

    normal_rgb = np.empty((height, width, 3), dtype=np.uint8)
    normal_rgb[:] = (128, 128, 255)
    normal_rgb[visible] = np.floor((n + 1) * 127.5 + 0.5).astype(np.uint8)
    depth_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    # A fractional offset can underflow even when its normalized value is 0.5.
    ratios = np.fromiter((_normalized_depth(value, near, far, span) for value in d),
                         dtype=np.float64, count=len(d))
    encoded_depth = np.floor(ratios * 255 + 0.5).astype(np.uint8)
    depth_rgb[visible] = encoded_depth[:, None]
    material_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    material_rgb[visible] = np.array([colors[slot] for slot in slot_ids], dtype=np.uint8).reshape(-1, 3)

    images = {}
    for name, rgb in (('normal', normal_rgb), ('depth', depth_rgb), ('matid', material_rgb)):
        images[name] = Image.fromarray(np.dstack((rgb, alpha)), 'RGBA')
    return images, {'z_min_m': z_min_m, 'z_max_m': z_max_m}
