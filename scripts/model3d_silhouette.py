"""Bounded extrusion of one explicitly selected PNG silhouette channel.

The traced outline is measured from the supplied pixel mask. Extrusion side
walls and the rear cap are inferred geometry. Pixel coordinates start at the
top-left image edge; one pixel advances +X and -Y in the native Y-up basis.
"""
from __future__ import annotations

import hashlib
import io
import math

from PIL import Image, UnidentifiedImageError

import vector_svg
import vector_svg_extrude
import vector_svg_trace


MAX_PNG_BYTES = 16 * 1024**2
MAX_PIXELS = 1_000_000
MAX_SIDE = 16_384


def _mask(image, channel):
    if channel == 'alpha':
        if 'A' not in image.getbands():
            raise ValueError('PNG has no alpha channel for the requested mask.')
        return image.getchannel('A')
    if channel in ('red', 'green', 'blue'):
        band = {'red': 'R', 'green': 'G', 'blue': 'B'}[channel]
        if band not in image.getbands():
            raise ValueError('PNG has no requested color channel.')
        return image.getchannel(band)
    if channel == 'luminance':
        return image.convert('RGB').convert('L')
    raise ValueError("mask_channel must be 'alpha', 'red', 'green', 'blue' or 'luminance'.")


def silhouette_to_mesh(png_bytes, *, mask_channel, meters_per_pixel, thickness_m):
    """Trace and extrude a PNG mask into native geometry with source evidence.

    Returns a mapping containing the `geometry`, exact input `source` bytes and
    digest, and an `attribution` mapping that distinguishes measured and
    inferred surfaces. Unsupported contours are rejected before geometry is
    returned.
    """
    if not isinstance(png_bytes, bytes) or not png_bytes or len(png_bytes) > MAX_PNG_BYTES:
        raise ValueError('PNG bytes must be nonempty and within the input byte limit.')
    for name, value in (('meters_per_pixel', meters_per_pixel), ('thickness_m', thickness_m)):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive.')
    try:
        with Image.open(io.BytesIO(png_bytes)) as opened:
            if opened.format != 'PNG':
                raise ValueError('Input must be a PNG image.')
            width, height = opened.size
            if (not width or not height or max(width, height) > MAX_SIDE
                    or width * height > MAX_PIXELS):
                raise ValueError('PNG dimensions exceed silhouette work limits.')
            opened.load()
            selected = _mask(opened, mask_channel).copy()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError('Input is not a readable PNG image.') from exc

    # trace_svg defines the threshold and saddle behavior; its limits bound
    # contour work and vertex allocation before the admitted SVG parser runs.
    traced = vector_svg_trace.trace_svg([('silhouette', selected)])
    document = vector_svg.parse_svg(traced)
    if document.unsupported or len(document.layers) != 1:
        raise ValueError('Silhouette produced unsupported SVG topology.')
    layer = document.layers[0]
    shape = layer.node
    if shape is None or not hasattr(shape, 'subpaths') or shape.fill is None:
        raise ValueError('Silhouette has no supported filled outline.')
    if not shape.subpaths:
        raise ValueError('Silhouette mask is empty; no foreground outline was found.')
    # trace_svg emits a one-layer path in pixel-edge coordinates with an evenodd
    # fill. The extruder flips SVG Y into native Y-up and scales to meters.
    geometry = vector_svg_extrude.extrude_shape(
        shape, shape.matrix, meters_per_pixel, thickness_m)
    return {
        'geometry': geometry,
        'source': {
            'bytes': png_bytes,
            'sha256': hashlib.sha256(png_bytes).hexdigest(),
            'byte_count': len(png_bytes),
            'mask_channel': mask_channel,
        },
        'attribution': {
            'outline': 'measured from the selected PNG mask channel at pixel edges',
            'side_walls': 'inferred by straight extrusion',
            'back_face': 'inferred by straight extrusion',
        },
    }
