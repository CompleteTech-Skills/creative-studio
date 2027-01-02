"""Downsample supersampled native render cells for the 2D atlas bridge.

This stage accepts only a validated bridge request and one RGBA PNG render
cell. It performs no framing, quantization, rendering, receipt creation or
publication. Returned bytes are suitable for binding directly into the
existing bridge receipt.
"""
from __future__ import annotations

import hashlib
import io

from PIL import Image, UnidentifiedImageError

from asset_contracts import MAX_SOURCE_BYTES, MAX_SOURCE_PIXELS, RESAMPLING
from bridge_2d3d_contracts import validate_request
from profile_spec import validate_profile


def process_cell(request, profile, available_clips, png_bytes):
    """Resize a supersampled RGBA PNG to the profile cell and return bytes/hash.

    ``request`` is validated against the normalized profile and clip inventory.
    The input must be exactly ``supersample`` times the profile cell dimensions.
    Filtering methods operate in Pillow's premultiplied-alpha ``RGBa`` mode so
    RGB values hidden beneath zero alpha cannot color partially covered edges.
    """
    validate_request(request, profile, available_clips)
    profile = validate_profile(profile)
    if not isinstance(png_bytes, bytes):
        raise ValueError('cell must be supplied as PNG bytes')
    if len(png_bytes) > MAX_SOURCE_BYTES:
        raise ValueError('cell PNG exceeds the byte limit')

    factor = request['supersample']
    layout = profile['layout']
    output_size = (layout['cell_width'], layout['cell_height'])
    input_size = (output_size[0] * factor, output_size[1] * factor)
    if input_size[0] * input_size[1] > MAX_SOURCE_PIXELS:
        raise ValueError(f'supersampled cell exceeds {MAX_SOURCE_PIXELS} pixels')

    try:
        with Image.open(io.BytesIO(png_bytes)) as source:
            # Check metadata before load()/convert(), which allocate the raster.
            if source.format != 'PNG':
                raise ValueError('cell must be a PNG')
            if source.size != input_size:
                raise ValueError(f'supersampled cell dimensions must be {input_size}; got {source.size}')
            if source.mode != 'RGBA' or getattr(source, 'n_frames', 1) != 1:
                raise ValueError('cell must be a single-frame RGBA PNG')
            source.verify()
        with Image.open(io.BytesIO(png_bytes)) as source:
            source.load()
            method = request['resampling']
            if method == 'nearest':
                resized = source.resize(output_size, RESAMPLING[method])
            else:
                resized = source.convert('RGBa').resize(output_size, RESAMPLING[method]).convert('RGBA')
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError('cell is not a complete, decodable PNG') from exc

    output = io.BytesIO()
    resized.save(output, format='PNG', optimize=False, compress_level=9)
    data = output.getvalue()
    return data, hashlib.sha256(data).hexdigest()
