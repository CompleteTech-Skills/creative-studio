"""Create a small, explicitly mapped display PNG from a Render3D image pass."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import struct
import zlib

from render3d_contracts import Render3DError, load


_PNG_LIMIT = 64 * 1024 * 1024


def _chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)


def _srgb(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055


def _sample(pixels, channel, y, x):
    return float(pixels[channel][y, x])


def _byte(value):
    if not math.isfinite(value):
        raise Render3DError('corrupt-output', 'Preview pixels contain a nonfinite value.')
    return min(255, max(0, int(round(value * 255))))


def _row_bytes(pixels, pass_name, color_space, alpha_policy, width, y, depth_range):
    row = bytearray()
    if pass_name in ('combined', 'albedo'):
        channels = 'RGB' if 'R' in pixels else 'XYZ'
        keep_alpha = alpha_policy == 'straight' and 'A' in pixels
        for x in range(width):
            for channel in channels:
                value = _sample(pixels, channel, y, x)
                # PNG decoder values are already display encoded. EXR color is linear.
                if color_space == 'linear':
                    value = _srgb(value)
                row.append(_byte(value))
            if keep_alpha:
                row.append(_byte(_sample(pixels, 'A', y, x)))
        return bytes(row), 6 if keep_alpha else 2
    if pass_name == 'normal':
        channels = 'XYZ' if 'X' in pixels else 'RGB'
        keep_alpha = alpha_policy == 'straight' and 'A' in pixels
        for x in range(width):
            for channel in channels:
                row.append(_byte((_sample(pixels, channel, y, x) + 1.0) / 2.0))
            if keep_alpha:
                row.append(_byte(_sample(pixels, 'A', y, x)))
        return bytes(row), 6 if keep_alpha else 2
    channel = next(key for key in ('Z', 'V', 'R') if key in pixels)
    near, far = depth_range
    for x in range(width):
        value = (_sample(pixels, channel, y, x) - near) / (far - near)
        row.append(_byte(value))
    return bytes(row), 0


def create_preview(request, image, destination, *, pass_name, depth_range=None,
                   max_bytes=1024**3, memory_bytes=1024**3,
                   max_output_bytes=_PNG_LIMIT):
    """Decode and map one selected pass to a fresh bounded 8-bit PNG.

    ``request`` is a validated request object or its JSON path. ``depth_range``
    is the inclusive display interval ``(near, far)`` in source depth units.
    The destination must not exist. Returns an identity and mapping report.
    """
    if isinstance(request, (str, os.PathLike)):
        request = load(request, 'RenderRequest')
    else:
        from render3d_contracts import validate
        request = validate(request, 'RenderRequest')
    settings = request['settings']
    output = settings['output']
    resources = settings['resources']
    if not isinstance(pass_name, str) or pass_name not in output['passes']:
        raise Render3DError('invalid-input', 'Select a pass included in the validated request.')
    if pass_name == 'depth':
        if (not isinstance(depth_range, (tuple, list)) or len(depth_range) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                       for v in depth_range)
                or depth_range[0] < 0 or depth_range[1] <= depth_range[0]):
            raise Render3DError('invalid-input', 'Depth display range must have finite near and far values with 0 <= near < far.')
        depth_range = (float(depth_range[0]), float(depth_range[1]))
    elif depth_range is not None:
        raise Render3DError('invalid-input', 'A depth range applies only to the depth pass.')
    width, height = settings['resolution']
    if (isinstance(max_output_bytes, bool) or not isinstance(max_output_bytes, int)
            or max_output_bytes < 1 or max_output_bytes > _PNG_LIMIT
            or width * height * 4 + height + 128 > max_output_bytes):
        raise Render3DError('storage-exhaustion', 'Preview exceeds its output byte budget.')

    # Keep the optional verification/decoder stack out of the 2D and contract
    # CLI import path. Render3D preview users opt into this dependency.
    from render3d_verify import decode_image

    metadata, pixels = decode_image(
        image, output=output, resolution=[width, height], pass_name=pass_name,
        max_bytes=min(max_bytes, resources['storage_bytes']),
        memory_bytes=min(memory_bytes, resources['memory_bytes']))
    channels = (4 if output['alpha'] == 'straight' and 'A' in pixels else 3) if pass_name in ('combined', 'albedo', 'normal') else 1
    color_type = {1: 0, 3: 2, 4: 6}[channels]
    compressed = zlib.compressobj(level=6)
    idat = bytearray()
    mapping = ('display-srgb-preserved' if metadata['format'] == 'png' and pass_name in ('combined', 'albedo')
               else 'linear-to-srgb' if pass_name in ('combined', 'albedo')
               else 'signed-normal-to-rgb' if pass_name == 'normal'
               else 'depth-near-black-far-white')
    for y in range(height):
        row, row_type = _row_bytes(pixels, pass_name, output['color_space'], output['alpha'], width, y, depth_range)
        if row_type != color_type:
            raise Render3DError('corrupt-output', 'Decoded pass channels do not match the preview mapping.')
        idat.extend(compressed.compress(b'\0' + row))
        if len(idat) > max_output_bytes:
            raise Render3DError('storage-exhaustion', 'Preview exceeds its output byte budget.')
    idat.extend(compressed.flush())
    payload = (b'\x89PNG\r\n\x1a\n' + _chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, color_type, 0, 0, 0))
               + _chunk(b'IDAT', bytes(idat)) + _chunk(b'IEND', b''))
    if len(payload) > max_output_bytes:
        raise Render3DError('storage-exhaustion', 'Preview exceeds its output byte budget.')
    target = Path(destination)
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, 'O_NOFOLLOW'):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(target, flags, 0o600)
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        raise Render3DError('ownership', 'Preview destination already exists.') from None
    except OSError:
        raise Render3DError('ownership', 'Preview destination could not be created safely.') from None
    return dict(path=target.name, source_sha256=metadata['sha256'], pass_name=pass_name,
                **{'pass': pass_name}, mapping=mapping,
                depth_range=list(depth_range) if depth_range is not None else None,
                width=width, height=height, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())


preview = create_preview

