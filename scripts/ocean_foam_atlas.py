"""Build a compact, stylized grayscale atlas from the ocean Kelvin wake field.

This visualizes ``ocean_wake.wake_height``. It does not simulate waves and does
not create Blender scenes or GLB files. Bounds use world-space XZ order
``(xmin, xmax, zmin, zmax)`` and resolution uses ``(width, height)``. Each
time-ordered stern sample becomes one frame. Pixel centers are sampled;
coverage is zero below ``amplitude_threshold`` and otherwise is the rounded
8-bit value of ``clip(abs(height) / amplitude_scale, 0, 1) * 255``. One
threshold and scale apply to every frame.
"""

import math
import struct
import zlib

import numpy as np

from ocean_wake import wake_height

_MAX_SAMPLES = 256
_MAX_TOTAL_CELLS = 16_000_000
_MAX_IMAGE_BYTES = 64 * 1024 * 1024


def _png_chunk(kind, data):
    body = kind + data
    return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)


def _encode_png(gray):
    height, width = gray.shape
    header = struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0)
    raw = b''.join(b'\0' + gray[row].tobytes() for row in range(height))
    return (b'\x89PNG\r\n\x1a\n' + _png_chunk(b'IHDR', header)
            + _png_chunk(b'IDAT', zlib.compress(raw, 6)) + _png_chunk(b'IEND', b''))


def build_foam_atlas(bounds, resolution, samples, amplitude_threshold=0.01,
                     amplitude_scale=1.0):
    """Return a dict containing PNG bytes, frame rectangles, and time map.

    ``bounds`` is ``(xmin, xmax, zmin, zmax)`` in meters. ``resolution`` is
    ``(width, height)`` in pixels. ``samples`` is a nonempty sequence of
    ``ocean_wake`` sample mappings in strictly increasing time order. Each
    sample produces a frame for that stern state. ``amplitude_threshold`` is
    the absolute wake-height cutoff in meters (default 0.01); lower values
    become clear. ``amplitude_scale`` is the positive height in meters mapped
    to full coverage (default 1.0), shared by every frame.

    Frames are packed left-to-right in input/time order. ``frames`` entries
    contain ``time`` and ``rect=(x, y, width, height)``; ``time_map`` repeats
    the ordered times. ``visualization`` identifies the result as stylized.
    Invalid or over-budget inputs raise ``ValueError``.
    """
    try:
        bounds = tuple(float(value) for value in bounds)
        raw_resolution = tuple(resolution)
        if len(raw_resolution) != 2:
            raise ValueError('Resolution must have two dimensions')
        width, height = (int(value) for value in raw_resolution)
        threshold, scale = float(amplitude_threshold), float(amplitude_scale)
        samples = list(samples)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Invalid atlas parameters') from exc
    if (len(bounds) != 4 or not all(math.isfinite(value) for value in bounds)
            or bounds[0] >= bounds[1] or bounds[2] >= bounds[3]):
        raise ValueError('Bounds must be finite increasing XZ intervals')
    if not math.isfinite(bounds[1] - bounds[0]) or not math.isfinite(bounds[3] - bounds[2]):
        raise ValueError('Bounds spans must be finite')
    if width <= 0 or height <= 0 or any(isinstance(v, bool) for v in raw_resolution):
        raise ValueError('Resolution must contain positive integer dimensions')
    if any(float(v) != int(v) for v in raw_resolution):
        raise ValueError('Resolution must contain integer dimensions')
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError('Amplitude threshold must be finite and nonnegative')
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Amplitude scale must be finite and positive')
    if not samples or len(samples) > _MAX_SAMPLES:
        raise ValueError('Samples must contain between 1 and 256 frames')
    if width * height * len(samples) > _MAX_TOTAL_CELLS:
        raise ValueError('Atlas exceeds the total sample work limit')
    atlas_width = width * len(samples)
    if atlas_width * height > _MAX_IMAGE_BYTES:
        raise ValueError('Atlas exceeds the image allocation limit')

    validated, times = [], []
    for sample in samples:
        try:
            time = float(sample['time'])
            px, pz = (float(value) for value in sample['position'])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid wake sample time') from exc
        # Validate at the sample position so a distant valid stern does not
        # overflow merely because an arbitrary origin was chosen.
        wake_height(px, pz, [sample])
        if times and time <= times[-1]:
            raise ValueError('Sample times must be strictly increasing')
        validated.append(sample)
        times.append(time)

    xs = bounds[0] + (np.arange(width, dtype=float) + 0.5) * (bounds[1] - bounds[0]) / width
    zs = bounds[2] + (np.arange(height, dtype=float) + 0.5) * (bounds[3] - bounds[2]) / height
    xx, zz = np.meshgrid(xs, zs)
    atlas = np.zeros((height, atlas_width), dtype=np.uint8)
    frames = []
    for index, sample in enumerate(validated):
        field = wake_height(xx, zz, [sample])
        magnitude = np.abs(field)
        coverage = np.clip(magnitude / scale, 0.0, 1.0)
        coverage[magnitude < threshold] = 0.0
        atlas[:, index * width:(index + 1) * width] = np.rint(coverage * 255).astype(np.uint8)
        frames.append({'time': times[index], 'rect': (index * width, 0, width, height)})
    return {
        'png': _encode_png(atlas),
        'frames': frames,
        'time_map': list(times),
        'image_size': (atlas_width, height),
        'visualization': 'Stylized Kelvin wake foam atlas',
    }
