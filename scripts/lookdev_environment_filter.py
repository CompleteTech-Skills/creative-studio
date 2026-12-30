"""Offline cosine weighted diffuse filtering for scene-linear equirectangular maps.

Coordinates match :mod:`lookdev_hdri_gen`: longitude zero points along +X,
positive longitude toward +Y, and +Z is up. Output channels are irradiance in
the same radiance units as the input (radiance integrated over the hemisphere).
"""
from __future__ import annotations

import math

import numpy as np


MAX_INPUT_PIXELS = 1_048_576
MAX_OUTPUT_PIXELS = 262_144
MAX_WIDTH = 16_384
MAX_WORK = 16_777_216
MAX_SAMPLES = 4096


def _integer(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an integer')
    value = int(value)
    if value < minimum or value > maximum:
        raise ValueError(f'{name} is outside the supported range')
    return value


def _radical_inverse(value):
    """Base-two radical inverse used for deterministic low-discrepancy samples."""
    result = 0.0
    scale = 0.5
    while value:
        result += (value & 1) * scale
        value >>= 1
        scale *= 0.5
    return result


def prefilter(pixels, *, output_width=None, output_height=None,
              rotation_y_degrees=0, exposure_stops=0, samples=256):
    """Return diffuse irradiance for each output direction.

    ``pixels`` is an H×W×3 or H×W×4 array of finite, nonnegative,
    scene-linear RGB(A). The alpha channel is ignored. Longitudes wrap and
    latitude sampling clamps at the poles. Positive Y rotation moves features
    right in the image. Exposure is applied in stops before integration.

    Cosine-weighted hemisphere samples estimate ``integral(L cos(theta) dω)``;
    a constant radiance ``L`` therefore returns ``pi * L``. The deterministic
    stratified sample set is shared by every output direction.
    """
    shape = getattr(pixels, 'shape', None)
    if shape is None or len(shape) != 3 or shape[2] not in (3, 4):
        raise ValueError('pixels must have shape (height, width, 3 or 4)')
    in_height, in_width = int(shape[0]), int(shape[1])
    if (in_height < 1 or in_width < 1 or in_width > MAX_WIDTH or
            in_height * in_width > MAX_INPUT_PIXELS):
        raise ValueError('input dimensions are invalid or excessive')
    if output_width is None:
        output_width = in_width
    if output_height is None:
        output_height = in_height
    out_width = _integer(output_width, 'output_width', 1, MAX_WIDTH)
    out_height = _integer(output_height, 'output_height', 1, MAX_OUTPUT_PIXELS)
    sample_count = _integer(samples, 'samples', 1, MAX_SAMPLES)
    if out_width * out_height > MAX_OUTPUT_PIXELS or out_width * out_height * sample_count > MAX_WORK:
        raise ValueError('output dimensions and samples exceed the work limit')
    if isinstance(rotation_y_degrees, bool) or not isinstance(rotation_y_degrees, (int, float, np.number)):
        raise ValueError('rotation_y_degrees must be finite')
    if isinstance(exposure_stops, bool) or not isinstance(exposure_stops, (int, float, np.number)):
        raise ValueError('exposure_stops must be finite')
    yaw, stops = float(rotation_y_degrees), float(exposure_stops)
    if not math.isfinite(yaw) or not math.isfinite(stops) or abs(stops) > 32:
        raise ValueError('rotation and exposure must be finite; exposure is limited to ±32 stops')

    source = np.asarray(pixels)
    if not np.isfinite(source).all() or (source < 0).any():
        raise ValueError('pixels must contain finite nonnegative scene-linear values')
    source = source[:, :, :3].astype(np.float64, copy=False)
    gain = math.ldexp(1.0, int(stops)) * (2.0 ** (stops - int(stops)))
    if not math.isfinite(gain) or (source.size and float(source.max()) > np.finfo(float).max / gain):
        raise ValueError('exposure produces nonfinite radiance')
    if gain != 1.0:
        source = source * gain

    # Precompute the sample pattern and per-output tangent frames.
    us = (np.arange(sample_count, dtype=np.float64) + 0.5) / sample_count
    vs = np.fromiter((_radical_inverse(i + 1) for i in range(sample_count)), np.float64, sample_count)
    radius = np.sqrt(us)
    local_x = radius * np.cos(2.0 * math.pi * vs)
    local_y = radius * np.sin(2.0 * math.pi * vs)
    local_z = np.sqrt(1.0 - us)
    output = np.empty((out_height, out_width, 3), dtype=np.float64)
    yaw_radians = math.radians(math.remainder(yaw, 360.0))
    cy, sy = math.cos(yaw_radians), math.sin(yaw_radians)

    for oy in range(out_height):
        lat = math.pi * (0.5 - (oy + 0.5) / out_height)
        clat, slat = math.cos(lat), math.sin(lat)
        for ox in range(out_width):
            lon = 2.0 * math.pi * ((ox + 0.5) / out_width - 0.5)
            # Direction and orthonormal tangent basis, with north as local +Y.
            nx, ny, nz = clat * math.cos(lon), clat * math.sin(lon), slat
            tx, ty = -math.sin(lon), math.cos(lon)
            bx, by, bz = -slat * math.cos(lon), -slat * math.sin(lon), clat
            dx = local_x * tx + local_y * bx + local_z * nx
            dy = local_x * ty + local_y * by + local_z * ny
            dz = local_y * bz + local_z * nz
            # Inverse yaw samples the unrotated source to move its features right.
            sx = cy * dx + sy * dy
            syv = -sy * dx + cy * dy
            source_lon = np.arctan2(syv, sx)
            source_lat = np.arcsin(np.clip(dz, -1.0, 1.0))
            fx = ((source_lon / (2.0 * math.pi)) + 0.5) * in_width - 0.5
            fy = (0.5 - source_lat / math.pi) * in_height - 0.5
            x0f, y0f = np.floor(fx), np.floor(fy)
            x0, y0 = x0f.astype(np.int64), y0f.astype(np.int64)
            ax, ay = fx - x0f, fy - y0f
            xa, xb = x0 % in_width, (x0 + 1) % in_width
            ya, yb = np.clip(y0, 0, in_height - 1), np.clip(y0 + 1, 0, in_height - 1)
            top = source[ya, xa] * (1.0 - ax[:, None]) + source[ya, xb] * ax[:, None]
            bottom = source[yb, xa] * (1.0 - ax[:, None]) + source[yb, xb] * ax[:, None]
            output[oy, ox] = math.pi * np.mean(top * (1.0 - ay[:, None]) + bottom * ay[:, None], axis=0)
    if not np.isfinite(output).all():
        raise ValueError('filtered radiance is nonfinite')
    return output
