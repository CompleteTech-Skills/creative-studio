"""A deterministic scene-linear glare streak for local RGBA compositing.

The bright pass keeps the source hue and extracts the fraction above the
largest nonnegative RGB channel's threshold. It is weighted by source coverage,
then spread along ``streaks`` evenly spaced unoriented directions. Each ray has
four integer-distance taps on either side of its center; nearest-pixel
coordinates make the kernel deterministic. All taps have equal weight, including
the center, so the kernel is normalized by ``1 + 8 * streaks``. Samples outside
the frame are zero and the kernel is not renormalized at edges.

The operation consumes and returns scene-linear RGBA float arrays. It preserves
alpha, signed source values and highlights above one. Straight and
premultiplied alpha use the same covered-light convention as bloom/glow. It is
a local compositor effect; no backend probing or display transform is performed.
"""
from __future__ import annotations

import math

import numpy as np

from cinematics3d_contracts import validate_document

MAX_PIXELS = 2_000_000
MAX_FILTER_SAMPLES = 64_000_000
RAY_RADIUS = 4


def _shift_add(destination, source, dx, dy, weight):
    """Add a translated source plane, with zeros beyond its edges."""
    height, width = source.shape[:2]
    sy0, sy1 = max(0, -dy), min(height, height - dy)
    sx0, sx1 = max(0, -dx), min(width, width - dx)
    if sy0 < sy1 and sx0 < sx1:
        destination[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] += (
            source[sy0:sy1, sx0:sx1] * weight)


def _streak(light, streaks):
    height, width, channels = light.shape
    result = np.zeros_like(light)
    weight = 1.0 / (1 + 2 * RAY_RADIUS * streaks)
    result += light * weight
    for direction in range(streaks):
        angle = math.pi * direction / streaks
        dx_unit, dy_unit = math.cos(angle), math.sin(angle)
        for distance in range(1, RAY_RADIUS + 1):
            dx = int(math.floor(dx_unit * distance + 0.5))
            dy = int(math.floor(dy_unit * distance + 0.5))
            _shift_add(result, light, dx, dy, weight)
            _shift_add(result, light, -dx, -dy, weight)
    return result


def apply_effect(frame, effect, *, alpha):
    """Return a new float64 frame after one validated glare effect."""
    effect = validate_document(effect)
    if effect['kind'] != 'cinematics3d-effect' or effect['operation']['type'] != 'glare':
        raise ValueError('Expected a glare effect document')
    if alpha not in ('straight', 'premultiplied'):
        raise ValueError('Expected straight or premultiplied alpha')
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 4
            or not np.issubdtype(frame.dtype, np.floating)):
        raise ValueError('Expected a floating H x W x 4 frame')
    height, width = frame.shape[:2]
    if not height or not width or height * width > MAX_PIXELS:
        raise ValueError('Frame exceeds pixel budget or is empty')
    params = effect['operation']['parameters']
    streaks = params['streaks']
    if type(streaks) is not int or not 2 <= streaks <= 16:
        raise ValueError('Streak count must be an integer from 2 to 16')
    # Check the operation's maximum number of filter samples before making a
    # float64 copy or any filter buffers.
    if height * width * (1 + 2 * RAY_RADIUS * streaks) > MAX_FILTER_SAMPLES:
        raise ValueError('Glare exceeds work budget')
    if (not np.isfinite(frame).all() or np.any(frame[..., 3] < 0)
            or np.any(frame[..., 3] > 1)):
        raise ValueError('Frame must be finite with alpha in [0, 1]')
    limit = np.finfo(np.float64).max
    if np.any(frame > limit) or np.any(frame < -limit):
        raise ValueError('Frame values exceed numeric range')
    with np.errstate(under='ignore'):
        result = frame.astype(np.float64, copy=True)
    if not np.can_cast(frame.dtype, np.float64, casting='safe') and not np.array_equal(frame, result):
        raise ValueError('Frame values must be exactly representable in float64')
    if not effect['enabled']:
        return result
    coverage = result[..., 3:4]
    rgb = np.where(coverage > 0, result[..., :3], 0)
    premultiplied = alpha == 'premultiplied'
    with np.errstate(under='ignore'):
        cutoff = params['threshold'] * coverage if premultiplied else params['threshold']
        peak = np.maximum(np.max(rgb, axis=2, keepdims=True), 0)
        excess = np.maximum(peak - cutoff, 0)
        fraction = np.zeros_like(peak)
        np.divide(excess, peak, out=fraction, where=peak > 0)
        light = rgb * fraction
        if not premultiplied:
            light *= coverage
        streak = _streak(light, streaks)
        destination = coverage if premultiplied else (coverage > 0)
        result[..., :3] += streak * destination
    if not np.isfinite(result).all():
        raise ValueError('Frame values exceed numeric range')
    return result
