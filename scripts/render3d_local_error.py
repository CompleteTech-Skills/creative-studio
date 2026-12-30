"""Bounded-memory local RGBA error measurement for Render3D comparisons."""
from __future__ import annotations

from typing import NamedTuple
import operator

import numpy as np


class LocalRGBAError(NamedTuple):
    """Largest local RMSE and its top-left ``(row, column)`` location."""

    rmse: float
    location: tuple[int, int]


def _pixels(value, label):
    try:
        pixels = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{label} pixels must be numeric RGBA data') from None
    if pixels.ndim != 3 or pixels.shape[2] != 4 or not pixels.shape[0] or not pixels.shape[1]:
        raise ValueError(f'{label} image dimensions must be nonempty H x W x 4 RGBA')
    if not np.isfinite(pixels).all():
        raise ValueError(f'{label} pixels must be finite')
    if np.any(pixels < 0.0) or np.any(pixels > 1.0):
        raise ValueError(f'{label} pixel values must be in range [0, 1]')
    return pixels


def max_local_rgba_rmse(reference_rgba, candidate_rgba, window_size=8):
    """Measure the greatest RGBA RMSE over all square window placements.

    If the requested side does not fit, use the whole image as one region;
    that region may be rectangular. Locations are visited in row-major order;
    exact ties therefore return the earliest top-left coordinate. Scratch
    arrays are row-sized, avoiding a tensor containing all overlapping image
    patches.
    """
    try:
        size = operator.index(window_size)
    except TypeError:
        raise ValueError('window_size must be a positive integer') from None
    if isinstance(window_size, (bool, np.bool_)) or size <= 0:
        raise ValueError('window_size must be a positive integer')

    reference = _pixels(reference_rgba, 'reference')
    candidate = _pixels(candidate_rgba, 'candidate')
    if reference.shape != candidate.shape:
        raise ValueError('image dimensions and shape must match')

    height, width, _ = reference.shape
    if size > min(height, width):
        window_height, window_width = height, width
    else:
        window_height = window_width = size
    placements = width - window_width + 1
    divisor = float(window_height * window_width * 4)
    best_sum = -1.0
    best_location = (0, 0)

    # Each placement row is reduced from one input row at a time. This uses
    # O(width) temporary memory, regardless of image height or window count.
    for top in range(height - window_height + 1):
        vertical = np.zeros(width, dtype=np.float64)
        for row in range(top, top + window_height):
            delta = reference[row] - candidate[row]
            vertical += np.sum(delta * delta, axis=1)
        horizontal = np.cumsum(vertical, dtype=np.float64)
        sums = horizontal[window_width - 1:].copy()
        if placements > 1:
            sums[1:] -= horizontal[:-window_width]
        # np.argmax returns the first equal maximum; update only for strict
        # improvement so ties across placement rows stay row-major too.
        local_index = int(np.argmax(sums))
        local_sum = float(sums[local_index])
        if local_sum > best_sum:
            best_sum = local_sum
            best_location = (top, local_index)

    return LocalRGBAError(float(np.sqrt(max(best_sum, 0.0) / divisor)), best_location)
