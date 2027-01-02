"""Bounded scene-linear HDR halation for Cinematics3D RGBA frames.

Halation extracts the portion of the largest scene-linear channel above 1.0,
then spreads that energy with a separable 9 by 9 box filter (radius 4 pixels).
The filter has uniform weights and treats samples outside the image as zero;
it does not wrap or renormalize edge windows. The fringe is warm: extracted
light is tinted (1.0, 0.35, 0.08) before filtering. Strength scales the result.
The operation belongs before display conversion, in the linear-composite stage.
Coverage is preserved and both straight and premultiplied RGBA are supported.
"""
from __future__ import annotations

import numpy as np

from cinematics3d_contracts import validate_document
from cinematics3d_bloom import MAX_PIXELS, _box_axis

RADIUS = 4
THRESHOLD = 1.0
TINT = np.array((1.0, 0.35, 0.08), dtype=np.float64)


def apply_effect(frame, effect, *, alpha):
    """Return a new frame with one validated scene-linear halation effect.

    ``frame`` is a finite floating H x W x 4 array; alpha is either
    ``straight`` or ``premultiplied``. Hidden RGB under zero coverage does not
    contribute. The input is never modified.
    """
    validate_document(effect)
    if effect['kind'] != 'cinematics3d-effect' or effect['operation']['type'] != 'halation':
        raise ValueError('Expected a halation effect document')
    if alpha not in ('straight', 'premultiplied'):
        raise ValueError('Expected straight or premultiplied alpha')
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 4
            or not np.issubdtype(frame.dtype, np.floating)):
        raise ValueError('Expected a floating H x W x 4 frame')
    height, width = frame.shape[:2]
    if not height or not width or height * width > MAX_PIXELS:
        raise ValueError('Frame exceeds pixel budget or is empty')
    if not np.isfinite(frame).all() or np.any(frame[..., 3] < 0) or np.any(frame[..., 3] > 1):
        raise ValueError('Frame must be finite with alpha in [0, 1]')
    result = frame.astype(np.float64, copy=True)
    if not np.can_cast(frame.dtype, np.float64, casting='safe') and not np.array_equal(frame, result):
        raise ValueError('Frame values must be exactly representable in float64')
    strength = effect['operation']['parameters']['strength'] if effect['enabled'] else 0
    if strength == 0:
        return result

    coverage = result[..., 3:4]
    rgb = np.where(coverage > 0, result[..., :3], 0.0)
    peak = np.maximum(np.max(rgb, axis=2, keepdims=True), 0.0)
    if alpha == 'premultiplied':
        cutoff = THRESHOLD * coverage
    else:
        cutoff = THRESHOLD
    fraction = np.maximum(peak - cutoff, 0.0)
    np.divide(fraction, peak, out=fraction, where=peak > 0)
    light = rgb * fraction
    if alpha == 'straight':
        light *= coverage
    light *= TINT
    # Bounded, separable filtering; channels stay in covered scene-linear units.
    for channel in range(3):
        plane = light[..., channel:channel + 1]
        plane[:] = _box_axis(_box_axis(plane, RADIUS, 1), RADIUS, 0)

    # Add through destination coverage. Straight input receives an unassociated
    # increment; premultiplied input remains in covered coordinates.
    destination = coverage if alpha == 'premultiplied' else (coverage > 0)
    result[..., :3] += light * (strength * destination)
    if not np.isfinite(result).all():
        raise ValueError('Frame values exceed numeric range')
    return result
