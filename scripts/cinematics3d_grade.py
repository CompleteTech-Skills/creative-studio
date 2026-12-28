"""Bounded, in-memory scene-linear sRGB color grade; no display transform.

``apply_grade`` accepts an H x W x 4 float32/float64 NumPy array of straight
RGBA, with finite RGB (including negative and HDR values) and alpha in [0, 1].
Masked arrays are unsupported.
It returns an independent float64 array and never changes either input. Hidden
RGB under zero alpha is graded too; alpha is copied unchanged.

For each RGB channel, in order: add lift, multiply by gain, apply signed
power sign(x)*abs(x)**(1/gamma), apply contrast around scene-linear 0.18,
then scale chroma around linear-sRGB luminance (0.2126 R + 0.7152 G +
0.0722 B). Signed power extends gamma to negative channels without clipping.
No RGB clamping, gamut mapping, or display encoding is performed. Overflow or
other nonfinite intermediate or final results are rejected. Disabled effects
still undergo contract and pixel validation, then return a copy unchanged.
"""
from __future__ import annotations

import numpy as np

from cinematics3d_contracts import validate_document
from rig_errors import require

MAX_PIXELS = 1_000_000


def apply_grade(pixels, effect):
    """Execute one validated color-grade effect on a bounded straight-RGBA image."""
    effect = validate_document(effect)
    require(effect['kind'] == 'cinematics3d-effect' and effect['operation']['type'] == 'color-grade',
            'GRADE_EFFECT', 'Expected a color-grade effect document.')
    require(isinstance(pixels, np.ndarray) and not np.ma.isMaskedArray(pixels),
            'GRADE_PIXELS', 'Expected an unmasked NumPy array.')
    pixels = np.asarray(pixels)
    require(pixels.ndim == 3 and pixels.shape[2] == 4
            and pixels.dtype in (np.dtype('float32'), np.dtype('float64')),
            'GRADE_PIXELS', 'Expected an unmasked H x W x 4 float32 or float64 array.')
    height, width, _ = pixels.shape
    require(height > 0 and width > 0 and height * width <= MAX_PIXELS,
            'GRADE_LIMIT', 'Image must contain between 1 and 1,000,000 pixels.')
    result = np.array(pixels, dtype=np.float64, copy=True)
    require(bool(np.isfinite(result).all()), 'GRADE_PIXELS', 'Pixels must be finite.')
    alpha = result[..., 3]
    require(bool(((alpha >= 0) & (alpha <= 1)).all()),
            'GRADE_ALPHA', 'Straight alpha must be in [0, 1].')
    if not effect['enabled']:
        return result
    params = effect['operation']['parameters']
    rgb = result[..., :3]
    with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
        if params['lift'] != 0:
            rgb = rgb + params['lift']
            require(bool(np.isfinite(rgb).all()), 'GRADE_NONFINITE', 'Lift produced nonfinite values.')
        if params['gain'] != 1:
            rgb = rgb * params['gain']
            require(bool(np.isfinite(rgb).all()), 'GRADE_NONFINITE', 'Gain produced nonfinite values.')
        if params['gamma'] != 1:
            rgb = np.sign(rgb) * np.power(np.abs(rgb), 1.0 / params['gamma'])
            require(bool(np.isfinite(rgb).all()), 'GRADE_NONFINITE', 'Gamma produced nonfinite values.')
        if params['contrast'] != 1:
            rgb = (rgb - 0.18) * params['contrast'] + 0.18
            require(bool(np.isfinite(rgb).all()), 'GRADE_NONFINITE', 'Contrast produced nonfinite values.')
        if params['saturation'] != 1:
            luminance = (rgb[..., 0:1] * 0.2126 + rgb[..., 1:2] * 0.7152 + rgb[..., 2:3] * 0.0722)
            rgb = luminance + params['saturation'] * (rgb - luminance)
            require(bool(np.isfinite(rgb).all()), 'GRADE_NONFINITE', 'Saturation produced nonfinite values.')
    result[..., :3] = rgb
    return result
