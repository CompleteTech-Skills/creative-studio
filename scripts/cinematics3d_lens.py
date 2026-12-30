"""Bounded floating scene-linear lens post process for Cinematics3D documents.

The document's artistic distortion is mapped to Brown-Conrady k1 and its
dispersion to small RGB source-coordinate offsets. This is a compositor
stylization; camera3d_lens_fx remains authoritative for point mapping.
"""
from __future__ import annotations

import math

from camera3d_lens_fx import LensProfile, inverse_points
from cinematics3d_contracts import validate_document

MAX_PIXELS = 1_000_000
MAX_OVERSCAN = 4.0


def _sample_covered(np, source, points, channel, alpha_mode):
    """Bilinear sample a color through coverage, ignoring hidden RGB."""
    h, w = source.shape[:2]
    x, y = points[..., 0] * (w - 1), points[..., 1] * (h - 1)
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    weights = ((1-fy)*(1-fx), (1-fy)*fx, fy*(1-fx), fy*fx)
    coords = ((y0,x0),(y0,x1),(y1,x0),(y1,x1))
    alpha = [source[yy, xx, 3] for yy, xx in coords]
    coverage = sum(weight * a for weight, a in zip(weights, alpha))
    coverage = np.where(inside, coverage, 0.0)
    colors = [source[yy, xx, channel] for yy, xx in coords]
    if alpha_mode == 'straight':
        premul = sum(weight * a * color for weight, a, color in zip(weights, alpha, colors))
    else:
        premul = sum(weight * color for weight, color in zip(weights, colors))
    value = np.divide(premul, coverage, out=np.zeros_like(coverage), where=coverage > 0)
    return value, coverage, inside


def apply_lens_effect(rgba, effect, *, center=(.5, .5), overscan=0.0,
                      crop=True, alpha='straight'):
    """Warp floating HxWx4 RGBA and return ``(pixels, valid_mask)``.

    ``crop=False`` expands output dimensions and destination coordinates around
    the normalized center. ``crop=True`` returns the original output window.
    Invalid/outside samples have
    zero alpha and are separately false in the returned mask.
    """
    import numpy as np

    effect = validate_document(effect)
    if effect['kind'] != 'cinematics3d-effect' or effect['operation']['type'] != 'lens-distortion':
        raise ValueError('expected a lens-distortion effect document')
    if alpha not in ('straight', 'premultiplied'):
        raise ValueError('alpha must be straight or premultiplied')
    if (not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] != 4 or
            not 1 <= rgba.shape[0] * rgba.shape[1] <= MAX_PIXELS):
        raise ValueError('rgba must be a bounded HxWx4 array')
    if not np.issubdtype(rgba.dtype, np.floating) or not np.isfinite(rgba).all():
        raise ValueError('rgba must contain finite floating samples')
    if not np.isfinite(rgba[..., 3]).all() or np.any((rgba[..., 3] < 0) | (rgba[..., 3] > 1)):
        raise ValueError('alpha must be in [0, 1]')
    if (not isinstance(center, (tuple, list)) or len(center) != 2 or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in center)):
        raise ValueError('center must be a normalized pair')
    if isinstance(overscan, bool) or not isinstance(overscan, (int, float)) or not math.isfinite(overscan) or not 0 <= overscan <= MAX_OVERSCAN:
        raise ValueError('overscan is out of bounds')
    if type(crop) is not bool:
        raise ValueError('crop must be boolean')
    params = effect['operation']['parameters']
    if not effect['enabled']:
        return rgba.copy(), np.ones(rgba.shape[:2], dtype=bool)
    distortion, dispersion = params['distortion'], params['dispersion']
    cx, cy = map(float, center)
    profile = LensProfile(cx=cx, cy=cy, k1=float(distortion))
    h, w = rgba.shape[:2]
    extent = 1 + 2 * float(overscan)
    out_h = h if crop else max(1, int(round(h * extent)))
    out_w = w if crop else max(1, int(round(w * extent)))
    if out_h * out_w > MAX_PIXELS:
        raise ValueError('overscanned output exceeds the pixel limit')
    xs = np.linspace(0, 1, out_w) if out_w > 1 else np.array([.5])
    ys = np.linspace(0, 1, out_h) if out_h > 1 else np.array([.5])
    xx, yy = np.meshgrid(xs, ys)
    if crop:
        ox, oy = xx, yy
    else:
        ox, oy = (xx-cx)*extent+cx, (yy-cy)*extent+cy
    destination = np.stack((ox, oy), axis=-1)
    # Inverse lens map yields undistorted source coordinates.
    mapped = inverse_points(destination, profile)
    out = np.zeros((out_h, out_w, 4), dtype=np.result_type(rgba.dtype, np.float64))
    valid = None
    for channel, scale in enumerate((1 - dispersion, 1.0, 1 + dispersion)):
        coords = np.stack((cx + (mapped[..., 0]-cx)*scale,
                           cy + (mapped[..., 1]-cy)*scale), axis=-1)
        value, coverage, inside = _sample_covered(np, rgba, coords, channel, alpha)
        value = np.where(inside, value, 0.0)
        out[..., channel] = value if alpha == 'straight' else value * coverage
        if channel == 1:
            out[..., 3] = coverage
            valid = inside
    out[out[..., 3] == 0, :3] = 0
    return out, valid
