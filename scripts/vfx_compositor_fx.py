"""In-memory scene-linear RGB heat distortion and distance haze.

RGB is an H x W x 3 float32 array; depth is registered nonnegative camera
distance with shape H x W. Optional masks are H x W coverage in [0, 1].
Coordinates are pixel centers, X right and Y down. Heat samples outside the
image by clamping coordinates to the nearest edge. It uses a two-octave,
time-varying curl field, with displacement reduced by 1/(1 + depth). The
frequency is in radians per pixel and amplitude is in pixels. Haze uses
T = exp(-density * depth), composited toward a constant linear scatter color;
mask coverage scales the optical depth. Neither operation clips HDR values.
No input is mutated. NumPy is imported only when an operation is called.
"""
import math


def _number(value, name, low, high):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite number') from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} must be between {low} and {high}')
    return value


def _inputs(rgb, depth, mask):
    import numpy as np

    rgb = np.asarray(rgb)
    if (rgb.dtype != np.float32 or rgb.ndim != 3 or rgb.shape[2] != 3
            or not rgb.shape[0] or not rgb.shape[1] or not np.isfinite(rgb).all()):
        raise ValueError('rgb must be a nonempty finite H x W x 3 float32 array')
    try:
        depth = np.asarray(depth, dtype=np.float64)
        mask = None if mask is None else np.asarray(mask, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('depth and mask must be numeric arrays') from exc
    if depth.shape != rgb.shape[:2] or not np.isfinite(depth).all() or (depth < 0).any():
        raise ValueError('depth must be finite, nonnegative and registered to rgb')
    if mask is not None and (mask.shape != depth.shape or not np.isfinite(mask).all()
                             or (mask < 0).any() or (mask > 1).any()):
        raise ValueError('mask must be registered finite coverage in [0, 1]')
    return rgb, depth, mask


def apply_heat_haze(rgb, depth, mask=None, time_s=0, amplitude_px=0, freq=0.1):
    """Return an animated bilinear warp; zero-coverage pixels remain bit-identical."""
    import numpy as np

    rgb, depth, mask = _inputs(rgb, depth, mask)
    time_s = _number(time_s, 'time_s', -1e6, 1e6)
    amplitude_px = _number(amplitude_px, 'amplitude_px', 0, 1e6)
    freq = _number(freq, 'freq', 0, 1e6)
    if amplitude_px == 0 or (mask is not None and not mask.any()):
        return rgb.copy()
    h, w = depth.shape
    y, x = np.indices((h, w), dtype=np.float64)
    # Derivatives of a sum of sinusoidal stream functions form a curl field.
    dx = (np.cos(y * freq + time_s) + 0.5 * np.cos(2 * y * freq - 0.7 * time_s)) / 1.5
    dy = -(np.cos(x * freq - 0.8 * time_s) + 0.5 * np.cos(2 * x * freq + time_s)) / 1.5
    strength = amplitude_px / (1.0 + depth)
    if mask is not None:
        strength *= mask
    sx = np.clip(x + dx * strength, 0, w - 1)
    sy = np.clip(y + dy * strength, 0, h - 1)
    x0, y0 = sx.astype(np.intp), sy.astype(np.intp)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx, wy = (sx - x0)[..., None], (sy - y0)[..., None]
    top = rgb[y0, x0].astype(np.float64) * (1 - wx) + rgb[y0, x1].astype(np.float64) * wx
    bottom = rgb[y1, x0].astype(np.float64) * (1 - wx) + rgb[y1, x1].astype(np.float64) * wx
    result = (top * (1 - wy) + bottom * wy).astype(np.float32)
    if mask is not None:
        result[mask == 0] = rgb[mask == 0]
    return result


def apply_aerial_haze(rgb, depth, scatter_rgb, density, mask=None):
    """Return exponential distance extinction toward a constant scatter color."""
    import numpy as np

    rgb, depth, mask = _inputs(rgb, depth, mask)
    density = _number(density, 'density', 0, 1e6)
    try:
        scatter = np.asarray(scatter_rgb, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('scatter_rgb must contain three finite float32-range values') from exc
    if scatter.shape != (3,) or not np.isfinite(scatter).all() or (np.abs(scatter) > np.finfo(np.float32).max).any():
        raise ValueError('scatter_rgb must contain three finite float32-range values')
    if density == 0:
        return rgb.copy()
    # Multiplication can overflow for very large finite depths; infinity means
    # complete extinction and is well-defined in the exponential.
    with np.errstate(over='ignore'):
        covered_depth = depth if mask is None else depth * mask
        optical_depth = covered_depth * density
    transmittance = np.exp(-optical_depth)[..., None]
    scatter_weight = -np.expm1(-optical_depth)[..., None]
    result = (rgb.astype(np.float64) * transmittance + scatter * scatter_weight).astype(np.float32)
    if mask is not None:
        result[mask == 0] = rgb[mask == 0]
    return result
