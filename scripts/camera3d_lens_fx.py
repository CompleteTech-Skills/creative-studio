"""Offline Brown-Conrady image warp, independent of projection and calibration.

Version 1 coordinates are normalized pixel centers: 0 and 1 are the first and
last centers on each axis (a one-pixel axis uses 0.5). The optical center lies
in [0, 1]. Horizontal offsets are multiplied by the anamorphic ratio before
Brown-Conrady distortion and divided by it afterwards. Positive radial k1
moves points outwards. Inverse sampling solves for the undistorted source point;
RGB scales multiply its offset from the center independently. Alpha uses the
unscaled source point. Bilinear samples clamp to the nearest edge, and uint8
results round to nearest integer. Inputs are straight, not premultiplied, alpha.
Inverse sampling raises ValueError when the bounded solver fails to converge;
an accepted root meets the residual tolerance but may be singular or non-unique.
Callers must choose coefficients that avoid folds when a unique inverse is needed.
No partial image or invalid coordinate is returned. Identity produces an exact copy.
"""
from collections.abc import Sequence
from dataclasses import dataclass, fields
import math

import numpy as np
from PIL import Image

MAX_PIXELS = 1_000_000
MAX_DIMENSION = 16384
_MAX_COORD = 1e6


@dataclass(frozen=True)
class LensProfile:
    """Versioned lens-distortion-profile; channel scales are source offsets."""
    cx: float = .5
    cy: float = .5
    anamorphic_ratio: float = 1.0
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    scale_r: float = 1.0
    scale_g: float = 1.0
    scale_b: float = 1.0
    schema_version: int = 1
    kind: str = 'lens-distortion-profile'

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != 1 or self.kind != 'lens-distortion-profile':
            raise ValueError('unsupported lens-distortion-profile version or kind')
        for f in fields(self):
            if f.name in ('schema_version', 'kind'):
                continue
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'{f.name} must be finite')
        if not (0 <= self.cx <= 1 and 0 <= self.cy <= 1):
            raise ValueError('optical center must be normalized')
        if not (1e-6 <= self.anamorphic_ratio <= 1e6):
            raise ValueError('anamorphic ratio is out of bounds')
        if not all(0 < s <= 1e6 for s in (self.scale_r, self.scale_g, self.scale_b)):
            raise ValueError('channel scales must be positive and bounded')


def _points(points):
    # Inspect arrays before casting and bound nested sequences before NumPy can
    # materialize them. Count containers as well as values, including empties.
    values_left = MAX_PIXELS * 2
    nodes_left = MAX_PIXELS * 4 + 64

    def bounded(value, depth=0):
        nonlocal values_left, nodes_left
        nodes_left -= 1
        if nodes_left < 0 or depth > 32:
            raise ValueError('points must have shape (..., 2) and bounded size')
        if isinstance(value, np.ndarray):
            values_left -= value.size
            if values_left < 0:
                raise ValueError('points must have shape (..., 2) and bounded size')
            return value
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            if len(value) > nodes_left:
                raise ValueError('points must have shape (..., 2) and bounded size')
            return [bounded(value[i], depth + 1) for i in range(len(value))]
        if not np.isscalar(value):
            raise ValueError('points must be arrays or bounded sequences')
        values_left -= 1
        if values_left < 0:
            raise ValueError('points must have shape (..., 2) and bounded size')
        return value

    if isinstance(points, np.ndarray) and (points.ndim < 1 or points.shape[-1] != 2 or points.size > MAX_PIXELS * 2):
        raise ValueError('points must have shape (..., 2) and bounded size')
    a = np.asarray(bounded(points), dtype=np.float64)
    if a.ndim < 1 or a.shape[-1] != 2 or a.size > MAX_PIXELS * 2:
        raise ValueError('points must have shape (..., 2) and bounded size')
    if not np.isfinite(a).all() or np.any(np.abs(a) > _MAX_COORD):
        raise ValueError('points must be finite and bounded')
    return a


def _forward(points, p, jacobian=False):
    x = (points[..., 0] - p.cx) * p.anamorphic_ratio
    y = points[..., 1] - p.cy
    r2 = x*x + y*y
    radial = 1 + r2*(p.k1 + r2*(p.k2 + r2*p.k3))
    dx = x*radial + 2*p.p1*x*y + p.p2*(r2 + 2*x*x)
    dy = y*radial + p.p1*(r2 + 2*y*y) + 2*p.p2*x*y
    result = np.stack((p.cx + dx/p.anamorphic_ratio, p.cy + dy), axis=-1)
    if not jacobian:
        return result
    slope = p.k1 + 2*p.k2*r2 + 3*p.k3*r2*r2
    a = radial + 2*x*x*slope + 2*p.p1*y + 6*p.p2*x
    b = (2*x*y*slope + 2*p.p1*x + 2*p.p2*y) / p.anamorphic_ratio
    c = (2*x*y*slope + 2*p.p1*x + 2*p.p2*y) * p.anamorphic_ratio
    d = radial + 2*y*y*slope + 6*p.p1*y + 2*p.p2*x
    return result, a, b, c, d


def distort_points(points, profile):
    """Map undistorted normalized points forward; reject overflow."""
    with np.errstate(all='ignore'):
        result = _forward(_points(points), profile)
    return _points(result)


def inverse_points(points, profile, *, max_iterations=30, tolerance=1e-10):
    """Newton solve near the supplied point; raise if any point fails to converge.

    Distortion can fold, so convergence identifies a local root, not a guarantee
    of uniqueness. Iterations, coordinate magnitude, and residual are bounded.
    """
    target = _points(points)
    if type(max_iterations) is not int or not 1 <= max_iterations <= 100:
        raise ValueError('max_iterations must be between 1 and 100')
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0 < tolerance <= 1e-3:
        raise ValueError('invalid tolerance')
    guess = target.copy()
    with np.errstate(all='ignore'):
        for _ in range(max_iterations):
            mapped, a, b, c, d = _forward(guess, profile, True)
            residual = mapped - target
            done = np.max(np.abs(residual), axis=-1) <= tolerance
            if np.all(done):
                return _points(guess)
            det = a*d - b*c
            bad = (~done) & ((~np.isfinite(det)) | (np.abs(det) < 1e-14))
            if np.any(bad):
                raise ValueError('inverse distortion did not converge')
            safe = np.where(done, 1, det)
            sx = (d*residual[..., 0] - b*residual[..., 1]) / safe
            sy = (-c*residual[..., 0] + a*residual[..., 1]) / safe
            guess -= np.stack((np.where(done, 0, sx), np.where(done, 0, sy)), axis=-1)
            if not np.isfinite(guess).all() or np.any(np.abs(guess) > _MAX_COORD):
                raise ValueError('inverse distortion did not converge')
        residual = _forward(guess, profile) - target
        if not np.isfinite(residual).all() or np.any(np.abs(residual) > tolerance):
            raise ValueError('inverse distortion did not converge')
    return _points(guess)


def _sample(source, points, channel):
    h, w = source.shape[:2]
    x = np.clip(points[..., 0], 0, 1) * (w - 1)
    y = np.clip(points[..., 1], 0, 1) * (h - 1)
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    return ((1-fy)*((1-fx)*source[y0, x0, channel] + fx*source[y0, x1, channel])
            + fy*((1-fx)*source[y1, x0, channel] + fx*source[y1, x1, channel]))


def apply_lens_fx(image, profile):
    """Return a new RGB or RGBA Pillow image; work in bounded row batches."""
    if not isinstance(image, Image.Image) or image.mode not in ('RGB', 'RGBA'):
        raise ValueError('image must be an RGB or RGBA Pillow image')
    w, h = image.size
    if w < 1 or h < 1 or w > MAX_DIMENSION or h > MAX_DIMENSION or w*h > MAX_PIXELS:
        raise ValueError('image dimensions exceed bounds')
    if not isinstance(profile, LensProfile):
        raise ValueError('expected LensProfile')
    if all(getattr(profile, name) == 0 for name in ('k1', 'k2', 'k3', 'p1', 'p2')) and all(
            getattr(profile, name) == 1 for name in ('scale_r', 'scale_g', 'scale_b')):
        return image.copy()
    source = np.asarray(image)
    out = np.empty_like(source)
    center = np.array([profile.cx, profile.cy])
    xs = np.linspace(0, 1, w) if w > 1 else np.array([.5])
    for start in range(0, h, 32):
        stop = min(h, start + 32)
        ys = np.arange(start, stop) / (h - 1) if h > 1 else np.array([.5])
        xx, yy = np.meshgrid(xs, ys)
        mapped = inverse_points(np.stack((xx, yy), axis=-1), profile)
        for channel, scale in enumerate((profile.scale_r, profile.scale_g, profile.scale_b)):
            coords = center + (mapped - center)*scale
            out[start:stop, :, channel] = np.rint(_sample(source, coords, channel)).astype(np.uint8)
        if image.mode == 'RGBA':
            out[start:stop, :, 3] = np.rint(_sample(source, mapped, 3)).astype(np.uint8)
    return Image.fromarray(out)
