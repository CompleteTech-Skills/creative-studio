"""Pivot-anchored affine squash and shear for RGBA sprites."""
import math


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f'{name} must be a finite number') from None
    if not math.isfinite(result):
        raise ValueError(f'{name} must be a finite number')
    return result


def squash(image, squash_factor, *, shear_x=0, pivot_xy):
    """Return a transformed copy on the original RGBA canvas.

    Coordinates use pixel edges, x right and y down. The forward transform is
    x' = px + (x-px)/factor + shear_x*(y-py), y' = py + factor*(y-py).
    Thus the pivot remains fixed; place it on the bottom edge for ground
    contact. Bilinear inverse sampling uses premultiplied alpha. The canvas
    clips transformed content, and samples outside the source are transparent.
    The identity returns an exact copy, including invisible RGB bytes.
    """
    factor = _finite(squash_factor, 'squash_factor')
    shear = _finite(shear_x, 'shear_x')
    if factor <= 0:
        raise ValueError('squash_factor must be positive')
    try:
        px, py = pivot_xy
    except (TypeError, ValueError):
        raise ValueError('pivot_xy must contain two finite coordinates') from None
    px, py = _finite(px, 'pivot x'), _finite(py, 'pivot y')
    if getattr(image, 'mode', None) != 'RGBA':
        raise ValueError('image must be RGBA')
    if factor == 1 and shear == 0:
        return image.copy()
    try:
        coefficients = (factor, -shear, px - factor * px + shear * py,
                        0, 1 / factor, py - py / factor)
    except OverflowError:
        raise ValueError('transform coefficients must be finite') from None
    if not all(math.isfinite(c) for c in coefficients):
        raise ValueError('transform coefficients must be finite')
    from PIL import Image
    return image.convert('RGBa').transform(
        image.size, Image.Transform.AFFINE, coefficients,
        resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0, 0)
    ).convert('RGBA')
