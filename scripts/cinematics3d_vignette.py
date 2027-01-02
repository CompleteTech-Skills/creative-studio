"""Apply a bounded display-space vignette to straight or premultiplied RGBA.

``apply_vignette`` accepts an unmasked floating H x W x 4 NumPy array whose
RGB values are normalized display samples in [0, 1] and whose alpha is coverage
in [0, 1]. Radius is measured from the image center in units of the center to
corner distance. Pixel centers are at integer coordinates (x, y), so the center
is ((width - 1) / 2, (height - 1) / 2), including for odd and even dimensions.
The vignette starts at ``radius`` and uses a smoothstep fade to zero at the
farthest corner. Alpha is copied exactly. Transparent pixels have their RGB
cleared in active processing so hidden color cannot survive as visible edge
color if coverage changes later. Disabled and zero-strength effects return an
unchanged copy. No display conversion or file access is performed.
"""
from __future__ import annotations

import numpy as np

from cinematics3d_contracts import validate_document
from rig_errors import require

MAX_PIXELS = 1_000_000


def apply_vignette(pixels, effect, *, alpha):
    """Apply one validated display-space vignette to a bounded RGBA image.

    ``alpha`` must be ``'straight'`` or ``'premultiplied'``. The same spatial
    multiplier is applied to RGB in either representation; alpha remains
    unchanged. The input array is never modified.
    """
    effect = validate_document(effect)
    require(effect['kind'] == 'cinematics3d-effect'
            and effect['operation']['type'] == 'vignette',
            'VIGNETTE_EFFECT', 'Expected a vignette effect document.')
    require(alpha in ('straight', 'premultiplied'), 'VIGNETTE_ALPHA',
            'Expected straight or premultiplied alpha.')
    require(isinstance(pixels, np.ndarray) and not np.ma.isMaskedArray(pixels),
            'VIGNETTE_PIXELS', 'Expected an unmasked NumPy array.')
    require(pixels.ndim == 3 and pixels.shape[2] == 4
            and pixels.dtype in (np.dtype('float32'), np.dtype('float64')),
            'VIGNETTE_PIXELS', 'Expected an unmasked H x W x 4 float32 or float64 array.')
    height, width, _ = pixels.shape
    require(height > 0 and width > 0 and height * width <= MAX_PIXELS,
            'VIGNETTE_LIMIT', 'Image must contain between 1 and 1,000,000 pixels.')
    result = np.array(pixels, dtype=np.float64, copy=True)
    require(bool(np.isfinite(result).all()), 'VIGNETTE_PIXELS', 'Pixels must be finite.')
    require(bool(((result[..., :3] >= 0) & (result[..., :3] <= 1)).all()),
            'VIGNETTE_PIXELS', 'Display RGB samples must be in [0, 1].')
    coverage = result[..., 3]
    require(bool(((coverage >= 0) & (coverage <= 1)).all()),
            'VIGNETTE_ALPHA', 'Alpha must be in [0, 1].')
    params = effect['operation']['parameters']
    strength = params['strength'] if effect['enabled'] else 0
    if strength == 0:
        return result

    radius = params['radius']
    yy, xx = np.ogrid[:height, :width]
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    half_diagonal = np.hypot(center_x, center_y)
    if half_diagonal == 0:
        return result
    distance = np.hypot((xx - center_x) / half_diagonal,
                        (yy - center_y) / half_diagonal)
    # Radius >= 1 leaves no pixels outside the fade region. The max distance
    # can be slightly above one for rectangular images because each corner's
    # offsets are not necessarily both the largest axis offsets (they are here
    # symmetric); clamp the normalized distance to the documented corner unit.
    distance = np.minimum(distance, 1.0)
    span = max(1.0 - radius, np.finfo(np.float64).eps)
    t = np.clip((distance - radius) / span, 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    factor = 1.0 - strength * smooth
    result[..., :3] *= factor[..., None]
    result[..., :3][coverage == 0] = 0.0
    return result
