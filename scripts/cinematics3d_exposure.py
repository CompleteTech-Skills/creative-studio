"""Bounded numeric exposure for scene-linear RGBA samples.

``apply_exposure`` accepts an H x W x 4 float32/float64 NumPy array with
finite RGB values (including negative and HDR values) and alpha in [0, 1].
The caller must identify the alpha representation as ``straight`` or
``premultiplied``. RGB values are scaled as supplied; no alpha conversion,
unassociation, display transform, or clipping is performed. In particular,
hidden RGB under zero alpha is retained and exposed, while alpha is copied
unchanged. Results are independent float64 arrays. Nonfinite results are
rejected, and disabled effects still validate their effect and pixel input.
"""
from __future__ import annotations

import numpy as np

from cinematics3d_contracts import validate_document
from rig_errors import require

MAX_PIXELS = 1_000_000


def apply_exposure(pixels, effect, *, alpha='straight'):
    """Apply an authored stop value once to bounded scene-linear RGBA pixels.

    ``alpha`` explicitly states whether RGB is straight or premultiplied.
    Exposure scales the supplied RGB representation directly and preserves
    alpha; fully transparent hidden RGB is retained and scaled as well.
    """
    effect = validate_document(effect)
    require(effect['kind'] == 'cinematics3d-effect'
            and effect['operation']['type'] == 'exposure',
            'EXPOSURE_EFFECT', 'Expected an exposure effect document.')
    require(isinstance(alpha, str) and alpha in ('straight', 'premultiplied'), 'EXPOSURE_ALPHA_MODE',
            'Alpha representation must be straight or premultiplied.')
    require(isinstance(pixels, np.ndarray) and not np.ma.isMaskedArray(pixels),
            'EXPOSURE_PIXELS', 'Expected an unmasked NumPy array.')
    pixels = np.asarray(pixels)
    require(pixels.ndim == 3 and pixels.shape[2] == 4
            and pixels.dtype in (np.dtype('float32'), np.dtype('float64')),
            'EXPOSURE_PIXELS', 'Expected an unmasked H x W x 4 float32 or float64 array.')
    height, width, _ = pixels.shape
    require(height > 0 and width > 0 and height * width <= MAX_PIXELS,
            'EXPOSURE_LIMIT', 'Image must contain between 1 and 1,000,000 pixels.')

    result = np.array(pixels, dtype=np.float64, copy=True)
    require(bool(np.isfinite(result).all()), 'EXPOSURE_PIXELS', 'Pixels must be finite.')
    require(bool(((result[..., 3] >= 0) & (result[..., 3] <= 1)).all()),
            'EXPOSURE_ALPHA', 'Alpha must be in [0, 1].')
    if not effect['enabled']:
        return result

    stops = effect['operation']['parameters']['stops']
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        factor = 2.0 ** stops
        result[..., :3] *= factor
    require(bool(np.isfinite(result[..., :3]).all()), 'EXPOSURE_NONFINITE',
            'Exposure produced nonfinite values.')
    return result
