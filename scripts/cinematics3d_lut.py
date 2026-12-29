"""Apply a hash-bound cinematic 3D LUT to in-memory linear-sRGB pixels.

This numerical adapter does not admit a backend or execute a render. A caller
must declare both encodings and supply the exact bytes named by the effect.
RGBA inputs have straight alpha; lookup clamps RGB to the cube's domain.
"""
from __future__ import annotations

import hashlib

from cinematics3d_contracts import validate_document
from lookdev_cube_lut import MAX_CUBE_BYTES, apply_cube, parse_cube
from rig_errors import require

MAX_PIXELS = 4_194_304
BLOCK_PIXELS = 65_536


def apply_lut(effect, pixels, table_bytes, *, input_encoding, output_encoding):
    """Return a new RGB/RGBA array with the validated LUT effect applied.

    Accept finite float32 or float64 arrays with a nonempty pixel population,
    at most MAX_PIXELS pixels. Both declared encodings must be linear-srgb;
    alpha, when present, is straight and copied unchanged. Disabled effects are
    bypassed, but their reference, table, encodings and pixels are still checked.
    """
    import numpy as np

    effect = validate_document(effect)
    require(effect['kind'] == 'cinematics3d-effect' and effect['operation']['type'] == 'lut',
            'CINEMATICS_LUT_EFFECT', 'Expected a cinematic LUT effect.')
    require(isinstance(input_encoding, str) and isinstance(output_encoding, str)
            and input_encoding == 'linear-srgb' and output_encoding == 'linear-srgb',
            'CINEMATICS_LUT_ENCODING', 'Input and LUT output must both be declared linear-srgb.')
    require(isinstance(table_bytes, bytes) and 0 < len(table_bytes) <= MAX_CUBE_BYTES,
            'CINEMATICS_LUT_BYTES', 'Expected bounded, nonempty cube bytes.')
    require(hashlib.sha256(table_bytes).hexdigest() == effect['inputs'][0]['sha256'],
            'CINEMATICS_LUT_HASH', 'Cube bytes do not match the effect reference.')
    lut = parse_cube(table_bytes)
    require(isinstance(pixels, np.ndarray) and pixels.dtype.type in (np.float32, np.float64)
            and pixels.ndim >= 1 and pixels.shape[-1] in (3, 4),
            'CINEMATICS_LUT_PIXELS', 'Expected a float32 or float64 RGB or straight RGBA array.')
    count = pixels.size // pixels.shape[-1]
    require(0 < count <= MAX_PIXELS, 'CINEMATICS_LUT_LIMIT', 'Pixel count exceeds the supported range.')
    result = np.array(pixels, order='C', copy=True)
    flat = result.reshape(-1, result.shape[-1])
    strength = effect['operation']['parameters']['strength'] if effect['enabled'] else 0
    for start in range(0, count, BLOCK_PIXELS):
        block = flat[start:start + BLOCK_PIXELS]
        require(bool(np.isfinite(block).all()), 'CINEMATICS_LUT_PIXELS', 'Pixels must be finite.')
        if strength:
            # Float64 blending avoids float32 overflow in the intermediate difference.
            original = block[:, :3].astype(np.float64)
            transformed = apply_cube(lut, original, pixel_encoding='linear-srgb', lut_encoding='linear-srgb')
            block[:, :3] = (1 - strength) * original + strength * transformed
    return result
