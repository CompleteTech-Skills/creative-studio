"""A deterministic display-space film grain operation on straight RGBA pixels.

``apply_grain`` accepts a nonempty rectangular sequence of rows of RGBA
sequences, with finite normalized display samples in [0, 1]. It returns new
lists of rows and RGBA tuples, without modifying the input. Alpha is straight
coverage; fully transparent pixels are left untouched and all other alpha
values are preserved. No color conversion or file access is performed.

Each absolute nonnegative frame index and document seed identifies a new,
independent monochrome grain field. SHA-256 of the seed, frame and pixel
coordinates produces a uniform sample in [-1, 1); the same offset is added to
all three color channels. Its maximum magnitude is 0.1 * strength in normalized
display units, before clipping RGB to [0, 1]. This intentionally varies each
frame, without depending on render order, image traversal or global RNG state.
"""
from hashlib import sha256
from math import isfinite
from numbers import Real

from cinematics3d_contracts import validate_document


def apply_grain(image, effect, frame):
    """Apply a validated film-grain effect to one normalized display image."""
    effect = validate_document(effect)
    if effect['kind'] != 'cinematics3d-effect' or effect['operation']['type'] != 'film-grain':
        raise ValueError('Expected a film-grain effect document.')
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise ValueError('Frame must be a nonnegative integer.')
    if not isinstance(image, (list, tuple)) or not image:
        raise ValueError('Image must contain rows.')
    width = None
    for row in image:
        if not isinstance(row, (list, tuple)) or not row or (width is not None and len(row) != width):
            raise ValueError('Image must be nonempty and rectangular.')
        width = len(row)
        for pixel in row:
            if not isinstance(pixel, (list, tuple)) or len(pixel) != 4:
                raise ValueError('Pixels must be straight RGBA.')
            if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or not 0 <= v <= 1 for v in pixel):
                raise ValueError('Samples must be finite numbers in [0, 1].')
    params = effect['operation']['parameters']
    strength = params['strength'] if effect['enabled'] else 0
    seed = int(params['seed'])
    result = []
    for y, row in enumerate(image):
        output_row = []
        for x, pixel in enumerate(row):
            if not strength or pixel[3] == 0:
                output_row.append(tuple(pixel))
                continue
            key = f'{seed}:{frame}:{x}:{y}'.encode('ascii')
            sample = int.from_bytes(sha256(key).digest()[:8], 'big') >> 11
            offset = (sample / (1 << 53) * 2 - 1) * 0.1 * strength
            output_row.append(tuple(max(0.0, min(1.0, c + offset)) for c in pixel[:3]) + (pixel[3],))
        result.append(output_row)
    return result
