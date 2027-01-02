"""Bounded scene-linear chroma keying for RGBA frame sequences.

``apply_key`` returns ``(coverage, foreground)``. Coverage is a separate
matte and foreground is always straight RGBA. Pass both directly
to ``cinematics3d_alpha.composite``; that compositor multiplies the matte and
source alpha exactly once. Do not bake coverage into foreground alpha and
also pass the matte.

The key distance is Euclidean RGB distance in scene-linear sRGB, normalized
by the length of the key color vector (or 1 for black). Tolerance is the
distance at which removal is complete; a smoothstep transition extends from
that radius to four times the radius. At zero tolerance, only exact matches are
removed. Spill suppression removes excess key-channel chroma from retained
edge pixels while preserving other color channels and source alpha. No color
conversion or renderer integration is performed.
"""
from math import hypot, isfinite
from numbers import Real

from cinematics3d_contracts import validate_document
from rig_errors import require

MAX_PIXELS = 1_000_000


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _image(image):
    require(isinstance(image, (list, tuple)) and image,
            'CINEMATICS_KEY_DIMENSIONS', 'Expected a nonempty image.')
    require(isinstance(image[0], (list, tuple)) and image[0],
            'CINEMATICS_KEY_DIMENSIONS', 'Expected nonempty image rows.')
    height, width = len(image), len(image[0])
    require(height * width <= MAX_PIXELS, 'CINEMATICS_LIMIT', 'Image exceeds pixel budget.')
    for row in image:
        require(isinstance(row, (list, tuple)) and len(row) == width,
                'CINEMATICS_KEY_DIMENSIONS', 'Image must be rectangular.')
        for pixel in row:
            require(isinstance(pixel, (list, tuple)) and len(pixel) == 4,
                    'CINEMATICS_KEY_DATA', 'Expected RGBA pixels.')
            require(all(_number(v) for v in pixel) and 0 <= pixel[3] <= 1,
                    'CINEMATICS_KEY_DATA', 'Invalid RGBA sample or alpha.')
    return height, width


def _smoothstep(value):
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def _despill(rgb, key, amount):
    """Remove key-hue excess from RGB without clipping unrelated HDR values."""
    if amount <= 0:
        return list(rgb)
    result = list(rgb)
    weights = [max(0.0, component) for component in key]
    total = sum(weights)
    if total <= 0:
        return result
    for channel, weight in enumerate(weights):
        if weight:
            others = [rgb[i] for i in range(3) if i != channel]
            excess = max(0.0, rgb[channel] - min(others))
            result[channel] -= amount * (weight / total) * excess
    return result


def apply_key(image, effect, key_color, *, alpha='straight'):
    """Key a scene-linear RGBA image using an explicit RGB key color.

    ``alpha`` declares source RGB storage as ``straight`` or ``premultiplied``.
    The returned foreground is always straight RGBA and retains input alpha;
    returned matte coverage contains key removal and is applied once by the
    compositor.
    """
    effect = validate_document(effect)
    require(effect['kind'] == 'cinematics3d-effect' and
            effect['operation']['type'] == 'chroma-key',
            'CINEMATICS_KEY_EFFECT', 'Expected a chroma-key effect document.')
    require(alpha in ('straight', 'premultiplied'), 'CINEMATICS_KEY_ALPHA',
            'Explicit straight or premultiplied alpha is required.')
    require(isinstance(key_color, (list, tuple)) and len(key_color) == 3 and
            all(_number(v) for v in key_color), 'CINEMATICS_KEY_COLOR',
            'An explicit finite RGB key color is required.')
    _image(image)
    params = effect['operation']['parameters']
    tolerance, spill = params['tolerance'], params['spill']
    key = tuple(float(v) for v in key_color)
    norm = hypot(*key) or 1.0
    matte, foreground = [], []
    for row in image:
        matte_row, foreground_row = [], []
        for pixel in row:
            source_alpha = pixel[3]
            if alpha == 'premultiplied':
                rgb = ([v / source_alpha for v in pixel[:3]] if source_alpha
                       else [0.0, 0.0, 0.0])
            else:
                rgb = list(pixel[:3])
            distance = hypot(*(rgb[i] - key[i] for i in range(3))) / norm
            if not effect['enabled']:
                coverage = 1.0
            elif tolerance == 0:
                coverage = 0.0 if distance == 0 else 1.0
            elif distance <= tolerance:
                coverage = 0.0
            elif distance >= 4 * tolerance:
                coverage = 1.0
            else:
                coverage = _smoothstep((distance - tolerance) / (3 * tolerance))
            keyed = _despill(rgb, key, spill * (1.0 - coverage)) if effect['enabled'] else rgb
            require(all(_number(v) for v in keyed), 'CINEMATICS_KEY_DATA',
                    'Key result is not finite.')
            matte_row.append(coverage)
            foreground_row.append([*keyed, source_alpha])
        matte.append(matte_row)
        foreground.append(foreground_row)
    return matte, foreground
