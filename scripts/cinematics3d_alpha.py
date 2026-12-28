"""Bounded scene-linear RGBA alpha-over, independent of graph execution.

Images are nonempty rectangular row sequences of RGBA pixels; matte is a
matching row sequence of coverage values. Both images use the declared input
alpha convention. Output uses the explicitly requested convention. RGB values
may be negative or HDR; alpha and coverage are in [0, 1]. Fully transparent
pixels contribute no color, including in premultiplied input.
"""
from math import isfinite

from cinematics3d_contracts import validate_document
from rig_errors import require

MAX_PIXELS = 1_000_000


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _rows(value, height, width, channels, name):
    require(isinstance(value, (list, tuple)) and len(value) == height,
            'CINEMATICS_ALPHA_DIMENSIONS', name + ' height mismatch.')
    for row in value:
        require(isinstance(row, (list, tuple)) and len(row) == width,
                'CINEMATICS_ALPHA_DIMENSIONS', name + ' width mismatch.')
        for pixel in row:
            if channels:
                require(isinstance(pixel, (list, tuple)) and len(pixel) == 4,
                        'CINEMATICS_ALPHA_DATA', 'Expected RGBA pixels.')
                require(all(_number(v) for v in pixel) and 0 <= pixel[3] <= 1,
                        'CINEMATICS_ALPHA_DATA', 'Invalid RGBA or alpha.')
            else:
                require(_number(pixel) and 0 <= pixel <= 1,
                        'CINEMATICS_ALPHA_DATA', 'Invalid matte coverage.')


def composite(foreground, background, matte, effect, *, alpha, output_alpha):
    """Composite foreground over background with validated effect opacity.

    Returns new nested lists; inputs are not modified. RGB arithmetic is in
    scene-linear sRGB. No color-space conversion or backend admission is done.
    """
    effect = validate_document(effect)
    require(effect['kind'] == 'cinematics3d-effect' and
            effect['operation']['type'] == 'alpha-composite' and effect['enabled'],
            'CINEMATICS_ALPHA_EFFECT', 'Expected an enabled alpha-composite effect.')
    require(alpha in ('straight', 'premultiplied') and output_alpha in ('straight', 'premultiplied'),
            'CINEMATICS_ALPHA_CONVENTION', 'Explicit alpha conventions are required.')
    require(isinstance(foreground, (list, tuple)) and foreground and
            isinstance(foreground[0], (list, tuple)) and foreground[0],
            'CINEMATICS_ALPHA_DIMENSIONS', 'Expected a nonempty image.')
    height, width = len(foreground), len(foreground[0])
    require(height * width <= MAX_PIXELS, 'CINEMATICS_LIMIT', 'Image exceeds pixel budget.')
    _rows(foreground, height, width, 4, 'Foreground')
    _rows(background, height, width, 4, 'Background')
    _rows(matte, height, width, 0, 'Matte')
    opacity = effect['operation']['parameters']['opacity']
    result = []
    for fg_row, bg_row, mask_row in zip(foreground, background, matte):
        out_row = []
        for fg, bg, coverage in zip(fg_row, bg_row, mask_row):
            factor = coverage * opacity
            fa, ba = fg[3], bg[3]
            effective_alpha = fa * factor
            out_alpha = effective_alpha + ba * (1 - effective_alpha)
            fg_scale = (fa if alpha == 'straight' else (1 if fa else 0)) * factor
            bg_scale = (ba if alpha == 'straight' else (1 if ba else 0)) * (1 - effective_alpha)
            rgb = [fg[i] * fg_scale + bg[i] * bg_scale for i in range(3)]
            if output_alpha == 'straight':
                rgb = [c / out_alpha for c in rgb] if out_alpha else [0.0, 0.0, 0.0]
            require(all(_number(c) for c in rgb) and _number(out_alpha),
                    'CINEMATICS_ALPHA_DATA', 'Composite result is not finite.')
            out_row.append([*rgb, out_alpha])
        result.append(out_row)
    return result
