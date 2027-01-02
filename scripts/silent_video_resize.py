"""Deterministic, bounded resize plans for admitted opaque SDR video frames.

Rectangles use Pillow's half-open pixel coordinates. Aspect decisions use exact
integer cross products; odd leftover padding or crop pixels go to right/bottom.
"""
from __future__ import annotations

from fractions import Fraction
from typing import NamedTuple

from PIL import Image

MAX_WIDTH = 4096
MAX_HEIGHT = 4096
MAX_PIXELS = 4096 * 2160


class ResizePlan(NamedTuple):
    operation: str
    source_size: tuple[int, int]
    output_size: tuple[int, int]
    source_rect: tuple[int, int, int, int]
    destination_rect: tuple[int, int, int, int]
    scale_x: Fraction
    scale_y: Fraction

    def as_dict(self):
        """Return JSON-friendly geometry with exact rational scales."""
        return {
            'operation': self.operation,
            'source_size': list(self.source_size),
            'output_size': list(self.output_size),
            'source_rect': list(self.source_rect),
            'destination_rect': list(self.destination_rect),
            'scale_x': {'numerator': self.scale_x.numerator,
                        'denominator': self.scale_x.denominator},
            'scale_y': {'numerator': self.scale_y.numerator,
                        'denominator': self.scale_y.denominator},
        }


def _size(value, label):
    if (not isinstance(value, (tuple, list)) or len(value) != 2 or
            any(type(n) is not int or n < 2 for n in value)):
        raise ValueError(f'{label} must contain two positive integer dimensions')
    width, height = value
    if width > MAX_WIDTH or height > MAX_HEIGHT or width * height > MAX_PIXELS:
        raise ValueError(f'{label} exceeds supported video pixel bounds')
    if width % 2 or height % 2:
        raise ValueError(f'{label} dimensions must be even for yuv420p')
    return width, height


def _round_ratio(numerator, denominator):
    """Nearest integer, ties upward; all values here are positive."""
    return (2 * numerator + denominator) // (2 * denominator)


def plan_resize(source_size, output_size, operation=None):
    """Plan fit, fill, preserve, or explicitly requested stretch.

    ``fit`` letterboxes without cropping; ``fill`` crops centrally; ``preserve``
    requires equal aspect ratios and scales to the requested dimensions;
    ``stretch`` permits independent horizontal and vertical scaling.
    """
    sw, sh = _size(source_size, 'source_size')
    ow, oh = _size(output_size, 'output_size')
    if operation not in ('fit', 'fill', 'preserve', 'stretch'):
        raise ValueError('operation must be fit, fill, preserve, or stretch')
    if operation == 'preserve' and sw * oh != sh * ow:
        raise ValueError('preserve requires matching source and output aspect ratios')
    if operation in ('stretch', 'preserve'):
        return ResizePlan(operation, (sw, sh), (ow, oh), (0, 0, sw, sh),
                          (0, 0, ow, oh), Fraction(ow, sw), Fraction(oh, sh))

    contain = operation == 'fit'
    width_limited = (ow * sh <= oh * sw) if contain else (ow * sh >= oh * sw)
    if width_limited:
        rw, rh = ow, max(1, _round_ratio(sh * ow, sw))
    else:
        rh, rw = oh, max(1, _round_ratio(sw * oh, sh))
    if operation == 'fit':
        rw, rh = min(rw, ow), min(rh, oh)
        left, top = (ow - rw) // 2, (oh - rh) // 2
        rect = (left, top, left + rw, top + rh)
        return ResizePlan(operation, (sw, sh), (ow, oh), (0, 0, sw, sh), rect,
                          Fraction(rw, sw), Fraction(rh, sh))
    if width_limited:
        crop_h = min(sh, max(1, _round_ratio(sw * oh, ow)))
        top = (sh - crop_h) // 2
        src = (0, top, sw, top + crop_h)
    else:
        crop_w = min(sw, max(1, _round_ratio(sh * ow, oh)))
        left = (sw - crop_w) // 2
        src = (left, 0, left + crop_w, sh)
    return ResizePlan(operation, (sw, sh), (ow, oh), src, (0, 0, ow, oh),
                      Fraction(ow, src[2] - src[0]), Fraction(oh, src[3] - src[1]))


def apply_resize(image, plan, *, background=(0, 0, 0), resample=Image.Resampling.LANCZOS):
    """Apply a plan to an admitted opaque RGB or RGBA image; return image and report."""
    if not isinstance(plan, ResizePlan):
        raise TypeError('plan must be a ResizePlan')
    if (not isinstance(image, Image.Image) or image.mode not in ('RGB', 'RGBA') or
            image.size != plan.source_size):
        raise ValueError('image must be an RGB or RGBA image matching the planned source size')
    # Check opacity before resize/canvas allocations; preserve the admitted
    # RGB or RGBA mode through the transform.
    if image.mode == 'RGBA':
        if image.getchannel('A').getextrema() != (255, 255):
            raise ValueError('resize requires opaque image pixels')
    output_mode = image.mode
    if output_mode == 'RGBA':
        if len(background) == 3:
            background = (*background, 255)
        if len(background) != 4 or background[3] != 255:
            raise ValueError('letterbox background must be opaque')
    elif len(background) != 3:
        raise ValueError('RGB letterbox background must have three channels')
    if plan.operation == 'fill':
        result = image.crop(plan.source_rect).resize(plan.output_size, resample=resample)
    else:
        left, top, right, bottom = plan.destination_rect
        resized = image.resize((right - left, bottom - top), resample=resample)
        if plan.operation == 'stretch':
            result = resized
        else:
            result = Image.new(output_mode, plan.output_size, background)
            result.paste(resized, (left, top))
    return result, plan.as_dict()
