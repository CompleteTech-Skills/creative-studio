"""Sample and render offline 2D titles from positioned Pillow L-mode glyph masks.

Positions are the top-left of each glyph at its settled size in pixel coordinates.
Frames and timing are integer frame numbers. Bars are static; their rectangles use
Pillow's left, top, right, bottom coordinates. No font layout is performed here.
"""
from dataclasses import dataclass
import hashlib
import math

from PIL import Image, ImageChops, ImageDraw

MAX_FRAME_PIXELS = 4_000_000
MAX_FRAME_SIDE = 4096


@dataclass(frozen=True)
class Glyph:
    mask: Image.Image
    position: tuple[int, int]
    color: tuple[int, int, int, int] = (255, 255, 255, 255)


@dataclass(frozen=True)
class Bar:
    rect: tuple[int, int, int, int]
    color: tuple[int, int, int, int]
    radius: int = 0


@dataclass(frozen=True)
class Reveal:
    stagger: int = 4
    duration: int = 12
    overshoot: float = 0.15
    seed: int = 0
    flicker: float = 0.0

    def __post_init__(self):
        if (type(self.stagger) is not int or self.stagger < 0 or
                type(self.duration) is not int or self.duration <= 0 or
                type(self.seed) is not int or
                not math.isfinite(self.overshoot) or not 0 <= self.overshoot <= 1 or
                not math.isfinite(self.flicker) or not 0 <= self.flicker <= 1):
            raise ValueError('Invalid reveal parameters')


def sample_glyph(frame: int, index: int, reveal: Reveal) -> tuple[float, float]:
    """Return scale and opacity at a frame; flicker is keyed by frame and glyph."""
    if type(frame) is not int or type(index) is not int or index < 0:
        raise ValueError('Frame and nonnegative glyph index must be integers')
    t = (frame - index * reveal.stagger) / reveal.duration
    if t <= 0:
        return 0, 0
    if t >= 1:
        scale, opacity = 1.0, 1.0
    else:
        # Smoothstep on each half reaches the overshoot then settles without a jump.
        u = 2 * t if t <= 0.5 else 2 * t - 1
        eased = u * u * (3 - 2 * u)
        scale = ((1 + reveal.overshoot) * eased if t <= 0.5
                 else 1 + reveal.overshoot * (1 - eased))
        opacity = min(1.0, 2 * t)
    if reveal.flicker:
        key = f'{reveal.seed}:{frame}:{index}'.encode('ascii')
        value = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') / (2**64 - 1)
        opacity *= 1 - reveal.flicker * value
    return scale, opacity


def _paint(canvas, mask, color, position=(0, 0)):
    """Alpha-composite a solid color through a coverage mask, clipping to canvas."""
    alpha = mask.point(lambda value: (value * color[3] + 127) // 255)
    layer = Image.new('RGBA', mask.size, color[:3] + (0,))
    layer.putalpha(alpha)
    canvas.alpha_composite(layer, dest=position)


def render_frame(size, glyphs, frame, reveal=Reveal(), *, bars=()):
    """Return one bounded, transparent RGBA card, independent of sampling order."""
    if (not isinstance(size, (tuple, list)) or len(size) != 2 or
            any(type(n) is not int or n <= 0 or n > MAX_FRAME_SIDE for n in size) or
            size[0] * size[1] > MAX_FRAME_PIXELS):
        raise ValueError('Invalid frame dimensions')
    # Validate even if there are no glyphs.
    sample_glyph(frame, 0, reveal)
    canvas = Image.new('RGBA', size, (0, 0, 0, 0))
    for bar in bars:
        if bar.radius == 0:
            mask = Image.new('L', size, 0)
            ImageDraw.Draw(mask).rectangle(bar.rect, fill=255)
        else:
            # Supersampling gives rounded corners fractional pixel coverage.
            factor = 4
            mask = Image.new('L', (size[0] * factor, size[1] * factor), 0)
            left, top, right, bottom = bar.rect
            rect = (left * factor, top * factor,
                    (right + 1) * factor - 1, (bottom + 1) * factor - 1)
            ImageDraw.Draw(mask).rounded_rectangle(rect,
                                                   radius=bar.radius * factor, fill=255)
            # Average only this pixel's samples to keep straight edges sharp.
            mask = mask.resize(size, Image.Resampling.BOX)
        _paint(canvas, mask, bar.color)
    for index, glyph in enumerate(glyphs):
        scale, opacity = sample_glyph(frame, index, reveal)
        if not scale or not opacity:
            continue
        if glyph.mask.mode != 'L' or glyph.mask.width > MAX_FRAME_SIDE or glyph.mask.height > MAX_FRAME_SIDE:
            raise ValueError('Glyph mask must be a bounded L image')
        width = max(1, round(glyph.mask.width * scale))
        height = max(1, round(glyph.mask.height * scale))
        x = round(glyph.position[0] + (glyph.mask.width - width) / 2)
        y = round(glyph.position[1] + (glyph.mask.height - height) / 2)
        if x >= size[0] or y >= size[1] or x + width <= 0 or y + height <= 0:
            continue
        mask = glyph.mask.resize((width, height), Image.Resampling.LANCZOS)
        color = glyph.color[:3] + (round(glyph.color[3] * opacity),)
        _paint(canvas, mask, color, (x, y))
    # Compositing may preserve hidden RGB in some Pillow operations; remove it.
    r, g, b, alpha = canvas.split()
    visible = alpha.point(lambda a: 255 if a else 0)
    return Image.merge('RGBA', tuple(ImageChops.multiply(c, visible) for c in (r, g, b)) + (alpha,))
