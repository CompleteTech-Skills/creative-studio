"""Deterministic palette processing for already-rendered sprite frames.

``process_frame`` returns an RGBA Pillow image and a JSON-serializable record.
Transparent pixels have zero RGB; palette membership applies to visible pixels.
Median cut uses visible pixels only, weighted by frequency. Ties are resolved
by RGB order, and nearest-color ties by palette order. Dithering uses a fixed
4x4 Bayer matrix anchored to the canvas. Outlines occupy transparent neighbors
of the original silhouette, clipped to the canvas; they never cover the sprite.
"""

from collections import Counter
from collections.abc import Mapping
import re

from PIL import Image

_BAYER = ((0, 8, 2, 10), (12, 4, 14, 6),
          (3, 11, 1, 9), (15, 7, 13, 5))
_HEX = re.compile(r'#[0-9a-fA-F]{6}\Z')


def _color(value):
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ValueError('palette colors must be #RRGGBB strings')
    return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))


def _hex(color):
    return '#%02x%02x%02x' % color


def _median_cut(counts, limit):
    if not counts:
        return []
    boxes = [sorted(counts)]
    while len(boxes) < limit:
        choices = []
        for index, box in enumerate(boxes):
            if len(box) < 2:
                continue
            ranges = [max(c[ch] for c in box) - min(c[ch] for c in box) for ch in range(3)]
            channel = max(range(3), key=lambda ch: ranges[ch])
            choices.append((ranges[channel], sum(counts[c] for c in box), -index, channel))
        if not choices:
            break
        _, _, negative_index, channel = max(choices)
        index = -negative_index
        box = sorted(boxes[index], key=lambda c: (c[channel], c))
        half = (sum(counts[c] for c in box) + 1) // 2
        total = 0
        split = 0
        for color in box[:-1]:
            total += counts[color]
            split += 1
            if total >= half:
                break
        boxes[index:index + 1] = [box[:split], box[split:]]
    result = []
    for box in boxes:
        count = sum(counts[c] for c in box)
        result.append(tuple((sum(c[ch] * counts[c] for c in box) + count // 2) // count for ch in range(3)))
    return list(dict.fromkeys(result))


def process_frame(frame, *, palette=None, colors=32, alpha_threshold=128,
                  dither=False, outline_color=None, outline_connectivity=4):
    """Quantize a rendered frame without resizing it.

    ``palette`` is a list of hex colors or an identity.palette mapping. With
    no palette, derive at most ``colors`` colors by weighted median cut.
    Zero-alpha pixels are excluded from the silhouette even at threshold zero.
    ``outline_color``, if provided, must occur in the resulting palette.
    The returned settings can be embedded in a receipt; no files are written.
    """
    if not isinstance(frame, Image.Image):
        raise ValueError('frame must be a Pillow image')
    if type(alpha_threshold) is not int or not 0 <= alpha_threshold <= 255:
        raise ValueError('alpha_threshold must be an integer from 0 to 255')
    if type(colors) is not int or not 1 <= colors <= 32:
        raise ValueError('colors must be an integer from 1 to 32')
    if type(dither) is not bool:
        raise ValueError('dither must be a boolean')
    if type(outline_connectivity) is not int or outline_connectivity not in (4, 8):
        raise ValueError('outline_connectivity must be 4 or 8')
    source = frame.convert('RGBA')
    pixels = list(source.getdata())
    visible = [p[3] > 0 and p[3] >= alpha_threshold for p in pixels]
    if palette is None:
        admitted = _median_cut(Counter(p[:3] for p, show in zip(pixels, visible) if show), colors)
        palette_source = 'median-cut'
    else:
        if isinstance(palette, Mapping):
            palette = list(palette.values())
        if not isinstance(palette, (list, tuple)) or not 1 <= len(palette) <= 32:
            raise ValueError('palette must contain 1 to 32 colors')
        admitted = list(dict.fromkeys(_color(value) for value in palette))
        palette_source = 'identity'
    outline = _color(outline_color) if outline_color is not None else None
    if outline is not None and outline not in admitted:
        raise ValueError('outline color must belong to the palette')

    width, height = source.size
    output = [(0, 0, 0, 0)] * len(pixels)
    for i, (pixel, show) in enumerate(zip(pixels, visible)):
        if not show:
            continue
        x, y = i % width, i // width
        # Centered offsets from -30 to +30, in steps of four RGB levels.
        offset = 4 * _BAYER[y % 4][x % 4] - 30 if dither else 0
        sample = tuple(max(0, min(255, v + offset)) for v in pixel[:3])
        chosen = min(admitted, key=lambda c: sum((c[ch] - sample[ch]) ** 2 for ch in range(3)))
        output[i] = (*chosen, 255)
    if outline is not None:
        offsets = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        if outline_connectivity == 8:
            offsets += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        for i, show in enumerate(visible):
            if show:
                continue
            x, y = i % width, i // width
            if any(0 <= x + dx < width and 0 <= y + dy < height and
                   visible[(y + dy) * width + x + dx] for dx, dy in offsets):
                output[i] = (*outline, 255)
    result = Image.new('RGBA', source.size)
    result.putdata(output)
    return result, {
        'palette': [_hex(c) for c in admitted], 'palette_source': palette_source,
        'colors': colors, 'alpha_threshold': alpha_threshold, 'dither': dither,
        'outline_color': _hex(outline) if outline is not None else None,
        'outline_connectivity': outline_connectivity,
    }
