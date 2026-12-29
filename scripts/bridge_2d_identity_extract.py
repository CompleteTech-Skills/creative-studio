#!/usr/bin/env python3
"""Measure a transparent 8-bit RGBA PNG for advisory 2D-to-3D look development.

Pixels with alpha greater than zero are foreground, each counted once without
alpha weighting. Bounds use Pillow's (left, top, right, bottom) pixel-edge
convention. The ground line is the lower image edge. Untagged PNGs are assumed
to be sRGB. ICC profiles and non-sRGB declarations require conversion to sRGB
before extraction. No review is recorded.
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import re

from PIL import Image

MAX_SOURCE_BYTES = 64 * 1024 * 1024
MAX_SOURCE_PIXELS = 2_000_000
MAX_PALETTE_BYTES = 1024 * 1024
_HEX = re.compile(r'#[0-9a-fA-F]{6}\Z')
_SRGB_NUMBERS = {b'gAMA': ((45455,), 1000),
                 b'cHRM': ((31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000), 100)}
_COLOR_CHUNKS = {b'sRGB', b'cICP', b'iCCP', b'mDCV', b'mDCv', b'cLLI', b'cLLi', *_SRGB_NUMBERS}


def _check_color_chunk(kind, value):
    if kind == b'sRGB':
        return len(value) == 1 and value[0] <= 3
    if kind == b'cICP':
        return value == bytes((1, 13, 0, 1))
    expected, tolerance = _SRGB_NUMBERS.get(kind, ((), 0))
    return bool(expected) and len(value) == 4 * len(expected) and all(
        abs(int.from_bytes(value[4*i:4*i+4], 'big') - number) <= tolerance
        for i, number in enumerate(expected))



def srgb_to_linear(color):
    """Convert an sRGB hex triplet to three linear-sRGB channel values."""
    if not isinstance(color, str) or not _HEX.fullmatch(color):
        raise ValueError('color must be #RRGGBB')
    channels = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
            for c in channels]


def _read_bounded(path, limit):
    with Path(path).open('rb') as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError('input exceeds encoded byte limit')
    return data


def extract_reference(path, identity_palette=None):
    """Return advisory measurements and swatches; never modify the reference.

    identity_palette is the named identity.palette mapping, if supplied.
    Suggested identity colors precede histogram colors; duplicate colors are
    retained for distinct identity names but omitted from the histogram tail.
    """
    if identity_palette is None:
        identity_palette = {}
    if not isinstance(identity_palette, dict):
        raise ValueError('identity palette must be a mapping')
    suggested = []
    preferred = set()
    for name, color in identity_palette.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError('identity palette names must be nonempty text')
        linear = srgb_to_linear(color)
        preferred.add(color.upper())
        suggested.append({'name': name, 'hex': color, 'linear_srgb': linear, 'source': 'identity'})

    data = _read_bounded(path, MAX_SOURCE_BYTES)
    # Pillow presents 16-bit RGBA PNGs as 8-bit RGBA, losing faint alpha.
    if (len(data) < 33 or data[:8] != b'\x89PNG\r\n\x1a\n' or
            data[8:16] != b'\x00\x00\x00\rIHDR' or
            data[24] != 8 or data[25] != 6):
        raise ValueError('reference must be a single-frame 8-bit RGBA PNG')
    # Pillow can replace the initial header with a subsequent IHDR.
    offset, kind = 8, b''
    seen_colors = set()
    while kind != b'IEND' and offset + 8 <= len(data):
        length = int.from_bytes(data[offset:offset + 4], 'big')
        kind = data[offset + 4:offset + 8]
        if offset + length + 12 > len(data):
            raise ValueError('invalid or truncated PNG chunk')
        if kind == b'IHDR' and offset != 8:
            raise ValueError('reference PNG has more than one IHDR header')
        if kind in _COLOR_CHUNKS:
            if kind in seen_colors or not _check_color_chunk(kind, data[offset + 8:offset + 8 + length]):
                raise ValueError(f'unsupported PNG {kind.decode()} color declaration; convert reference to sRGB first')
            seen_colors.add(kind)
        offset += length + 12
    with Image.open(io.BytesIO(data), formats=('PNG',)) as image:
        if image.format != 'PNG' or image.mode != 'RGBA' or getattr(image, 'n_frames', 1) != 1:
            raise ValueError('reference must be a single-frame RGBA PNG')
        width, height = image.size
        if width * height > MAX_SOURCE_PIXELS:
            raise ValueError('reference exceeds pixel limit')
        image.load()
        bounds = image.getchannel('A').getbbox()
        if bounds is None:
            raise ValueError('reference has no visible pixels')
        pixels = image.get_flattened_data() if hasattr(image, 'get_flattened_data') else image.getdata()
        counts = Counter((r, g, b) for r, g, b, a in pixels if a > 0)

    histogram = [{'hex': '#%02X%02X%02X' % rgb, 'count': count}
                 for rgb, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
    for entry in histogram:
        color = entry['hex']
        if color not in preferred:
            suggested.append({'hex': color, 'linear_srgb': srgb_to_linear(color), 'source': 'image'})
    left, top, right, bottom = bounds
    return {'notice': 'Advisory measurements only; identity approval requires human review.',
            'image_size': [width, height], 'bounds': list(bounds),
            'aspect_ratio': (right - left) / (bottom - top),
            'bottom_margin_pixels': height - bottom,
            'histogram': histogram, 'suggested_colors': suggested}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', help='single-frame 8-bit RGBA PNG')
    parser.add_argument('--palette-json', help='JSON file containing the identity.palette mapping')
    args = parser.parse_args()
    try:
        palette = json.loads(_read_bounded(args.palette_json, MAX_PALETTE_BYTES)) if args.palette_json else None
        print(json.dumps(extract_reference(args.reference, palette), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.exit(2, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()
