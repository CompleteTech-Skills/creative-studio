#!/usr/bin/env python3
"""Offline palette substitution and view-space directional sprite lighting.

Both functions accept Pillow images and return new RGBA images. PNGs can be
loaded and saved with Pillow. RGB arithmetic uses the encoded channel values;
no color-profile or linear-light conversion is performed.
"""
from collections.abc import Mapping
import math
import re

from PIL import Image


_HEX = re.compile(r'#[0-9a-fA-F]{6}\Z')


def _rgba(image):
    if not isinstance(image, Image.Image) or image.mode != 'RGBA':
        raise ValueError('image must be RGBA')
    return image


def _hex(value):
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ValueError('palette colors must be #RRGGBB')
    return tuple(int(value[index:index + 2], 16) for index in (1, 3, 5))


def _pixel_data(image):
    return image.get_flattened_data() if hasattr(image, 'get_flattened_data') else image.getdata()


def palette_swap(image, palette, *, mode='exact'):
    """Replace RGB swatches, preserving alpha; unmatched exact pixels stay unchanged.

    palette maps #RRGGBB source colors to #RRGGBB destinations. Nearest uses
    squared RGB distance; ties select the lexicographically smallest source RGB,
    independently of mapping insertion order. Transparent RGB is always cleared.
    """
    _rgba(image)
    if mode not in ('exact', 'nearest'):
        raise ValueError('mode must be exact or nearest')
    if not isinstance(palette, Mapping) or not palette:
        raise ValueError('palette must be a nonempty mapping')
    colors = {}
    for source, destination in palette.items():
        source, destination = _hex(source), _hex(destination)
        if source in colors:
            raise ValueError('duplicate source color')
        colors[source] = destination
    sources = sorted(colors)
    cache = {}
    pixels = []
    for r, g, b, alpha in _pixel_data(image):
        if not alpha:
            pixels.append((0, 0, 0, 0))
            continue
        rgb = (r, g, b)
        if rgb not in cache:
            if mode == 'nearest':
                nearest = min(sources, key=lambda swatch: sum((a - b) ** 2 for a, b in zip(rgb, swatch)))
                cache[rgb] = colors[nearest]
            else:
                cache[rgb] = colors.get(rgb, rgb)
        pixels.append((*cache[rgb], alpha))
    result = Image.new('RGBA', image.size)
    result.putdata(pixels)
    return result


def _number(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} must be finite and between {low} and {high}')
    return value


def _vector(value, name):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f'{name} must have three components')
    return tuple(_number(component, -1e100, 1e100, name) for component in value)


def _unit(vector, name):
    length = math.hypot(*vector)
    if not length:
        raise ValueError(f'{name} must be nonzero')
    return tuple(component / length for component in vector)


def relight(albedo, normals, light, *, ramp=(0.0, 0.5, 1.0),
            ambient=(0.15, 0.15, 0.15), highlight=0.2, shininess=32):
    """Apply directional toon lighting to paired RGBA images of equal dimensions.

    Normals encode view-space XYZ in RGB: 128 is zero, 255 is +1, and
    0 is clamped to -1. +X is right, +Y is up and +Z points toward the viewer;
    RGB normals are normalized and their alpha is ignored. The light vector
    points from the surface toward the light. A uniform N dot L ramp spans
    [0, 1], ambient RGB is added to the diffuse multiplier, and a white Blinn
    highlight (strength 0..1) is added only on light-facing surfaces. Channels
    clamp to 0..255 and round half up. Albedo alpha is retained unchanged.
    """
    _rgba(albedo)
    _rgba(normals)
    if albedo.size != normals.size:
        raise ValueError('albedo and normals must have equal dimensions')
    direction = _unit(_vector(light, 'light'), 'light')
    if not isinstance(ramp, (tuple, list)) or not ramp:
        raise ValueError('ramp must be a nonempty sequence')
    levels = tuple(_number(v, 0, 1, 'ramp') for v in ramp)
    if any(a > b for a, b in zip(levels, levels[1:])):
        raise ValueError('ramp must be nondecreasing')
    ambient = _vector(ambient, 'ambient')
    ambient = tuple(_number(v, 0, 1, 'ambient') for v in ambient)
    highlight = _number(highlight, 0, 1, 'highlight')
    shininess = _number(shininess, 1, 1024, 'shininess')
    halfway = (direction[0], direction[1], direction[2] + 1)
    halfway = _unit(halfway, 'halfway') if any(halfway) else None
    pixels = []
    for (r, g, b, alpha), (nx, ny, nz, _) in zip(_pixel_data(albedo), _pixel_data(normals)):
        if not alpha:
            pixels.append((0, 0, 0, 0))
            continue
        vector = tuple(max(-1, (channel - 128) / 127) for channel in (nx, ny, nz))
        # A zero-encoded normal has no orientation; use the front-facing normal.
        normal = _unit(vector, 'normal') if any(vector) else (0.0, 0.0, 1.0)
        dot = max(0.0, sum(a * b for a, b in zip(normal, direction)))
        diffuse = levels[min(int(dot * len(levels)), len(levels) - 1)]
        spec = 0.0
        if dot > 0 and halfway is not None:
            spec = highlight * max(0.0, sum(a * b for a, b in zip(normal, halfway))) ** shininess
        rgb = tuple(min(255, int(channel * (diffuse + tint) + 255 * spec + 0.5))
                    for channel, tint in zip((r, g, b), ambient))
        pixels.append((*rgb, alpha))
    result = Image.new('RGBA', albedo.size)
    result.putdata(pixels)
    return result
