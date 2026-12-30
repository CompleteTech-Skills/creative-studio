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
            ambient=(0.15, 0.15, 0.15), highlight=0.2, shininess=32,
            point_light=None, falloff=(0.0, 1.0)):
    """Apply directional or point toon lighting to paired RGBA images.

    Normals encode view-space XYZ in RGB: 128 is zero, 255 is +1, and
    0 is clamped to -1. +X is right, +Y is up and +Z points toward the viewer;
    RGB normals are normalized and their alpha is ignored. The light vector
    points from the surface toward the light. With point_light set to (x, y, z),
    the coordinates use pixel units from the image's bottom-left corner; pixel
    centers are (x + 0.5, height - y - 0.5, 0). Thus +Y is up and positive Z
    points toward the viewer. Point light distance uses these same units, with
    full direct intensity through falloff's inner distance and a linear fade to
    zero at its outer distance. At an exact source/surface coincidence, the
    direction is +Z. A uniform N dot L ramp spans [0, 1], ambient RGB is added
    to the diffuse multiplier, and a white Blinn highlight (strength 0..1) is
    added only on light-facing surfaces. Point falloff attenuates diffuse and
    highlight while ambient remains. Channels clamp to 0..255 and round half
    up. Albedo alpha is retained unchanged.
    """
    _rgba(albedo)
    _rgba(normals)
    if albedo.size != normals.size:
        raise ValueError('albedo and normals must have equal dimensions')
    direction = _unit(_vector(light, 'light'), 'light')
    if point_light is not None:
        source = _vector(point_light, 'point_light')
        if not isinstance(falloff, (tuple, list)) or len(falloff) != 2:
            raise ValueError('falloff must have inner and outer distances')
        inner, outer = (_number(value, 0, 1e100, 'falloff') for value in falloff)
        if inner >= outer:
            raise ValueError('falloff inner distance must be less than outer distance')
    else:
        source = None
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
    width, height = albedo.size
    for index, ((r, g, b, alpha), (nx, ny, nz, _)) in enumerate(
            zip(_pixel_data(albedo), _pixel_data(normals))):
        if not alpha:
            pixels.append((0, 0, 0, 0))
            continue
        vector = tuple(max(-1, (channel - 128) / 127) for channel in (nx, ny, nz))
        # A zero-encoded normal has no orientation; use the front-facing normal.
        normal = _unit(vector, 'normal') if any(vector) else (0.0, 0.0, 1.0)
        attenuation = 1.0
        pixel_direction = direction
        pixel_halfway = halfway
        if source is not None:
            x, y = index % width, height - (index // width) - 1
            to_light = (source[0] - (x + 0.5), source[1] - (y + 0.5), source[2])
            distance = math.hypot(*to_light)
            pixel_direction = _unit(to_light, 'point light direction') if distance else (0.0, 0.0, 1.0)
            attenuation = min(1.0, max(0.0, (outer - distance) / (outer - inner)))
            half_vector = (pixel_direction[0], pixel_direction[1], pixel_direction[2] + 1)
            pixel_halfway = _unit(half_vector, 'halfway') if any(half_vector) else None
        dot = max(0.0, sum(a * b for a, b in zip(normal, pixel_direction)))
        diffuse = levels[min(int(dot * len(levels)), len(levels) - 1)]
        spec = 0.0
        if dot > 0 and pixel_halfway is not None:
            spec = highlight * max(0.0, sum(a * b for a, b in zip(normal, pixel_halfway))) ** shininess
        rgb = tuple(min(255, int(channel * (diffuse * attenuation + tint) + 255 * spec * attenuation + 0.5))
                    for channel, tint in zip((r, g, b), ambient))
        pixels.append((*rgb, alpha))
    result = Image.new('RGBA', albedo.size)
    result.putdata(pixels)
    return result
