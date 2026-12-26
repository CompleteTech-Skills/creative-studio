"""Write seamless procedural PBR texture sets from a seed; no image pack, model or network is used.

One recipe gives the same pixels on every run and platform. Only integer hashing and
the IEEE operations + - * / sqrt touch the pixels, because sin, pow and NumPy's random
streams may differ between builds. NumPy and Pillow load only when textures are made.
"""
from __future__ import annotations

import argparse
from collections import namedtuple
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal, localcontext
import errno
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

from atomic_publish import pinned_directory_fd, private_stage_fd, rename_no_replace_at, windows_private_stage
from lookdev_contracts import canonical_bytes, portable_path, validate_resource
from lookdev_textures import Limits, verify_texture_document
from rig_errors import RigError, decode_json, require, timestamp

# Raise this whenever a recipe gives different pixels than before.
VERSION = '1.0.0'
GENERATOR = 'lookdev_procedural_textures'
MIN_SIZE, MAX_SIZE = 16, 4096
# A base feature narrower than this many texels would alias into noise.
FEATURE_TEXELS = 4
# Keeps the blue channel of every normal above 128, so no normal points into the surface.
MAX_RELIEF_TEXELS = 128
BAND_ROWS = 256
UNKNOWN = 'NOASSERTION'

Parameter = namedtuple('Parameter', 'default minimum maximum whole meaning', defaults=(False, ''))
Pattern = namedtuple('Pattern', 'summary tile_size_meters color_low color_high parameters')
MapKind = namedtuple('MapKind', 'role encoding channels')
TextureMap = namedtuple('TextureMap', 'png pixels_sha256 edge_delta recipe_sha256 key png_sha256 synthesis_sha256')

MAPS = {'base_color': MapKind('base-color', 'srgb', 3), 'normal': MapKind('normal', 'data', 3),
        'roughness': MapKind('roughness', 'data', 1), 'metallic': MapKind('metallic', 'data', 1),
        'height': MapKind('height', 'data', 1), 'ao': MapKind('occlusion', 'data', 1)}


def _count(default, maximum, meaning, minimum=1):
    return Parameter(default, minimum, maximum, True, meaning)


def _share(default, meaning, minimum=0, maximum=1):
    return Parameter(default, minimum, maximum, False, meaning)


def _pattern(summary, tile, low, high, relief, roughness, metallic, **parameters):
    """Add the parameters that every pattern has."""
    return Pattern(summary, tile, low, high, dict(
        parameters,
        relief_meters=Parameter(relief, 0, 10, False, 'Real height difference between height 0 and 1.'),
        roughness_low=_share(roughness[0], 'Roughness where the tone is 0.'),
        roughness_high=_share(roughness[1], 'Roughness where the tone is 1.'),
        metallic_low=_share(metallic[0], 'Metallic where the tone is 0.'),
        metallic_high=_share(metallic[1], 'Metallic where the tone is 1.'),
        ao_radius=_share(.03125, 'Reach of the cavity shading, as a share of the tile width.', 0, .0625)))


PATTERNS = {
    'brushed_metal': _pattern(
        'Fine scratches along U; the tone follows the scratches.', .05, (.5, .5, .5), (.62, .62, .62),
        5e-5, (.42, .28), (1, 1),
        strands=_count(64, 1024, 'Scratch rows across V.'),
        streaks=_count(4, 256, 'Scratch lengths along U.'),
        octaves=_count(3, 8, 'Noise layers, each twice as fine as the one before.'),
        gain=_share(.6, 'Weight of each layer relative to the one before.')),
    'grid_tile': _pattern(
        'Rectangular tiles with joints; the tone is 0 in the joint.', .6, (.18, .17, .16), (.62, .6, .56),
        2e-3, (.85, .25), (0, 0),
        columns=_count(4, 256, 'Tiles along U.'), rows=_count(4, 256, 'Tiles along V.'),
        gap=_share(.012, 'Joint width, as a share of the tile width of the texture.', 0, .5),
        bevel=_share(.006, 'Edge slope width as a fraction of texture width, with a minimum of one texel.', 0, .25),
        variation=_share(.12, 'How far single tiles may darken.')),
    'wood_grain': _pattern(
        'Straight grain along U; the tone is 0 in the dark latewood.', .5, (.16, .075, .03), (.5, .29, .14),
        1e-3, (.62, .45), (0, 0),
        rings=_count(10, 512, 'Growth rings across V.'),
        waviness=_share(.9, 'How far rings wander, in ring widths.', 0, 4),
        wave_cells=_count(3, 64, 'Bends along U and V.'),
        fibers=_count(96, 1024, 'Fine fibers across V.'),
        fiber_strength=_share(.3, 'Weight of the fibers against the rings.')),
    'woven_fabric': _pattern(
        'Warp threads along V over weft threads along U; the tone is 1 on the warp.', .02,
        (.55, .52, .45), (.62, .59, .52), 4e-4, (.85, .85), (0, 0),
        warp_threads=_count(16, 512, 'Threads side by side along U.'),
        weft_threads=_count(16, 512, 'Threads side by side along V.'),
        over=_count(1, 16, 'Consecutive warps on top per repeat across each weft row.'),
        under=_count(1, 16, 'Consecutive warps underneath per repeat across each weft row.'),
        step=_count(1, 31, 'Warp positions to shift the repeat to the right on each new weft row.', 0),
        coverage=_share(.92, 'Thread width as a share of the thread spacing.', .25, 1),
        variation=_share(.15, 'How far single threads may differ in tone.')),
    'micro_noise': _pattern(
        'Layered noise for concrete, stone, cast surfaces and patches.', .5, (.3, .29, .27), (.5, .49, .46),
        5e-3, (.9, .7), (0, 0),
        cells=_count(8, 1024, 'Largest blobs along U and V.'),
        octaves=_count(5, 8, 'Noise layers, each twice as fine as the one before.'),
        gain=_share(.55, 'Weight of each layer relative to the one before.'),
        contrast=_share(1.6, 'Above 1 the noise separates into patches.', 0, 64),
        bias=_share(0, 'Moves the balance toward tone 0 (negative) or tone 1.', -1, 1)),
}


def _check(condition, code, message, asset=None, **details):
    require(condition, 'PROC_TEXTURE_' + code, message, stage='lookdev', asset=asset, **details)


def _libraries():
    try:
        import numpy
        from PIL import Image
    except ImportError as exc:
        raise RigError('PROC_TEXTURE_DEPENDENCY', 'Making textures needs NumPy and Pillow; '
                       'install requirements-rig-test.txt.', stage='lookdev') from exc
    return numpy, Image


def _number(value, minimum, maximum, name, *, whole=False):
    # NaN fails the comparison, and Python compares even huge integers with the bounds exactly.
    valid = (isinstance(value, (int, float)) and not isinstance(value, bool) and minimum <= value <= maximum
             and (not whole or value == int(value)))
    _check(valid, 'NUMBER', 'Expected a ' + ('whole ' if whole else '') + 'number in the supported range.', name,
           expected=[minimum, maximum])
    # One spelling per value, so that equal recipes have equal digests. Adding 0.0 removes a negative zero.
    return int(value) if whole else float(value) + 0.0


def _color(value, name):
    _check(isinstance(value, (list, tuple)) and len(value) == 3, 'COLOR', 'Expected three linear-sRGB values.', name)
    return [_number(channel, 0, 1, name) for channel in value]


def _grid_bevel(values, width):
    return max(values['bevel'], 1 / width)


def _grid_sample_margin(size, count, width):
    """Distance to the nearest joint at the best sample in the worst placed tile."""
    # Twice the center position, in units of 1/count texels. Keep the
    # rounding error integral until converting to a share of the width.
    offsets = ((2 * i + 1) * size % (2 * count) for i in range(count))
    error = max(min(offset, 2 * count - offset) for offset in offsets)
    return (size - error) / (2 * count * width)


def recipe(pattern, *, width=512, height=512, seed=0, tile_size_meters=None, parameters=None,
           color_low=None, color_high=None):
    """Check the arguments and return the complete recipe, defaults included. No image library is needed."""
    _check(isinstance(pattern, str) and pattern in PATTERNS, 'PATTERN', 'Unknown pattern.', 'pattern',
           expected=list(PATTERNS))
    chosen = PATTERNS[pattern]
    width, height = (_number(value, MIN_SIZE, MAX_SIZE, name, whole=True)
                     for name, value in (('width', width), ('height', height)))
    parameters = {} if parameters is None else parameters
    _check(isinstance(parameters, dict) and set(parameters) <= set(chosen.parameters), 'PARAMETER',
           'A parameter does not belong to this pattern.', 'parameters', expected=sorted(chosen.parameters))
    values = {name: _number(parameters.get(name, item.default), item.minimum, item.maximum, name, whole=item.whole)
              for name, item in chosen.parameters.items()}
    result = dict(
        generator=GENERATOR, version=VERSION, pattern=pattern, width=width, height=height,
        seed=_number(seed, 0, 2**32 - 1, 'seed', whole=True),
        tile_size_meters=_number(chosen.tile_size_meters if tile_size_meters is None else tile_size_meters,
                                 1e-6, 1e4, 'tile_size_meters'),
        color_low=_color(chosen.color_low if color_low is None else color_low, 'color_low'),
        color_high=_color(chosen.color_high if color_high is None else color_high, 'color_high'),
        parameters=values)

    def fits(name, size):
        _check(values[name] * FEATURE_TEXELS <= size, 'RESOLUTION',
               'The texture is too small for this many features; use fewer or a larger size.', name,
               expected=size // FEATURE_TEXELS, observed=values[name])

    for name in ('streaks', 'columns', 'wave_cells', 'warp_threads', 'cells'):
        if name in values:
            fits(name, width)
    for name in ('strands', 'rows', 'rings', 'wave_cells', 'fibers', 'weft_threads', 'cells'):
        if name in values:
            fits(name, height)
    if pattern == 'grid_tile':
        smallest = min(1 / values['columns'], height / width / values['rows'])
        margin = values['gap'] / 2 + _grid_bevel(values, width)
        _check(2 * margin < smallest
               and margin <= _grid_sample_margin(width, values['columns'], width)
               and margin <= _grid_sample_margin(height, values['rows'], width), 'GAP',
               'Joint and bevels leave no flat tile.', 'gap')
    if pattern == 'woven_fabric':
        repeat = values['over'] + values['under']
        _check(values['warp_threads'] % repeat == 0 and values['step'] * values['weft_threads'] % repeat == 0,
               'REPEAT', 'The weave does not close: warp_threads, and step times weft_threads, must be '
               'multiples of over plus under.', 'warp_threads', expected=repeat)
    limit = MAX_RELIEF_TEXELS * result['tile_size_meters'] / width
    _check(values['relief_meters'] <= limit, 'RELIEF', 'The relief is too steep for this resolution; '
           'lower relief_meters or raise tile_size_meters.', 'relief_meters', expected=limit)
    return result


@lru_cache(maxsize=1)
def _srgb_thresholds():
    """Linear values where the 8-bit sRGB code goes up by one; decimal arithmetic is the same everywhere."""
    with localcontext() as context:
        context.prec = 40
        result = []
        for code in range(1, 256):
            encoded = (Decimal(code) - Decimal('.5')) / 255
            result.append(float(encoded / Decimal('12.92') if encoded <= Decimal('.04045') else
                                ((encoded + Decimal('.055')) / Decimal('1.055')) ** Decimal('2.4')))
    return tuple(result)


class _Field:
    """Evaluate one recipe at any integer texel position, also outside the texture.

    Positions are never wrapped here. A pattern repeats because its own arithmetic
    does, so comparing position 0 with position `width` is a real seam check.
    """

    def __init__(self, np, spec):
        self.np, self.spec, self.values = np, spec, spec['parameters']
        self.width, self.height = spec['width'], spec['height']
        self.pattern = getattr(self, '_' + spec['pattern'])

    def _hash(self, channel, row, column):
        """Uniform values in [0, 1) from integers, by the splitmix64 finalizer."""
        np = self.np
        state = np.array([self.spec['seed'] + (channel << 32)], np.uint64)
        for part in (row, column):
            state = (state ^ np.asarray(part).astype(np.uint64)) + np.uint64(0x9E3779B97F4A7C15)
            state = (state ^ (state >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            state = (state ^ (state >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            state = state ^ (state >> np.uint64(31))
        return (state >> np.uint64(11)).astype(np.float64) * 2.0**-53

    @staticmethod
    def _cells(position, cells, size):
        """Cell number and position inside the cell. The division is exact up to one rounding."""
        scaled = position * cells
        return scaled // size, (scaled % size) / size

    @staticmethod
    def _smooth(value):
        return value * value * (3 - 2 * value)

    def _noise(self, channel, y, x, rows, columns):
        """Smooth lattice noise that repeats with the texture."""
        np = self.np
        row, down = self._cells(y, rows, self.height)
        column, along = self._cells(x, columns, self.width)
        needed = np.unique(np.concatenate((row, row + 1)))
        lattice = self._hash(channel, (needed % rows)[:, None], np.arange(columns)[None])
        left, right = lattice[:, column % columns], lattice[:, (column + 1) % columns]
        lines = left + (right - left) * self._smooth(along)
        index = np.searchsorted(needed, row)
        return lines[index] + (lines[index + 1] - lines[index]) * self._smooth(down)[:, None]

    def _layers(self, channel, y, x, rows, columns, octaves, gain):
        total, weights, weight = 0.0, 0.0, 1.0
        for octave in range(octaves):
            # A layer finer than two texels per cell cannot be drawn; its average stands in for it.
            visible = max(rows * 2 / self.height, columns * 2 / self.width) <= 1
            total = total + weight * (self._noise(channel + octave, y, x, rows, columns) if visible else .5)
            weights, weight, rows, columns = weights + weight, weight * gain, rows * 2, columns * 2
        return total / weights

    def _brushed_metal(self, y, x):
        value = self.values
        tone = self._layers(16, y, x, value['strands'], value['streaks'], value['octaves'], value['gain'])
        return tone, tone

    def _micro_noise(self, y, x):
        value = self.values
        noise = self._layers(16, y, x, value['cells'], value['cells'], value['octaves'], value['gain'])
        tone = self.np.clip((noise - .5) * value['contrast'] + .5 + value['bias'], 0, 1)
        return tone, tone

    def _grid_tile(self, y, x):
        np, value = self.np, self.values
        row, down = self._cells(y, value['rows'], self.height)
        column, along = self._cells(x, value['columns'], self.width)
        # Distances to the middle of the nearest joint, as shares of the texture width.
        across = np.minimum(along, 1 - along) / value['columns']
        up = np.minimum(down, 1 - down) * (self.height / self.width) / value['rows']
        distance = np.minimum(across[None], up[:, None])
        bevel = _grid_bevel(value, self.width)
        surface = self._smooth(np.clip((distance - value['gap'] / 2) / bevel, 0, 1))
        shade = self._hash(1, (row % value['rows'])[:, None], (column % value['columns'])[None])
        return surface, surface * (1 - value['variation'] * shade)

    def _wood_grain(self, y, x):
        np, value = self.np, self.values
        ring, inside = self._cells(y, value['rings'], self.height)
        bends = self._noise(1, y, x, value['wave_cells'], value['wave_cells'])
        moved = inside[:, None] + value['waviness'] * (bends - .5)
        whole = np.floor(moved)
        inside, ring = moved - whole, ring[:, None] + whole.astype(np.int64)
        # Latewood darkens slowly over a ring and ends quickly at the next one.
        late = np.minimum(inside / .85, 1)
        late = late * late * (1 - self._smooth(np.clip((inside - .85) / .15, 0, 1)))
        tone = 1 - late * (.6 + .4 * self._hash(2, ring % value['rings'], 0))
        fibers = self._layers(16, y, x, value['fibers'], value['wave_cells'], 2, .5)
        tone = tone + (fibers - tone) * value['fiber_strength']
        return tone, tone

    def _woven_fabric(self, y, x):
        np, value = self.np, self.values
        repeat = value['over'] + value['under']
        weft, down = self._cells(y, value['weft_threads'], self.height)
        warp, along = self._cells(x, value['warp_threads'], self.width)
        warp, along, weft, down = warp[None], along[None], weft[:, None], down[:, None]

        def warp_on_top(i, j):
            return ((i - value['step'] * j) % repeat < value['over']).astype(np.float64)

        def lift(position, here, before, after):
            """Follow one thread from the middle of a crossing to the middle of the next one."""
            first, second = np.where(position < .5, before, here), np.where(position < .5, here, after)
            return first + (second - first) * self._smooth(np.where(position < .5, position + .5, position - .5))

        def thread(raised, position):
            side = (position - .5) * 2 / value['coverage']
            crown = np.sqrt(np.maximum(1 - side * side, 0))
            return np.where(np.abs(side) < 1, .35 + .45 * raised + .2 * crown, 0)

        here = warp_on_top(warp, weft)
        warp_height = thread(lift(down, here, warp_on_top(warp, weft - 1), warp_on_top(warp, weft + 1)), along)
        weft_height = thread(1 - lift(along, here, warp_on_top(warp - 1, weft), warp_on_top(warp + 1, weft)), down)
        shade = value['variation']
        warp_tone = 1 - shade * self._hash(1, 0, warp % value['warp_threads'])
        weft_tone = shade * self._hash(2, 0, weft % value['weft_threads'])
        return np.maximum(warp_height, weft_height), np.where(warp_height >= weft_height, warp_tone, weft_tone)


# Eight directions as (row, column, length of the step).
_DIRECTIONS = tuple((row, column, 1.0 if 0 in (row, column) else 1.4142135623730951)
                    for row in (-1, 0, 1) for column in (-1, 0, 1) if (row, column) != (0, 0))


def _band(np, spec, field, first, last):
    """8-bit maps for rows first..last-1 and columns 0..width inclusive."""
    values = spec['parameters']
    radius = values['ao_radius']
    reach = max(1, int(radius * spec['width'])) if radius else 0
    halo = max(1, reach)  # The normal derivatives always need adjacent texels.
    rows, columns = np.arange(first - halo, last + halo), np.arange(-halo, spec['width'] + 1 + halo)
    surface, tone = field.pattern(rows, columns)
    surface, tone = np.clip(surface, 0, 1), np.clip(tone, 0, 1)[halo:-halo, halo:-halo]

    def shifted(row, column):
        return surface[halo + row:surface.shape[0] - halo + row, halo + column:surface.shape[1] - halo + column]

    def codes(value):
        return np.rint(value * 255).astype(np.uint8)

    def blend(name):
        return codes(values[name + '_low'] + tone * (values[name + '_high'] - values[name + '_low']))

    here = shifted(0, 0)
    # Height differences become slopes: real relief over the real size of one texel.
    steepness = values['relief_meters'] / (spec['tile_size_meters'] / spec['width'])
    right = (shifted(0, -1) - shifted(0, 1)) * (steepness / 2)
    # Image rows go down, and the green channel of an OpenGL normal map points up.
    up = (shifted(1, 0) - shifted(-1, 0)) * (steepness / 2)
    length = np.sqrt(right * right + up * up + 1)
    normal = np.stack((right / length, up / length, 1 / length), axis=-1)

    # Cavity shading: the share of cosine-weighted sky above the horizon in each direction.
    if reach:
        sky = np.zeros_like(here)
        for row, column, unit in _DIRECTIONS:
            horizon, distance = np.zeros_like(here), 1
            while distance <= reach:
                rise = (shifted(row * distance, column * distance) - here) * (steepness / (unit * distance))
                horizon = np.maximum(horizon, rise)
                distance *= 2
            sky += 1 / (1 + horizon * horizon)
        ao = codes(sky / len(_DIRECTIONS))
    else:
        ao = np.full(here.shape, 255, dtype=np.uint8)

    color = np.stack([np.searchsorted(np.array(_srgb_thresholds()), low + tone * (high - low), side='right')
                      for low, high in zip(spec['color_low'], spec['color_high'])], axis=-1).astype(np.uint8)
    return dict(base_color=color, normal=codes(normal * .5 + .5), roughness=blend('roughness'),
                metallic=blend('metallic'), height=codes(here), ao=ao)


def _synthesis_digest(key, recipe_hash, pixel_hash, png_hash):
    """Bind the map's role and recipe to both representations of its pixels."""
    return hashlib.sha256(canonical_bytes([key, recipe_hash, pixel_hash, png_hash])).hexdigest()


def synthesize(pattern, **options):
    """Return (recipe, {map name: TextureMap}); see recipe() for the options."""
    spec = recipe(pattern, **options)
    np, image = _libraries()
    width, height, field = spec['width'], spec['height'], _Field(np, spec)
    pixels = {name: np.empty((height, width) + (() if kind.channels == 1 else (kind.channels,)), np.uint8)
              for name, kind in MAPS.items()}
    seams, top = dict.fromkeys(MAPS, 0), None

    def compare(name, first, second):
        seams[name] = max(seams[name], int(np.abs(first.astype(np.int16) - second.astype(np.int16)).max()))

    # One row and one column more than needed: they must repeat the first ones exactly.
    for start in range(0, height + 1, BAND_ROWS):
        end = min(start + BAND_ROWS, height + 1)
        band = _band(np, spec, field, start, end)
        top = top or {name: value[0].copy() for name, value in band.items()}
        for name, value in band.items():
            compare(name, value[:, 0], value[:, width])
            if end == height + 1:
                compare(name, top[name], value[-1])
            pixels[name][start:end] = value[:height - start, :width]
    _check(not any(seams.values()), 'SEAM', 'Internal error: the texture does not repeat.', spec['pattern'])

    digest = _recipe_digest(recipe_text(spec))
    result = {}
    for name, value in pixels.items():
        stream = io.BytesIO()
        image.fromarray(value).save(stream, format='PNG', compress_level=6)
        png = stream.getvalue()
        pixel_hash = hashlib.sha256(value).hexdigest()
        png_hash = hashlib.sha256(png).hexdigest()
        result[name] = TextureMap(png, pixel_hash, seams[name], digest, name, png_hash,
                                  _synthesis_digest(name, digest, pixel_hash, png_hash))
    return spec, result


def recipe_text(spec):
    """The recipe as one line of canonical JSON, as it is stored in every texture record."""
    try:
        return canonical_bytes(spec).decode('utf-8').rstrip('\n')
    except (TypeError, ValueError, OverflowError):
        raise RigError('PROC_TEXTURE_RECIPE', 'Expected a JSON texture recipe.', stage='lookdev') from None


def _recipe_digest(description):
    return hashlib.sha256(description.encode('utf-8')).hexdigest()


def _text(value, limit, name):
    _check(isinstance(value, str) and 0 < len(value) <= limit and value.isprintable(), 'TEXT',
           'Expected one line of printable text.', name, expected=limit)
    return value


def _checked_maps(maps):
    images = dict(maps) if isinstance(maps, Mapping) else {}
    _check(images.keys() == MAPS.keys(), 'MAP', 'Expected one image for each of the six maps.')
    for key, item in images.items():
        _check(isinstance(item, TextureMap) and isinstance(item.key, str) and item.key == key, 'MAP',
               'Expected a synthesized map under its original key.')
        hashes = item.recipe_sha256, item.pixels_sha256, item.png_sha256
        _check(type(item.edge_delta) is int and item.edge_delta == 0 and isinstance(item.png, bytes)
               and all(isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h) for h in hashes)
               and isinstance(item.synthesis_sha256, str) and _synthesis_digest(key, *hashes) == item.synthesis_sha256
               and hashlib.sha256(item.png).hexdigest() == item.png_sha256,
               'MAP', 'Image or metadata differs from the synthesized map.', key)
    return images


def texture_records(spec, maps, name, *, folder='', created_at=None, attribution=None, license_id=UNKNOWN,
                    license_source=None):
    """Return a validated texture3d record per map. Paths are `folder` plus the file name."""
    _check(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,99}', name), 'NAME',
           'Use 1 to 100 letters, digits, dots, underscores or hyphens, starting with a letter or digit.', 'name')
    created_at = timestamp() if created_at is None else created_at
    _check(isinstance(created_at, str) and re.fullmatch(r'\d{4}(-\d\d){2}T\d\d(:\d\d){2}Z', created_at, re.ASCII),
           'TIME', 'Expected a UTC time like 2026-01-31T12:00:00Z.', 'created_at')
    try:
        datetime.strptime(created_at, '%Y-%m-%dT%H:%M:%SZ')
    except ValueError:
        raise RigError('PROC_TEXTURE_TIME', 'Expected a valid UTC date and time.', stage='lookdev',
                       asset='created_at') from None
    if license_source is None:
        license_source = ('No license was stated for this texture set.' if license_id == UNKNOWN
                          else 'License supplied by the caller.')
    description = recipe_text(spec)
    digest = _recipe_digest(description)
    # Read dimensions from the same snapshot as the digest.
    spec = decode_json(description)
    provenance = dict(
        origin='procedural-fixture', tool=GENERATOR + ' ' + VERSION, created_at=created_at,
        # The recipe is the only source. Its text is the description, so the digest can be checked.
        source_hashes=[digest],
        attribution=_text('Generated by ' + GENERATOR if attribution is None else attribution, 4096, 'attribution'),
        license=dict(identifier=_text(license_id, 256, 'license'),
                     source=_text(license_source, 4096, 'license_source')))
    _check(isinstance(folder, str), 'PATH', 'Expected a relative folder.', 'folder')
    if folder:
        try:
            portable_path(folder)
        except RigError:
            raise RigError('PROC_TEXTURE_PATH', 'Expected a portable relative folder.', stage='lookdev',
                           asset='folder') from None
    records = {}
    for key, item in _checked_maps(maps).items():
        _check(item.recipe_sha256 == digest, 'RECIPE', 'Map was made with a different recipe.')
        kind = MAPS[key]
        path = (folder + '/' if folder else '') + key + '.png'
        _check(len(path) <= 4096, 'PATH', 'The folder and file name together exceed the path limit.', 'folder',
               expected=4096)
        records[key] = validate_resource(dict(
            schema_version=1, kind='texture3d', id=name + '-' + kind.role, version='1.0.0',
            description=description, dependencies=[], capabilities=[], validation_status='unvalidated',
            provenance=provenance, role=kind.role, encoding=kind.encoding,
            file=dict(path=path, bytes=len(item.png), sha256=item.png_sha256),
            width=spec['width'], height=spec['height'], channels=kind.channels, bit_depth=8,
            wrap='repeat', filter='mipmap',
            normal_orientation='opengl-positive-y' if key == 'normal' else 'not-applicable'))
    return records


def _publish_files(destination, files):
    """Keep the parent and private stage pinned from creation through exclusive rename."""
    if os.name == 'nt':
        with windows_private_stage(destination.parent, prefix='.textures-') as stage:
            for name, data in files.items():
                with (stage.path / name).open('xb') as stream:
                    stream.write(data)
            stage.publish_to(destination)
        return

    with pinned_directory_fd(destination.parent) as parent, private_stage_fd(parent, prefix='.textures-') as stage:
        os.mkdir('set', dir_fd=stage)
        payload = os.open('set', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=stage)
        try:
            def opener(name, flags):
                return os.open(name, flags | os.O_NOFOLLOW, dir_fd=payload)

            for name, data in files.items():
                with open(name, 'xb', opener=opener) as stream:
                    stream.write(data)
        finally:
            os.close(payload)
        rename_no_replace_at(stage, 'set', parent, destination.name)


def _set_files(maps, records):
    """Check a snapshot of the exact bytes that will be published."""
    images = _checked_maps(maps)
    records = dict(records) if isinstance(records, Mapping) else {}
    _check(records.keys() == MAPS.keys(), 'SET', 'Expected one record for each of the six maps.')
    digest = images['base_color'].recipe_sha256
    # The shared decoder budgets 96 working bytes per pixel. Admit the full generator range.
    limits = Limits(pixels=MAX_SIZE ** 2, working_bytes=96 * MAX_SIZE ** 2)
    files = {}
    shared = None
    for name, kind in MAPS.items():
        item = images[name]
        _check(item.recipe_sha256 == digest, 'SET', 'All maps must come from the same recipe.')
        try:
            document = canonical_bytes(records[name])
            record = decode_json(document)
            image_format = verify_texture_document(record, item.png, limits=limits).format
        except (TypeError, ValueError, OverflowError):
            # Schema and serialization errors can quote private paths or other supplied values.
            raise RigError('PROC_TEXTURE_RECORD', 'Invalid texture record or image.',
                           stage='lookdev', asset=name) from None
        provenance = record['provenance']
        _check(_recipe_digest(record.get('description', '')) == digest
               and provenance['source_hashes'] == [digest] and provenance['origin'] == 'procedural-fixture'
               and provenance['tool'] == GENERATOR + ' ' + VERSION and not record['dependencies'], 'RECORD',
               'Record does not match the recipe used to make the maps.', name)
        folder, _, filename = record['file']['path'].rpartition('/')
        suffix = '-' + kind.role
        _check(image_format == 'PNG' and filename == name + '.png' and record['id'].endswith(suffix)
               and (record['role'], record['encoding'], record['channels']) == kind
               and record['bit_depth'] == 8 and record['wrap'] == 'repeat' and record['filter'] == 'mipmap',
               'RECORD', 'Record does not match the map.', name)
        identity = (folder, record['id'].removesuffix(suffix), record['version'], provenance)
        if shared is None:
            shared = identity
        _check(identity == shared, 'RECORD', 'Records must share one folder, name, version and provenance.', name)
        files[name + '.png'] = item.png
        files[name + '.json'] = document
    return files


def _io_message(error):
    # Even strerror can contain a path supplied by an I/O adapter.
    if isinstance(error.errno, int) and error.errno in errno.errorcode:
        return os.strerror(error.errno)
    return 'File access failed.'


def write_set(destination, maps, records):
    """Publish all maps and records as one new folder; an existing path is never replaced."""
    try:
        destination = Path(destination)
        _check(destination.name not in ('', '..') and '\0' not in str(destination), 'OUTPUT',
               'Choose a name for the new folder.', 'output')
        _check(destination.parent.is_dir(), 'OUTPUT',
               'The folder that will hold the new folder does not exist.', 'output')
        _check(not os.path.lexists(destination), 'EXISTS', 'The output already exists; choose a new folder.', 'output')
        _publish_files(destination, _set_files(maps, records))
    except RigError:
        raise
    except (TypeError, ValueError):
        raise RigError('PROC_TEXTURE_OUTPUT', 'Invalid output location.', stage='lookdev',
                       asset='output') from None
    except OSError as exc:
        raise RigError('PROC_TEXTURE_IO', _io_message(exc), stage='lookdev', asset='output') from None


def patterns():
    """Describe every pattern and its parameters, without loading an image library."""
    return dict(ok=True, generator=GENERATOR, version=VERSION, size=[MIN_SIZE, MAX_SIZE], maps=list(MAPS), patterns={
        name: dict(item._asdict(), parameters={key: value._asdict() for key, value in item.parameters.items()})
        for name, item in PATTERNS.items()})


def _generate(args):
    given = {}
    for item in args.parameter:
        name, separator, text = item.partition('=')
        try:
            given[name], repeated = float(text), name in given
        except ValueError:
            separator = ''
        _check(separator and not repeated, 'ARGUMENT', 'Expected --parameter NAME=NUMBER, once per name.', 'parameter')
    colors = {}
    for name in ('color_low', 'color_high'):
        if (text := getattr(args, name)) is not None:
            try:
                colors[name] = [float(part) for part in text.split(',')]
            except ValueError:
                colors[name] = None
            _check(colors[name] is not None, 'COLOR', 'Expected three linear-sRGB values like 0.5,0.4,0.3.', name)
    spec, maps = synthesize(args.pattern, width=args.width, height=args.height, seed=args.seed,
                            tile_size_meters=args.tile_size_meters, parameters=given, **colors)
    provided = {name: value for name, value in (('attribution', args.attribution), ('license_id', args.license),
                                                ('license_source', args.license_source)) if value is not None}
    records = texture_records(spec, maps, args.name, created_at=args.created_at, **provided)
    write_set(args.output, maps, records)
    return dict(ok=True, recipe=spec, maps={name: dict(
        file=records[name]['file'], record=name + '.json', pixels_sha256=item.pixels_sha256,
        edge_delta=item.edge_delta) for name, item in maps.items()}, network_calls=False)


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's message can quote user-supplied option names and values.
        raise RigError('PROC_TEXTURE_ARGUMENT', 'Invalid command or option. Use --help for usage.',
                       stage='lookdev') from None


def main(argv=None):
    parser = _ArgumentParser(description='Write seamless procedural PBR texture sets.')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('patterns', help='List the patterns, their parameters and their defaults.')
    make = commands.add_parser('generate', help='Write six maps and their texture3d records to a new folder.')
    make.add_argument('--pattern', required=True, help='One of: ' + ', '.join(PATTERNS))
    make.add_argument('--output', required=True, help='Folder to create. It must not exist yet.')
    make.add_argument('--name', required=True, help='Start of every record ID.')
    make.add_argument('--width', type=int, default=512)
    make.add_argument('--height', type=int, default=512)
    make.add_argument('--seed', type=int, default=0)
    make.add_argument('--tile-size-meters', type=float, help='Real width of one texture repeat.')
    make.add_argument('--parameter', action='append', default=[], metavar='NAME=NUMBER')
    make.add_argument('--color-low', metavar='R,G,B', help='Linear-sRGB color where the tone is 0.')
    make.add_argument('--color-high', metavar='R,G,B', help='Linear-sRGB color where the tone is 1.')
    make.add_argument('--created-at', help='UTC time for the records (YYYY-MM-DDTHH:MM:SSZ); default is now.')
    make.add_argument('--attribution')
    make.add_argument('--license', help='License identifier for the records; default is ' + UNKNOWN + '.')
    make.add_argument('--license-source')
    try:
        args = parser.parse_args(argv)
        print(json.dumps(patterns() if args.command == 'patterns' else _generate(args), indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2
    except OSError as exc:
        # The full text of an OSError holds the local path.
        message = _io_message(exc)
        print(json.dumps(dict(ok=False, error=dict(code='PROC_TEXTURE_IO', message=message)), indent=2),
              file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
