"""Write procedural equirectangular HDR environments: a softbox studio, a clear day sky and a calibration dome.

Only the standard library is used, also for the Radiance .hdr and OpenEXR .exr files. The same
recipe and EXR bit depth give the same image bytes on Python builds using IEEE 754 binary64
without extended precision in intermediate calculations. The sine and exponential below avoid
platform-dependent C library rounding.
"""
from __future__ import annotations

import argparse
from array import array
from collections import namedtuple
from datetime import datetime
from functools import lru_cache
import hashlib
import json
import math
from operator import mul
import os
from pathlib import Path
import re
import struct
import sys

if __package__:
    from . import atomic_publish
    from .lookdev_contracts import canonical_bytes, portable_path
    from .rig_errors import RigError, require, timestamp
else:
    import atomic_publish
    from lookdev_contracts import canonical_bytes, portable_path
    from rig_errors import RigError, require, timestamp

# The standalone studio and RGBE functions accept arbitrary aspect ratios.
MAX_PIXELS = 1_048_576
MAX_WIDTH = 32767


# Raise this whenever the same recipe and EXR bit depth give different image bytes.
VERSION = '1.0.2'
GENERATOR = 'lookdev_hdri_gen'
# The generator caps width at 2048 to bound rendering time and memory.
MIN_WIDTH, MAX_RECIPE_WIDTH, WIDTH_STEP = 128, 2048, 16
LUMINANCE = (.2126, .7152, .0722)
DIRECTIONS = ('center', 'right', 'back', 'left', 'up', 'down')
MAX_RGBE_CHANNEL = math.ldexp(255., 119)
UNKNOWN = 'NOASSERTION'
LN2 = 0.6931471805599453

Parameter = namedtuple('Parameter', 'default minimum maximum meaning')
Preset = namedtuple('Preset', 'summary parameters')
Softbox = namedtuple('Softbox', 'azimuth elevation width height feather color')
Environment = namedtuple('Environment', 'data format bit_depth measured')

PRESETS = {
    'studio_softbox_3point': Preset(
        'Warm key softbox, cool fill card and sharp neutral rim strip in a dark studio.', {}),
    'physical_sky_day': Preset(
        'Clear sky from Rayleigh and Mie single scattering, a solar disk and a matte ground.', dict(
            sun_elevation_degrees=Parameter(35, 1, 90, 'Height of the sun above the horizon.'),
            sun_azimuth_degrees=Parameter(-60, -180, 180, 'Direction of the sun; 0 is the image center, 90 its right.'),
            turbidity=Parameter(2.5, 1, 10, 'Haze: vertical optical depth over that of clean air, in green.'),
            ground_albedo=Parameter(.2, 0, 1, 'Share of light that the ground reflects.'))),
    'calibration_checker_dome': Preset(
        'Eight neutral rings from 1/8 to 16, one stop apart, each a checker of 1 and 3/16 of its value.', {}),
}

# The image center is where the camera stands, seen from the subject.
SOFTBOXES = (
    Softbox(45, 40, 50, 50, .25, (22, 17, 11.5)),
    Softbox(-60, 28, 60, 50, .25, (2.6, 3.2, 4.2)),
    Softbox(160, 38, 8, 70, .02, (30, 30, 30)),
)
STUDIO_FLOOR, STUDIO_WALL, STUDIO_CEILING = .02, .04, .08

# A white matte surface that faces the unfiltered sun has radiance 1.
SUN_IRRADIANCE = math.pi
SUN_RADIUS_DEGREES = .2665
# Vertical optical depth of clean air at 680, 550 and 440 nm.
RAYLEIGH = (.0411, .0973, .2428)
MIE_FORWARD = .76
# Earth radius over the scale height of air.
SHELL = 6371 / 8

CHECKER_RINGS, CHECKER_SECTORS, CHECKER_DARK = 8, 16, 3 / 16


def _dimensions(width, height):
    if (type(width) is not int or type(height) is not int or width < 1 or
            height < 1 or width > MAX_WIDTH or width * height > MAX_PIXELS):
        raise ValueError('Invalid or excessive image dimensions')


def _panel(lon, lat, center_lon, center_lat, half_width, half_height, feather):
    """A rectangular angular panel with a smooth edge and wrapped longitude."""
    dx = abs((lon - center_lon + 180) % 360 - 180)
    dy = abs(lat - center_lat)
    def edge(distance, half_extent):
        t = max(0.0, min(1.0, (half_extent - distance) / feather))
        return t * t * (3.0 - 2.0 * t)
    return edge(dx, half_width) * edge(dy, half_height)


def studio_softbox_3point(width, height):
    """Return the original studio as top-down rows of linear RGB triples.

    Pixel centers span -180 to +180 degrees longitude and +90 to -90 latitude.
    This layout is independent of the versioned studio recipe.
    """
    _dimensions(width, height)
    rows = []
    for y in range(height):
        lat = 90.0 - 180.0 * (y + 0.5) / height
        row = []
        for x in range(width):
            lon = 360.0 * (x + 0.5) / width - 180.0
            base = 0.008 if lat < 0 else 0.015
            key = _panel(lon, lat, -45, 30, 20, 24, 4)
            fill = _panel(lon, lat, 55, 15, 26, 20, 5)
            rim = _panel(lon, lat, 150, 35, 5, 26, 2)
            row.append((base + 16 * key + 2.0 * fill + 8 * rim,
                        base + 13 * key + 2.5 * fill + 8 * rim,
                        base + 10 * key + 3.5 * fill + 8 * rim))
        rows.append(row)
    return rows


def _pixel_rgbe(pixel):
    try:
        if len(pixel) != 3:
            raise ValueError('Expected RGB pixels')
        rgb = tuple(float(c) for c in pixel)
    except (TypeError, OverflowError):
        raise ValueError('Expected finite RGB pixels') from None
    if any(not math.isfinite(c) or c < 0 for c in rgb):
        raise ValueError('Expected finite nonnegative RGB pixels')
    peak = max(rgb)
    if peak < 1e-32:
        return (0, 0, 0, 0)
    _, exponent = math.frexp(peak)
    if exponent > 127:
        raise ValueError('RGBE exponent out of range')
    scale = math.ldexp(1.0, 8 - exponent)
    return tuple(int(c * scale) for c in rgb) + (exponent + 128,)


def encode_rgbe(image):
    """Encode top-down linear RGB rows as canonical Radiance RGBE bytes.

    Widths 8..32767 use channel-framed scanlines with literal packets; shorter
    rows use flat RGBE. Values below 1e-32 become black. Encoding truncates each
    mantissa and rejects negative, nonfinite or unrepresentable values.
    """
    try:
        height = len(image)
        width = len(image[0]) if height else 0
    except (TypeError, IndexError):
        raise ValueError('Expected RGB rows') from None
    _dimensions(width, height)
    if any(len(row) != width for row in image):
        raise ValueError('Image rows must have equal width')
    output = bytearray(f'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n'.encode('ascii'))
    for row in image:
        pixels = [_pixel_rgbe(pixel) for pixel in row]
        if width < 8:
            for pixel in pixels:
                output.extend(pixel)
        else:
            output.extend((2, 2, width >> 8, width & 255))
            for channel in range(4):
                for start in range(0, width, 128):
                    chunk = pixels[start:start + 128]
                    output.append(len(chunk))
                    output.extend(pixel[channel] for pixel in chunk)
    return bytes(output)


def _check(condition, code, message, asset=None, **details):
    require(condition, 'HDRI_' + code, message, stage='lookdev', asset=asset, **details)


def _number(value, minimum, maximum, name, *, whole=False):
    # NaN fails the comparison, and Python compares even huge integers with the bounds exactly.
    valid = (isinstance(value, (int, float)) and not isinstance(value, bool) and minimum <= value <= maximum
             and (not whole or value == int(value)))
    _check(valid, 'NUMBER', 'Expected a ' + ('whole ' if whole else '') + 'number in the supported range.', name,
           expected=[minimum, maximum])
    # One spelling per value, so that equal recipes have equal digests. Adding 0.0 removes a negative zero.
    return int(value) if whole else float(value) + 0.0


def recipe(preset, *, width=1024, parameters=None):
    """Check the arguments and return the pixel recipe, defaults included."""
    _check(isinstance(preset, str) and preset in PRESETS, 'PRESET', 'Unknown preset.', 'preset', expected=list(PRESETS))
    width = _number(width, MIN_WIDTH, MAX_RECIPE_WIDTH, 'width', whole=True)
    _check(width % WIDTH_STEP == 0, 'WIDTH', 'The width must be a multiple of 16.', 'width')
    known, parameters = PRESETS[preset].parameters, {} if parameters is None else parameters
    _check(isinstance(parameters, dict) and set(parameters) <= set(known), 'PARAMETER',
           'A parameter does not belong to this preset.', 'parameters', expected=sorted(known))
    return dict(generator=GENERATOR, version=VERSION, preset=preset, width=width, height=width // 2, parameters={
        name: _number(parameters.get(name, item.default), item.minimum, item.maximum, name)
        for name, item in known.items()})


def _sin_cos(turns):
    """Sine and cosine of an angle in turns; exact at every quarter turn."""
    quarter = round(turns * 4)
    x = (turns - quarter / 4) * (2 * math.pi)
    sine = cosine = 0.0
    for n in range(20, -1, -2):
        cosine = 1 - cosine * x * x / ((n + 1) * (n + 2))
        sine = 1 - sine * x * x / ((n + 2) * (n + 3))
    sine *= x
    return ((sine, cosine), (cosine, -sine), (-sine, -cosine), (-cosine, sine))[quarter % 4]


def _exp(x):
    halvings = round(x / LN2)
    x -= halvings * LN2
    result = 1.0
    for n in range(20, 0, -1):
        result = 1 + result * x / n
    return math.ldexp(result, halvings)


def _fading(x):
    """(1 - exp(-x)) / x, also near 0, where the direct form loses its digits."""
    if abs(x) > .5:
        return (1 - _exp(-x)) / x
    result = 1.0
    for n in range(16, 1, -1):
        result = 1 - result * x / n
    return result


def _direction(azimuth, elevation):
    """Unit vector (center, right, up) for angles in turns."""
    (sa, ca), (se, ce) = _sin_cos(azimuth), _sin_cos(elevation)
    return ce * ca, ce * sa, se


@lru_cache(maxsize=2)
def _grid(width):
    """Sine and cosine at pixel centers: elevation per row from the top, azimuth per column from the left."""
    height = width // 2
    return ([_sin_cos((height - 1 - 2 * row) / (4 * height)) for row in range(height)],
            [_sin_cos((2 * column + 1 - width) / (2 * width)) for column in range(width)])


@lru_cache(maxsize=2)
def _weights(width):
    """Exact integrals over a pixel: solid angle and |up| per row, cosine to each side per row and column."""
    height, step = width // 2, 2 * math.pi / width
    edges = [_sin_cos((height - 2 * row) / (4 * height)) for row in range(height + 1)]
    solid = [step * (a[0] - b[0]) for a, b in zip(edges, edges[1:])]
    upward = [step * abs(a[0] * a[0] - b[0] * b[0]) / 2 for a, b in zip(edges, edges[1:])]
    sideways = [(math.pi / height + a[0] * a[1] - b[0] * b[1]) / 2 for a, b in zip(edges, edges[1:])]
    columns = []
    for quarter in range(4):
        sines = [_sin_cos(column / width - .5 - quarter / 4)[0] for column in range(width + 1)]
        # Half of the columns face this side; quarter turns are pixel edges, so no column is split.
        columns.append([max(b - a, 0.0) for a, b in zip(sines, sines[1:])])
    return solid, upward, sideways, columns


def _smooth(value):
    value = min(max(value, 0.0), 1.0)
    return value * value * (3 - 2 * value)


def _studio(width, _):
    rows, columns = _grid(width)
    lamps = []
    for box in SOFTBOXES:
        azimuth, elevation = box.azimuth / 360, box.elevation / 360
        axes = (_direction(azimuth, elevation), _direction(azimuth + .25, 0), _direction(azimuth, elevation + .25))
        reach = []
        for degrees in (box.width, box.height):
            sine, cosine = _sin_cos(degrees / 720)
            # The edge fades over at least one pixel and is half as bright at the nominal size.
            reach.append((cosine / sine, max(box.feather, 2 * math.pi / width * cosine / sine)))
        lamps.append((axes, reach, box.color))
    for up, level in rows:
        base = STUDIO_FLOOR if up < 0 else STUDIO_WALL + (STUDIO_CEILING - STUDIO_WALL) * up
        line = array('d', [base]) * (3 * width)
        for (front, side, top), ((across, soft), (along, fade)), color in lamps:
            for column, (sine, cosine) in enumerate(columns):
                x, y = level * cosine, level * sine
                depth = x * front[0] + y * front[1] + up * front[2]
                if depth <= 0:
                    continue
                share = _smooth((1 - abs(x * side[0] + y * side[1]) / depth * across) / soft + .5)
                if share:
                    share *= _smooth((1 - abs(x * top[0] + y * top[1] + up * top[2]) / depth * along) / fade + .5)
                    for channel in range(3):
                        line[3 * column + channel] += share * (color[channel] - base)
        yield line


def _sun_pixels(width, sun):
    """{(row, column): share of the pixel inside the solar disk}, scaled so that no light is lost."""
    height, limit = width // 2, _sin_cos(SUN_RADIUS_DEGREES / 360)[1]
    rows, columns = _grid(width)
    spacing = SUN_RADIUS_DEGREES / 360 / 16
    # From its center, no pixel reaches further than this.
    near = _sin_cos(SUN_RADIUS_DEGREES / 360 + .75 / width)[1]
    solid, shares = _weights(width)[0], {}
    for row, (up, level) in enumerate(rows):
        fine = math.ceil(1 / width / spacing)
        lines = [_sin_cos((height - 2 * (row + (n + .5) / fine)) / (4 * height)) for n in range(fine)]
        for column, (sine, cosine) in enumerate(columns):
            if level * (cosine * sun[0] + sine * sun[1]) + up * sun[2] <= near:
                continue
            # A grid of samples about 1/16 of the solar radius apart, weighted by their solid angle.
            count = math.ceil(max(flat for _, flat in lines) / width / spacing)
            toward = [c * sun[0] + s * sun[1]
                      for s, c in (_sin_cos((column + (n + .5) / count) / width - .5) for n in range(count))]
            inside = math.fsum(flat * sum(flat * side + high * sun[2] >= limit for side in toward)
                               for high, flat in lines)
            if inside:
                shares[row, column] = inside / math.fsum(flat for _, flat in lines) / count
    scale = 2 * math.pi * (1 - limit) / math.fsum(share * solid[row] for (row, _), share in shares.items())
    return {place: share * scale for place, share in shares.items()}


def _air_mass(up):
    """Path length through a thin spherical shell of air, in units of the vertical path."""
    offset = SHELL * up
    return math.sqrt(offset * offset + 2 * SHELL + 1) - offset


def _sky(width, values):
    rows, columns = _grid(width)
    sun = _direction(values['sun_azimuth_degrees'] / 360, values['sun_elevation_degrees'] / 360)
    haze = (values['turbidity'] - 1) * RAYLEIGH[1]
    depths, sun_mass = [clean + haze for clean in RAYLEIGH], _air_mass(sun[2])
    direct = [SUN_IRRADIANCE * _exp(-depth * sun_mass) for depth in depths]
    disk = 2 * math.pi * (1 - _sin_cos(SUN_RADIUS_DEGREES / 360)[1])
    shares = _sun_pixels(width, sun)

    dome, forward = [], MIE_FORWARD
    for row, (up, level) in enumerate(rows[:width // 4]):
        mass = _air_mass(up)
        # Light scattered once into the view, integrated in closed form along the path.
        reach = [light * mass * _fading(depth * (mass - sun_mass)) for light, depth in zip(direct, depths)]
        line = array('d')
        for sine, cosine in columns:
            angle = level * (cosine * sun[0] + sine * sun[1]) + up * sun[2]
            rayleigh = 3 / (16 * math.pi) * (1 + angle * angle)
            spread = 1 + forward * forward - 2 * forward * angle
            mie = haze * (1 - forward * forward) / (4 * math.pi * spread * math.sqrt(spread))
            line.extend([strength * (clean * rayleigh + mie) for strength, clean in zip(reach, RAYLEIGH)])
        dome.append(line)
    for (row, column), share in shares.items():
        for channel in range(3):
            dome[row][3 * column + channel] += share * direct[channel] / disk
    yield from dome
    # The ground reflects what the dome above sends down.
    fallen = [math.fsum(weight * math.fsum(line[channel::3]) for weight, line in zip(_weights(width)[1], dome))
              for channel in range(3)]
    ground = [values['ground_albedo'] / math.pi * light for light in fallen]
    for _ in dome:
        yield array('d', ground) * width


def _checker(width, _):
    height = width // 2
    for row in range(height):
        ring = CHECKER_RINGS - 1 - row * CHECKER_RINGS // height
        line = array('d')
        for sector in range(CHECKER_SECTORS):
            value = math.ldexp(1 if (ring + sector) % 2 == 0 else CHECKER_DARK, ring - 3)
            line.extend([value] * (3 * width // CHECKER_SECTORS))
        yield line


def render(spec):
    """The scene-linear RGB rows of a recipe, from the top, as arrays of doubles."""
    draw = dict(studio_softbox_3point=_studio, physical_sky_day=_sky, calibration_checker_dome=_checker)
    return list(draw[spec['preset']](spec['width'], spec['parameters']))


def transform(rows, *, yaw_degrees=0, exposure_stops=0):
    """Return independent, top-down double rows after yaw and exposure.

    The input is a 2:1 image up to 2048 pixels wide, with finite nonnegative
    RGB channels interleaved in each row. Positive yaw moves radiance right,
    blending neighboring pixels in linear light across the longitude seam.
    Exposure in [-32, 32] stops applies a gain of 2**exposure_stops. Raises
    RigError for invalid inputs or a result above the maximum RGBE channel.
    """
    if isinstance(yaw_degrees, int):
        # Preserve integer precision until after wrapping, while validating the original value.
        yaw = _number(yaw_degrees, -sys.float_info.max, sys.float_info.max, 'yaw_degrees', whole=True) % 360
    else:
        yaw = _number(yaw_degrees, -sys.float_info.max, sys.float_info.max, 'yaw_degrees')
    stops = _number(exposure_stops, -32, 32, 'exposure_stops')
    _check(isinstance(rows, (list, tuple)) and 1 <= len(rows) <= MAX_RECIPE_WIDTH // 2,
           'DIMENSIONS', 'Expected a 2:1 image up to 2048 pixels wide.', 'rows')
    width = 2 * len(rows)
    _check(all(isinstance(line, (array, list, tuple)) and len(line) == 3 * width for line in rows),
           'DIMENSIONS', 'Expected interleaved RGB rows of equal length for a 2:1 image.', 'rows')

    # Sample from the opposite direction of the yaw. Start from the nearest
    # column so the interpolation weight stays at or below one half.
    offset = -math.remainder(yaw, 360.) * width / 360.
    nearest = round(offset)
    residual = offset - nearest
    first = 3 * (nearest % width)
    neighbor = 3 * ((nearest + (1 if residual > 0 else -1)) % width)
    fraction = abs(residual)
    gain = 2.0 ** stops

    result = []
    for line in rows:
        _check(all(isinstance(value, (int, float)) and not isinstance(value, bool)
                   and 0 <= value <= sys.float_info.max for value in line),
               'RADIANCE', 'Expected finite nonnegative RGB channels.', 'rows')
        if not isinstance(line, array) or line.typecode != 'd':
            line = array('d', line)
        turned = line[first:] + line[:first]
        if fraction:
            adjacent = line[neighbor:] + line[:neighbor]
            turned = array('d', ((a + (b - a) * fraction) * gain for a, b in zip(turned, adjacent)))
        elif gain != 1:
            turned = array('d', (value * gain for value in turned))
        _check(max(turned) <= MAX_RGBE_CHANNEL,
               'RADIANCE', 'Transformed radiance exceeds the RGBE range.', 'rows')
        result.append(turned)
    return result


def _luminance(rgb):
    # sum() adds floats differently since Python 3.12.
    return math.fsum(map(mul, LUMINANCE, rgb))


def measure(rows):
    """Peak and irradiance of an image. Each pixel is a patch of constant radiance, integrated exactly."""
    width = len(rows[0]) // 3
    solid, upward, sideways, columns = _weights(width)
    terms = {name: ([], [], []) for name in ('sphere', *DIRECTIONS)}
    peak = 0.0
    for row, line in enumerate(rows):
        channels = [line[channel::3] for channel in range(3)]
        peak = max(peak, max(map(_luminance, zip(*channels))))
        for channel, values in enumerate(channels):
            total = math.fsum(values)
            terms['sphere'][channel].append(solid[row] * total)
            terms['up' if row < len(rows) // 2 else 'down'][channel].append(upward[row] * total)
            for name, weights in zip(DIRECTIONS, columns):
                terms[name][channel].append(sideways[row] * math.fsum(map(mul, values, weights)))

    def summary(channels):
        rgb = [math.fsum(channel) for channel in channels]
        return dict(rgb=rgb, luminance=_luminance(rgb))

    return dict(peak_luminance=peak, peak_channel=max(map(max, rows)), minimum_channel=min(map(min, rows)),
                sphere_irradiance=summary(terms.pop('sphere')),
                plane_irradiance={name: summary(channels) for name, channels in terms.items()})


def _hdr_header(width, height):
    return b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n' % (height, width)


def encode_hdr(rows):
    """Radiance RGBE with run-length coded scanlines; mantissas are rounded to the nearest step."""
    width, result = len(rows[0]) // 3, [_hdr_header(len(rows[0]) // 3, len(rows))]
    for line in rows:
        pixels = bytearray()
        for color in zip(line[::3], line[1::3], line[2::3]):
            exponent = math.frexp(max(color))[1]
            codes = [int(math.ldexp(value, 8 - exponent) + .5) for value in color]
            if max(codes) == 256:
                exponent += 1
                codes = [int(math.ldexp(value, 8 - exponent) + .5) for value in color]
            # A pixel too dark for the format becomes black.
            pixels += bytes((*codes, exponent + 128) if max(codes) and exponent > -128 else 4)
        result.append(bytes((2, 2, width >> 8, width & 255)))
        for channel in range(4):
            values, start = bytes(pixels[channel::4]), 0
            for run in (*re.finditer(rb'(.)\1{3,126}', values, re.DOTALL), None):
                end = run.start() if run else width
                for first in range(start, end, 128):
                    part = values[first:min(first + 128, end)]
                    result.append(bytes((len(part),)) + part)
                if run:
                    start = run.end()
                    result.append(bytes((128 + start - end, values[end])))
    return b''.join(result)


def decode_hdr(data):
    """Read a file of encode_hdr back without any library. lookdev_textures.py reads other files."""
    def expect(condition):
        _check(condition, 'DECODE', 'This is not a complete Radiance file of this generator.')

    match = re.match(rb'#\?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ([1-9]\d{0,4}) \+X ([1-9]\d{0,4})\n', data)
    expect(match)
    height, width = int(match[1]), int(match[2])
    expect(width == 2 * height and MIN_WIDTH <= width <= MAX_RECIPE_WIDTH)
    cursor, rows = match.end(), []
    for _ in range(height):
        expect(data[cursor:cursor + 4] == bytes((2, 2, width >> 8, width & 255)))
        cursor, codes = cursor + 4, bytearray()
        for channel in range(1, 5):
            while len(codes) < channel * width:
                expect(cursor + 1 < len(data))
                count = data[cursor]
                if count > 128:
                    part, used = data[cursor + 1:cursor + 2] * (count - 128), 2
                else:
                    part, used = data[cursor + 1:cursor + 1 + count], 1 + count
                expect(part and len(part) == (count - 128 if count > 128 else count))
                codes += part
                cursor += used
            expect(len(codes) == channel * width)
        line = array('d')
        for red, green, blue, exponent in zip(*(codes[n * width:(n + 1) * width] for n in range(4))):
            scale = math.ldexp(1, exponent - 136) if exponent else 0.0
            line.extend((red * scale, green * scale, blue * scale))
        rows.append(line)
    expect(cursor == len(data))
    return rows


def _exr_header(width, height, bits):
    def attribute(name, kind, value):
        return name + b'\0' + kind + b'\0' + struct.pack('<I', len(value)) + value

    channel = struct.pack('<iIii', 1 if bits == 16 else 2, 0, 1, 1)
    window = struct.pack('<4i', 0, 0, width - 1, height - 1)
    return b''.join((
        b'v/1\x01\x02\0\0\0',
        attribute(b'channels', b'chlist', b''.join(name + b'\0' + channel for name in (b'B', b'G', b'R')) + b'\0'),
        attribute(b'chromaticities', b'chromaticities',
                  struct.pack('<8f', .64, .33, .30, .60, .15, .06, .3127, .3290)),
        attribute(b'compression', b'compression', b'\0'),
        attribute(b'dataWindow', b'box2i', window), attribute(b'displayWindow', b'box2i', window),
        attribute(b'lineOrder', b'lineOrder', b'\0'),
        attribute(b'pixelAspectRatio', b'float', struct.pack('<f', 1)),
        attribute(b'screenWindowCenter', b'v2f', struct.pack('<2f', 0, 0)),
        attribute(b'screenWindowWidth', b'float', struct.pack('<f', 1)), b'\0'))


def encode_exr(rows, bits=32):
    """Uncompressed RGB scanline OpenEXR, because zlib builds compress the same pixels differently."""
    width, height, code = len(rows[0]) // 3, len(rows), 'e' if bits == 16 else 'f'
    header, size = _exr_header(width, height, bits), width * 3 * bits // 8
    first = len(header) + 8 * height
    result = [header, struct.pack('<%dQ' % height, *(first + row * (size + 8) for row in range(height)))]
    for row, line in enumerate(rows):
        result.append(struct.pack('<iI%d%s' % (3 * width, code), row, size, *line[2::3], *line[1::3], *line[::3]))
    return b''.join(result)


def _decode_exr(data, width, height, bits):
    """Read a file of encode_exr back; the layout is fixed by the size."""
    code, size = 'e' if bits == 16 else 'f', width * 3 * bits // 8
    start = len(_exr_header(width, height, bits)) + 8 * height
    rows = []
    for row in range(height):
        values = struct.unpack_from('<%d%s' % (3 * width, code), data, start + row * (size + 8) + 8)
        line = array('d', bytes(24 * width))
        line[2::3], line[1::3], line[::3] = (array('d', values[n * width:(n + 1) * width]) for n in range(3))
        rows.append(line)
    return rows


def synthesize(preset, *, exr_bits=32, **options):
    """Return (recipe, {'hdr': Environment, 'exr': Environment}); see recipe() for the options."""
    spec = recipe(preset, **options)
    _check(type(exr_bits) is int and exr_bits in (16, 32), 'BITS', 'OpenEXR files have 16 or 32 bits per channel.',
           'exr_bits', expected=[16, 32])
    rows = render(spec)
    result = {}
    # Largest error that rounding may cause, as a share of the brightest channel of the pixel.
    for name, bits, share in (('hdr', 32, 1 / 255), ('exr', exr_bits, 1 / 2**(10 if exr_bits == 16 else 23))):
        data = encode_hdr(rows) if name == 'hdr' else encode_exr(rows, exr_bits)
        stored = decode_hdr(data) if name == 'hdr' else _decode_exr(data, spec['width'], spec['height'], exr_bits)
        _check(all(abs(a - b) <= share * max(line[n - n % 3:n - n % 3 + 3]) + 1 / 2**24
                   for line, back in zip(rows, stored, strict=True)
                   for n, (a, b) in enumerate(zip(line, back, strict=True)) if a != b),
               'INTERNAL', 'Internal error: the file does not hold the image.', name)
        # The numbers describe the stored pixels, so they belong to exactly this file.
        result[name] = Environment(data, name, bits, measure(stored))
    return spec, result


def recipe_text(spec):
    """The recipe as one line of canonical JSON, as it is stored in every texture record."""
    return canonical_bytes(spec).decode('utf-8').rstrip('\n')


def _text(value, limit, name):
    _check(isinstance(value, str) and 0 < len(value) <= limit and value.isprintable(), 'TEXT',
           'Expected one line of printable text.', name, expected=limit)
    return value


def _created_at(value):
    try:
        if re.fullmatch(r'\d{4}(-\d\d){2}T\d\d(:\d\d){2}Z', value, re.ASCII):
            return datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ') and value
    except (TypeError, ValueError):
        pass
    raise RigError('HDRI_TIME', 'Expected a UTC time like 2026-01-31T12:00:00Z.', stage='lookdev',
                   asset='created_at') from None


def texture_records(spec, files, name, *, folder='', created_at=None, attribution=None, license_id=UNKNOWN,
                    license_source='No license was stated for this environment.'):
    """Return a texture3d record per file. Paths are `folder` plus the file name."""
    _check(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,99}', name), 'NAME',
           'Use 1 to 100 letters, digits, dots, underscores or hyphens, starting with a letter or digit.', 'name')
    provenance = dict(
        origin='procedural-fixture', tool=GENERATOR + ' ' + VERSION,
        created_at=_created_at(timestamp() if created_at is None else created_at),
        # The recipe is the only source. Its text is the description, so the digest can be checked.
        source_hashes=[hashlib.sha256(recipe_text(spec).encode('utf-8')).hexdigest()],
        attribution=_text('Generated by ' + GENERATOR if attribution is None else attribution, 4096, 'attribution'),
        license=dict(identifier=_text(license_id, 256, 'license'),
                     source=_text(license_source, 4096, 'license_source')))
    _check(isinstance(folder, str), 'PATH', 'Expected a relative folder.', 'folder')
    paths = {key: (folder + '/' if folder else '') + 'environment.' + key for key in files}
    try:
        for path in paths.values():
            portable_path(path)
    except RigError:
        # The original error repeats the path, so it must not stay visible as the cause.
        raise RigError('HDRI_PATH', 'Expected a portable relative folder that leaves room for the file names.',
                       stage='lookdev', asset='folder') from None
    return {key: dict(
        schema_version=1, kind='texture3d', id=name + '-' + key, version='1.0.0', description=recipe_text(spec),
        dependencies=[], capabilities=[], validation_status='unvalidated', provenance=provenance,
        role='environment', encoding='linear-srgb',
        file=dict(path=paths[key], bytes=len(item.data), sha256=hashlib.sha256(item.data).hexdigest()),
        width=spec['width'], height=spec['height'], channels=3, bit_depth=item.bit_depth,
        wrap='repeat', filter='linear', normal_orientation='not-applicable') for key, item in files.items()}


def report(spec, files):
    """The recipe, and the digest, peak and irradiance of each file."""
    return dict(ok=True, recipe=spec, files={key: dict(
        file='environment.' + key, record='environment-' + key + '.json', bit_depth=item.bit_depth,
        bytes=len(item.data), sha256=hashlib.sha256(item.data).hexdigest(), **item.measured)
        for key, item in files.items()}, network_calls=False)


def write_set(destination, spec, files, records):
    """Publish both files, their records and report.json as one new folder; an existing path is never replaced."""
    try:
        _publish(Path(destination), spec, files, records)
    except RigError:
        raise
    except (OSError, ValueError) as exc:
        # The pinning adapters reject unsupported path components with ValueError.
        # The full exception text can hold the local path.
        message = getattr(exc, 'strerror', None) or 'File access failed.'
        raise RigError('HDRI_IO', message, stage='lookdev', asset='output') from None


def _publish(destination, spec, files, records):
    _check(destination.name not in ('', '..') and '\0' not in str(destination), 'OUTPUT',
           'Choose a name for the new folder.', 'output')
    # Existence checks can hide encoding errors in both the parent and the leaf.
    os.fsencode(destination)
    _check(destination.parent.is_dir(), 'OUTPUT', 'The folder that will hold the new folder does not exist.', 'output')
    _check(not os.path.lexists(destination), 'EXISTS', 'The output already exists; choose a new folder.', 'output')
    if atomic_publish.windows_private_stage_supported():
        with atomic_publish.windows_private_stage(destination.parent, prefix='.hdri-') as stage:
            _write_payload(lambda name: (stage.path / name).open('xb'), spec, files, records)
            stage.publish_to(destination)
        return

    with atomic_publish.pinned_directory_fd(destination.parent) as parent:
        with atomic_publish.private_stage_fd(parent, prefix='.hdri-') as stage:
            os.mkdir('set', dir_fd=stage)

            def opener(path, flags):
                return os.open(path, flags, dir_fd=stage)

            _write_payload(lambda name: open('set/' + name, 'xb', opener=opener), spec, files, records)
            atomic_publish.rename_no_replace_at(stage, 'set', parent, destination.name)


def _write_payload(create, spec, files, records):
    for key in ('hdr', 'exr'):
        with create('environment.' + key) as stream:
            stream.write(files[key].data)
        with create('environment-' + key + '.json') as stream:
            stream.write(canonical_bytes(records[key]))
    with create('report.json') as stream:
        stream.write(canonical_bytes(report(spec, files)))


def presets():
    """Describe every preset and its parameters."""
    return dict(ok=True, generator=GENERATOR, version=VERSION, width=[MIN_WIDTH, MAX_RECIPE_WIDTH], presets={
        name: dict(summary=item.summary, parameters={key: value._asdict() for key, value in item.parameters.items()})
        for name, item in PRESETS.items()})


def _generate(args):
    given = {}
    for item in args.parameter:
        name, separator, text = item.partition('=')
        try:
            given[name], repeated = float(text), name in given
        except ValueError:
            separator = ''
        _check(separator and not repeated, 'ARGUMENT', 'Expected --parameter NAME=NUMBER, once per name.', 'parameter')
    provided = {name: value for name, value in (('attribution', args.attribution), ('license_id', args.license),
                                                ('license_source', args.license_source)) if value is not None}
    spec, files = synthesize(args.preset, width=args.width, parameters=given, exr_bits=args.exr_bits)
    records = texture_records(spec, files, args.name, created_at=args.created_at, **provided)
    write_set(args.output, spec, files, records)
    return report(spec, files)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Write procedural equirectangular HDR environments.')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('presets', help='List the presets, their parameters and their defaults.')
    make = commands.add_parser('generate', help='Write an .hdr and an .exr file with their records to a new folder.')
    make.add_argument('--preset', required=True, help='One of: ' + ', '.join(PRESETS))
    make.add_argument('--output', required=True, help='Folder to create. It must not exist yet.')
    make.add_argument('--name', required=True, help='Start of every record ID.')
    make.add_argument('--width', type=int, default=1024, help='Multiple of 16; the height is half of it.')
    make.add_argument('--exr-bits', type=int, default=32, help='16 or 32 bits per channel in the .exr file.')
    make.add_argument('--parameter', action='append', default=[], metavar='NAME=NUMBER')
    make.add_argument('--created-at', help='UTC time for the records (YYYY-MM-DDTHH:MM:SSZ); default is now.')
    make.add_argument('--attribution')
    make.add_argument('--license', help='License identifier for the records; default is ' + UNKNOWN + '.')
    make.add_argument('--license-source')
    args = parser.parse_args(argv)
    try:
        print(json.dumps(presets() if args.command == 'presets' else _generate(args), indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
