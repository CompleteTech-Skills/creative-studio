"""Deterministic, in-memory procedural fabric repeats.

Repeat dimensions are meters along warp and weft. Grain is the warp direction
counterclockwise from panel +x, with weft 90 degrees counterclockwise. Images
cover one repeat in these coordinates (pixel centers, no duplicated border).
Normals are encoded in the panel +x, +y, +z tangent frame, with +y up; callers
using another texture/normal convention must transform it themselves. Albedo
and roughness are linear values encoded as 8-bit RGBA, not color-managed files.
No panel mesh, atlas, seam or export is involved.
"""

import math

from PIL import Image

# Each term is (warp frequency, weft frequency, weight). Integer frequencies
# make every term periodic on the same physical repeat in both directions.
_FABRICS = {
    'cotton_twill': ((0.66, 0.60, 0.50), 0.78,
                     ((3, 1, .48), (4, 0, .22), (0, 4, .18), (2, -2, .12))),
    'denim': ((0.12, 0.22, 0.38), 0.72,
              ((3, 1, .50), (4, 0, .22), (0, 4, .18), (1, -3, .10))),
    'knit_rib': ((0.61, 0.56, 0.49), 0.83,
                 ((0, 4, .55), (1, 4, .25), (2, 0, .12), (2, -4, .08))),
    'ripstop_nylon': ((0.32, 0.38, 0.29), 0.49,
                      ((8, 0, .28), (0, 8, .28), (1, 0, .22), (0, 1, .22))),
}
_MAX_EDGE = 2048
_MAX_PIXELS = 1024 * 1024


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('expected a finite number')
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise ValueError('expected a finite number') from None
    if not math.isfinite(value):
        raise ValueError('expected a finite number')
    return value


def _pair(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError('expected a pair')
    return value


def _parameters(fabric, repeat_m, grain_angle_deg):
    if not isinstance(fabric, str) or fabric not in _FABRICS:
        raise ValueError('unknown fabric')
    repeat = tuple(_number(v) for v in _pair(repeat_m))
    # Bound the physical scale and its ratio before any image allocation.
    if any(not 1e-6 <= v <= 10 for v in repeat):
        raise ValueError('repeat dimensions must be between 1 micrometer and 10 meters')
    angle = math.radians(_number(grain_angle_deg) % 360)
    return repeat, math.cos(angle), math.sin(angle)


def _surface(fabric, u, v, repeat, cosine, sine):
    color, roughness, terms = _FABRICS[fabric]
    height = du = dv = 0.0
    for fu, fv, weight in terms:
        phase = math.tau * (fu * u + fv * v)
        height += weight * math.cos(phase)
        derivative = -math.tau * weight * math.sin(phase)
        du += derivative * fu
        dv += derivative * fv
    # A small relief amplitude relative to the smaller physical repeat.
    amplitude = min(repeat) * 0.006
    gu, gv = amplitude * du / repeat[0], amplitude * dv / repeat[1]
    nx = -(gu * cosine - gv * sine)
    ny = -(gu * sine + gv * cosine)
    length = math.sqrt(nx * nx + ny * ny + 1)
    normal = (nx / length, ny / length, 1 / length)
    albedo = tuple(max(0., min(1., c * (1 + .18 * height))) for c in color)
    rough = max(0., min(1., roughness - .08 * height))
    return albedo, (rough,), normal


def sample_weave(fabric, point_m, repeat_m, grain_angle_deg=0):
    """Sample linear albedo, roughness and unit normal at a panel point.

    Returns (RGB, (roughness,), normal XYZ) as floats. Each panel coordinate
    must have magnitude at most 1024 times the shorter repeat. When both
    points are in range, a single physical warp or weft repeat changes
    each component by at most 5e-11 (absolute error).
    """
    repeat, cosine, sine = _parameters(fabric, repeat_m, grain_angle_deg)
    x, y = (_number(v) for v in _pair(point_m))
    # Either coordinate can project onto the shorter repeat. At 2**10
    # repeats, binary64 spacing is 2**-42 repeats, leaving headroom for
    # translation, rotation and the eighth harmonic in the ripstop normal.
    limit = 1024 * min(repeat)
    if abs(x) > limit or abs(y) > limit:
        raise ValueError('point outside supported range')
    u = ((x * cosine + y * sine) / repeat[0]) % 1
    v = ((-x * sine + y * cosine) / repeat[1]) % 1
    return _surface(fabric, u, v, repeat, cosine, sine)


def render_weave(fabric, size, repeat_m, grain_angle_deg=0):
    """Return albedo, normal and roughness RGBA Pillow images for one repeat.

    Raster x and y advance along warp and weft respectively. Dimensions are
    limited to 2048 per edge and 1,048,576 pixels total before allocation.
    """
    size = _pair(size)
    if any(type(v) is not int or v < 1 or v > _MAX_EDGE for v in size):
        raise ValueError('invalid image dimensions')
    width, height = size
    if width * height > _MAX_PIXELS:
        raise ValueError('image exceeds pixel limit')
    repeat, cosine, sine = _parameters(fabric, repeat_m, grain_angle_deg)
    images = {name: Image.new('RGBA', (width, height))
              for name in ('albedo', 'normal', 'roughness')}
    pixels = {name: image.load() for name, image in images.items()}

    def byte(value):
        return int(max(0., min(1., value)) * 255 + .5)

    for y in range(height):
        for x in range(width):
            color, rough, normal = _surface(fabric, (x + .5) / width,
                                             (y + .5) / height, repeat, cosine, sine)
            pixels['albedo'][x, y] = tuple(byte(c) for c in color) + (255,)
            pixels['roughness'][x, y] = (byte(rough[0]),) * 3 + (255,)
            pixels['normal'][x, y] = tuple(byte(c * .5 + .5) for c in normal) + (255,)
    return images
