"""Generate straight botanical blade textures from explicit parameters.

Coordinates are normalized to the square: length and width are the maximum
blade dimensions, centered in the image, with the tip at the top. Vein widths
are fractions of the square and vein_count is the number of paired secondary
veins. The normal map uses +X right, +Y down, +Z out of the image.

Returns Pillow images: premultiplied ``RGBa`` albedo, ``L`` alpha, straight
``RGBA`` normal (with the same alpha), and ``L`` subsurface. The albedo must be
sampled and blended as premultiplied alpha; unpremultiply only after filtering.
This avoids dark/colored fringes while keeping transparent pixels black. Normal
maps need alpha-aware filtering and renormalization after sampling.
"""
import math


def generate_blade_textures(*, shape, size, length, width, vein_count,
                            midrib_width=0.012, secondary_width=0.006):
    """Rasterize an ovate or lanceolate blade, returning four aligned maps.

    Sizes are bounded to 16..512 pixels. Dimensions are in (0, 1], vein
    widths in [1e-6, 0.1], and 1..32 pairs of secondary veins are supported.
    Raises ValueError if the blade is too small to intersect the sampling grid
    at the requested size; increase its length, width, or image size.
    Pillow is loaded only when generation is requested.
    """
    if shape not in ('ovate', 'lanceolate'):
        raise ValueError('shape must be ovate or lanceolate')
    if type(size) is not int or not 16 <= size <= 512:
        raise ValueError('size must be an integer from 16 to 512')
    if type(vein_count) is not int or not 1 <= vein_count <= 32:
        raise ValueError('vein_count must be an integer from 1 to 32')
    for name, value, maximum in (('length', length, 1), ('width', width, 1),
                                  ('midrib_width', midrib_width, 0.1),
                                  ('secondary_width', secondary_width, 0.1)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 < value <= maximum):
            raise ValueError(f'{name} must be finite and in (0, {maximum}]')
    for name, value in (('midrib_width', midrib_width),
                        ('secondary_width', secondary_width)):
        if value < 1e-6:
            raise ValueError(f'{name} must be at least 1e-6')
    from PIL import Image

    # Warp ovate length so its full-width peak lies toward the base.
    exponent = 0.7 if shape == 'ovate' else 1.5
    top = (1 - length) / 2
    starts = [(i + 1) / (vein_count + 2) * 0.78 for i in range(vein_count)]
    albedo, alpha, normal, subsurface = bytearray(), bytearray(), bytearray(), bytearray()
    for row in range(size):
        for col in range(size):
            covered = 0
            for sy in (0.125, 0.375, 0.625, 0.875):
                t = ((row + sy) / size - top) / length
                if 0 < t < 1:
                    profile_t = t ** 1.5 if shape == 'ovate' else t
                    half = width * 0.5 * math.sin(math.pi * profile_t) ** exponent
                    for sx in (0.125, 0.375, 0.625, 0.875):
                        covered += abs((col + sx - size / 2) / size) <= half
            a = round(covered * 255 / 16)
            alpha.append(a)
            if not a:
                albedo.extend((0, 0, 0, 0))
                normal.extend((0, 0, 0, 0))
                subsurface.append(0)
                continue
            x = (col + 0.5 - size / 2) / size
            t = ((row + 0.5) / size - top) / length
            mid = math.exp(-(x / midrib_width) ** 2)
            # Analytic height gradients keep normal direction consistent with
            # the raised midrib and secondary veins even at partial pixels.
            height_x = -2 * x / midrib_width**2 * mid * 0.0015
            height_y = 0.0
            secondary = 0.0
            for start in starts:
                u = (t - start) / 0.22
                if 0 < u < 1:
                    d = abs(x) - (0.005 + (t - start) * width * 0.75)
                    g = math.exp(-(d / secondary_width) ** 2)
                    fade = math.sin(math.pi * u) ** 2
                    secondary += g * fade
                    slope = -2 * d / secondary_width**2 * g
                    # At the symmetric cusp the average of the two slopes is zero.
                    side = 1 if x > 0 else -1 if x < 0 else 0
                    height_x += 0.0006 * slope * fade * side
                    height_y += 0.0006 / length * (slope * -width * 0.75 * fade
                                  + g * math.pi / 0.22 * math.sin(2 * math.pi * u))
            tint = min(1.0, 0.75 * mid + 0.55 * secondary)
            rgb = (48 + 75 * tint, 119 + 52 * tint, 43 + 43 * tint)
            albedo.extend((*[round(c * a / 255) for c in rgb], a))
            mag = math.sqrt(height_x**2 + height_y**2 + 1)
            n = (-height_x / mag, -height_y / mag, 1 / mag)
            normal.extend((*[round((v * 0.5 + 0.5) * 255) for v in n], a))
            subsurface.append(max(1, round(a * (0.65 - 0.25 * tint))))
    if not any(alpha):
        raise ValueError('blade is too small for the sampling grid at this size')
    return {
        'albedo': Image.frombytes('RGBa', (size, size), bytes(albedo)),
        'alpha': Image.frombytes('L', (size, size), bytes(alpha)),
        'normal': Image.frombytes('RGBA', (size, size), bytes(normal)),
        'subsurface': Image.frombytes('L', (size, size), bytes(subsurface)),
    }
