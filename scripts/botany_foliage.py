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
    """Rasterize a blade, compound leaf, needle cluster, or petal.

    Sizes are bounded to 16..512 pixels. Dimensions are in (0, 1], vein
    widths in [1e-6, 0.1], and 1..32 pairs of secondary veins are supported.
    Raises ValueError if the blade is too small to intersect the sampling grid
    at the requested size; increase its length, width, or image size.
    Pillow is loaded only when generation is requested.
    """
    old_shape = shape in ('ovate', 'lanceolate')
    if not old_shape and shape not in ('palmate', 'needle_cluster', 'fern_frond', 'petal'):
        raise ValueError('shape must be ovate, lanceolate, palmate, needle_cluster, fern_frond, or petal')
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

    if not old_shape:
        return _generate_compound_textures(
            Image, shape, size, length, width, vein_count,
            midrib_width, secondary_width)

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


def _segment_distance(x, y, ax, ay, bx, by):
    """Return distance from a point to a bounded segment and its parameter."""
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom == 0:
        return math.hypot(x - ax, y - ay), 0.0
    u = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / denom))
    return math.hypot(x - (ax + u * dx), y - (ay + u * dy)), u


def _shape_covered(shape, x, t, length, width, vein_count):
    """Bounded implicit silhouettes in blade-local coordinates."""
    y = t * length
    half = width * 0.5
    if shape == 'petal':
        # A softly pointed oval, with a narrow attachment at its lower end.
        yy = (y - length * 0.5) / (length * 0.5)
        return (x / half) ** 2 + yy * yy <= 1.0
    if shape == 'palmate':
        # Five narrow-based lobes radiate from a shared palm. Each ellipse
        # reaches one tip, leaving visible valleys between neighboring lobes.
        hub_y = length * 0.68
        ends = ((0.0, length * 0.08), (-0.39 * width, length * 0.33),
                (0.39 * width, length * 0.33), (-0.22 * width, length * 0.18),
                (0.22 * width, length * 0.18))
        if (x / (0.10 * width)) ** 2 + ((y - hub_y) / (0.12 * length)) ** 2 <= 1:
            return True
        for ex, ey in ends:
            # Ellipses around the hub-to-tip ray make distinct rounded lobes.
            d, u = _segment_distance(x, y, 0.0, hub_y, ex, ey)
            radius = width * (0.105 + 0.045 * math.sin(math.pi * u))
            if d <= radius:
                return True
        return False
    if shape == 'needle_cluster':
        # Seven slender needles share a compact basal attachment and fan out.
        for i in range(7):
            spread = (i - 3) / 3
            ax, ay = 0.0, length * 0.88
            bx, by = spread * width * 0.43, length * (0.14 + 0.045 * abs(spread))
            d, u = _segment_distance(x, y, ax, ay, bx, by)
            radius = width * (0.022 + 0.022 * math.sin(math.pi * u))
            if d <= radius:
                return True
        return False
    # Fern rachis with evenly spaced, opposite pinnae. Their tips alternate
    # slightly in length while the overall frond stays bilaterally balanced.
    rachis_d, _ = _segment_distance(x, y, 0.0, length * 0.94, 0.0, length * 0.08)
    if rachis_d <= width * 0.018:
        return True
    pairs = max(3, min(9, (vein_count + 1) // 2))
    for i in range(pairs):
        u = (i + 0.65) / (pairs + 0.15)
        cy = length * (0.12 + 0.76 * u)
        reach = width * (0.16 + 0.29 * math.sin(math.pi * u) ** 0.7)
        for side in (-1, 1):
            d, along = _segment_distance(x, y, 0.0, cy, side * reach, cy - length * 0.085)
            if d <= width * (0.022 + 0.014 * math.sin(math.pi * along)):
                return True
    return False


def _height_value(shape, x, t, length, width, vein_count, midrib_width, secondary_width):
    """One shared vein relief field used by color and tangent normals."""
    y = t * length
    mid = math.exp(-((x / midrib_width) ** 2))
    secondary = 0.0
    if shape == 'petal':
        # A central vein plus paired curved lateral veins.
        for side in (-1, 1):
            for i in range(1, 4):
                u = i / 4
                vx = side * width * 0.34 * u
                vy = length * (0.5 + 0.30 * u)
                d, _ = _segment_distance(x, y, 0.0, length * 0.5, vx, vy)
                secondary += math.exp(-((d / secondary_width) ** 2))
    elif shape == 'needle_cluster':
        for i in range(7):
            spread = (i - 3) / 3
            d, _ = _segment_distance(x, y, 0.0, length * 0.88,
                                     spread * width * 0.43, length * (0.14 + 0.045 * abs(spread)))
            secondary += math.exp(-((d / secondary_width) ** 2))
    elif shape == 'fern_frond':
        d, _ = _segment_distance(x, y, 0.0, length * 0.94, 0.0, length * 0.08)
        mid = max(mid, math.exp(-((d / midrib_width) ** 2)))
        pairs = max(3, min(9, (vein_count + 1) // 2))
        for i in range(pairs):
            u = (i + 0.65) / (pairs + 0.15)
            cy = length * (0.12 + 0.76 * u)
            reach = width * (0.16 + 0.29 * math.sin(math.pi * u) ** 0.7)
            for side in (-1, 1):
                d, _ = _segment_distance(x, y, 0.0, cy, side * reach, cy - length * 0.085)
                secondary += math.exp(-((d / secondary_width) ** 2))
    else:  # palmate radiating veins
        rays = ((0.0, length * 0.08), (-0.39 * width, length * 0.33),
                (0.39 * width, length * 0.33), (-0.22 * width, length * 0.18),
                (0.22 * width, length * 0.18))
        for ex, ey in rays:
            d, _ = _segment_distance(x, y, 0.0, length * 0.68, ex, ey)
            secondary += math.exp(-((d / secondary_width) ** 2))
    return 0.0015 * mid + 0.0006 * secondary


def _generate_compound_textures(Image, shape, size, length, width, vein_count,
                                midrib_width, secondary_width):
    top = (1 - length) / 2
    albedo, alpha, normal, subsurface = bytearray(), bytearray(), bytearray(), bytearray()
    # Four-by-four supersampling is fixed, so work is bounded by size^2*16.
    offsets = (0.125, 0.375, 0.625, 0.875)
    for row in range(size):
        for col in range(size):
            covered = 0
            for sy in offsets:
                t = ((row + sy) / size - top) / length
                if 0 < t < 1:
                    for sx in offsets:
                        x = (col + sx - size / 2) / size
                        covered += _shape_covered(shape, x, t, length, width, vein_count)
            a = round(covered * 255 / 16)
            alpha.append(a)
            if not a:
                albedo.extend((0, 0, 0, 0))
                normal.extend((0, 0, 0, 0))
                subsurface.append(0)
                continue
            x = (col + 0.5 - size / 2) / size
            t = ((row + 0.5) / size - top) / length
            h = _height_value(shape, x, t, length, width, vein_count,
                              midrib_width, secondary_width)
            # A centered finite difference derives all tangent slopes from the
            # exact same scalar relief that drives vein tint and transmission.
            e = 1.0 / size
            hx1 = _height_value(shape, x + e, t, length, width, vein_count, midrib_width, secondary_width)
            hx0 = _height_value(shape, x - e, t, length, width, vein_count, midrib_width, secondary_width)
            hy1 = _height_value(shape, x, t + e / length, length, width, vein_count, midrib_width, secondary_width)
            hy0 = _height_value(shape, x, t - e / length, length, width, vein_count, midrib_width, secondary_width)
            height_x, height_y = (hx1 - hx0) / (2 * e), (hy1 - hy0) / (2 * e)
            tint = min(1.0, h / 0.0021)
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
