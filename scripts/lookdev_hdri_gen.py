"""Deterministic scene-linear studio environment and Radiance RGBE encoding.

Pixels are sampled at equirectangular pixel centers: longitude -180 to +180
left to right and latitude +90 to -90 top to bottom. Angles are in degrees;
longitude wraps at the seam. The result is a top-down list of RGB float rows.
"""
import math

MAX_PIXELS = 1_048_576
MAX_WIDTH = 32767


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
    """Return bounded linear RGB pixels for a warm key, cool fill and rim."""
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
