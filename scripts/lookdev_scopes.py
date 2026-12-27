"""Offline false-color exposure scope for linear-sRGB and sRGB sample arrays.

IRE is 100 times the sRGB encoding of Rec.709 linear luminance. Encoded
samples are first decoded to linear RGB; no view transform or tone mapping is
applied. This measures luminance, not individual channel clipping. Values below
zero luminance are treated as black; HDR values remain above 100 IRE.
"""

MAX_PIXELS = 1_000_000
BAND_COLORS = {
    'shadow': (64, 0, 128),
    'neutral': (128, 128, 128),
    'middle_grey': (0, 200, 0),
    'skin': (255, 128, 160),
    'highlight': (255, 0, 0),
}


def false_color(samples, *, encoding):
    """Return (uint8 RGB preview, band-count dict) for an H x W x 3 array.

    ``encoding`` is 'linear' for floating point scene-linear RGB, or 'srgb'
    for floating point samples in [0, 1] or decoded 8-bit PNG RGB samples.
    The bands are shadow <=5, middle grey [45,52), skin [52,60], highlight
    >=95 IRE, and neutral elsewhere. IRE is rounded to 12 decimal places
    before band selection to stabilize mathematically exact boundaries.
    """
    import numpy as np

    if not isinstance(samples, np.ndarray) or samples.ndim != 3 or samples.shape[2] != 3:
        raise ValueError('samples must be an H x W x 3 numpy array')
    height, width, _ = samples.shape
    if not height or not width or height * width > MAX_PIXELS:
        raise ValueError('image is empty or exceeds the pixel limit')
    if encoding not in ('linear', 'srgb'):
        raise ValueError('encoding must be linear or srgb')
    if samples.dtype == np.uint8 and encoding == 'srgb':
        rgb = samples.astype(np.float64) / 255.0
    elif np.issubdtype(samples.dtype, np.floating):
        rgb = samples.astype(np.float64)
    else:
        raise ValueError('samples must be floats or sRGB uint8')
    if not np.isfinite(rgb).all():
        raise ValueError('samples must be finite')
    if encoding == 'srgb':
        if np.any((rgb < 0) | (rgb > 1)):
            raise ValueError('sRGB samples must be in [0, 1]')
        rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)

    luminance = np.maximum(0.0, rgb[..., 0] * .2126 + rgb[..., 1] * .7152 + rgb[..., 2] * .0722)
    ire = np.round(100 * np.where(luminance <= .0031308, 12.92 * luminance,
                                  1.055 * luminance ** (1 / 2.4) - .055), 12)
    masks = {
        'shadow': ire <= 5,
        'middle_grey': (ire >= 45) & (ire < 52),
        'skin': (ire >= 52) & (ire <= 60),
        'highlight': ire >= 95,
    }
    masks['neutral'] = ~(masks['shadow'] | masks['middle_grey'] | masks['skin'] | masks['highlight'])
    preview = np.empty((height, width, 3), dtype=np.uint8)
    counts = {}
    for band, color in BAND_COLORS.items():
        preview[masks[band]] = color
        counts[band] = int(np.count_nonzero(masks[band]))
    return preview, counts
