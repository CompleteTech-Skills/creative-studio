"""Offline false-color, RGB waveform and Rec.709 CbCr scopes.

``linear`` inputs are scene-linear RGB and ``srgb`` inputs are transfer-encoded
Rec.709/sRGB RGB. Scope plots use the Rec.709 transfer-encoded signal. Their
display range is [0, 1]; out-of-range values are clamped only when choosing
plot coordinates. Diagnostics are measured from the unclamped linear samples.
All percentages use the number of source pixels (height * width) as their
denominator. The scope plotting area is 256 by 256 pixels.
"""

MAX_PIXELS = 1_000_000
BAND_COLORS = {
    'shadow': (64, 0, 128),
    'neutral': (128, 128, 128),
    'middle_grey': (0, 200, 0),
    'skin': (255, 128, 160),
    'highlight': (255, 0, 0),
}

SCOPE_SIZE = 256
REC709_COLOR_TARGETS = {
    # Rec.709 75% and 100% color-bar code values, in RGB order.
    '75%': {
        'white': (.75, .75, .75), 'yellow': (.75, .75, 0),
        'cyan': (0, .75, .75), 'green': (0, .75, 0),
        'magenta': (.75, 0, .75), 'red': (.75, 0, 0),
        'blue': (0, 0, .75),
    },
    '100%': {
        'white': (1, 1, 1), 'yellow': (1, 1, 0),
        'cyan': (0, 1, 1), 'green': (0, 1, 0),
        'magenta': (1, 0, 1), 'red': (1, 0, 0),
        'blue': (0, 0, 1),
    },
}


def _prepare_samples(samples, encoding):
    """Validate samples and return (linear RGB, Rec.709 encoded RGB)."""
    import numpy as np

    if not isinstance(samples, np.ndarray) or samples.ndim != 3 or samples.shape[2] != 3:
        raise ValueError('samples must be an H x W x 3 numpy array')
    height, width, _ = samples.shape
    if not height or not width or height * width > MAX_PIXELS:
        raise ValueError('image is empty or exceeds the pixel limit')
    if encoding not in ('linear', 'srgb'):
        raise ValueError('encoding must be linear or srgb')
    if samples.dtype == np.uint8 and encoding == 'srgb':
        encoded = samples.astype(np.float64) / 255.0
        linear = np.where(encoded <= .04045, encoded / 12.92,
                          ((encoded + .055) / 1.055) ** 2.4)
    elif np.issubdtype(samples.dtype, np.floating):
        values = samples.astype(np.float64)
        if encoding == 'srgb':
            if np.any((values < 0) | (values > 1)):
                raise ValueError('sRGB samples must be in [0, 1]')
            encoded = values
            linear = np.where(encoded <= .04045, encoded / 12.92,
                              ((encoded + .055) / 1.055) ** 2.4)
        else:
            linear = values
            # Piecewise assignment avoids evaluating fractional powers for
            # negative scene-linear values, which remain valid gamut samples.
            encoded = np.empty_like(linear)
            low = linear <= .0031308
            encoded[low] = 12.92 * linear[low]
            encoded[~low] = 1.055 * linear[~low] ** (1 / 2.4) - .055
    else:
        raise ValueError('samples must be floats or sRGB uint8')
    if not np.isfinite(linear).all() or not np.isfinite(encoded).all():
        raise ValueError('samples must be finite')
    return linear, encoded


def _diagnostics(linear, encoded):
    """Measure signal warnings before any scope-display clamping."""
    import numpy as np

    luminance = linear[..., 0] * .2126 + linear[..., 1] * .7152 + linear[..., 2] * .0722
    # Underexposure uses 5 IRE in the Rec.709 encoded luma signal. A clipped
    # pixel has any scene-linear channel at or above 1.0; gamut violation is
    # any channel below 0 or above 1.0. Each predicate counts source pixels.
    y_encoded = np.where(luminance <= .0031308, 12.92 * luminance,
                         1.055 * np.maximum(luminance, 0) ** (1 / 2.4) - .055)
    under = y_encoded <= .05
    clipped = np.any(linear >= 1.0, axis=2)
    gamut = np.any((linear < 0.0) | (linear > 1.0), axis=2)
    denominator = int(linear.shape[0] * linear.shape[1])
    under_count = int(np.count_nonzero(under))
    clipped_count = int(np.count_nonzero(clipped))
    gamut_count = int(np.count_nonzero(gamut))
    return {
        'denominator': denominator,
        'underexposed_count': under_count,
        'underexposed_denominator': denominator,
        'underexposed_pct': 100.0 * under_count / denominator,
        'clipped_count': clipped_count,
        'clipped_denominator': denominator,
        'clipped_pct': 100.0 * clipped_count / denominator,
        'gamut_violation_count': gamut_count,
        'gamut_violation_denominator': denominator,
        'gamut_violation_pct': 100.0 * gamut_count / denominator,
        'plot_signal': 'Rec.709 transfer-encoded RGB, clamped to [0, 1] for display',
        'plot_limits': [0.0, 1.0],
        'out_of_range_display': 'clamp coordinates; retain unclamped diagnostics',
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

    rgb, _ = _prepare_samples(samples, encoding)
    height, width = rgb.shape[:2]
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


def rgb_waveform(samples, *, encoding):
    """Return a 256x256 additive RGB waveform and exact pixel diagnostics.

    The R, G and B channel panels are stacked from top to bottom. Source
    columns map linearly to x=0..255 (a one-column image maps to x=128).
    Within each panel, transfer-encoded channel values run from the top to
    bottom of that panel; values outside [0,1] use the nearest edge for
    display while diagnostics use source data. Each observed sample adds a
    full-brightness mark in its channel color.
    """
    import numpy as np

    linear, encoded = _prepare_samples(samples, encoding)
    height, width = linear.shape[:2]
    plot = np.zeros((SCOPE_SIZE, SCOPE_SIZE, 3), dtype=np.uint8)
    xs = np.full(width, SCOPE_SIZE // 2, dtype=np.int64) if width == 1 else np.rint(
        np.arange(width) * (SCOPE_SIZE - 1) / (width - 1)).astype(np.int64)
    display = np.clip(encoded, 0.0, 1.0)
    for channel in range(3):
        ys = np.rint((channel + 1.0 - display[..., channel]) *
                     (SCOPE_SIZE - 1) / 3.0).astype(np.int64)
        for row in range(height):
            plot[ys[row], xs, channel] = 255
    return plot, _diagnostics(linear, encoded)


def _cbcr(encoded):
    """Return Rec.709 Y'CbCr chroma coordinates from encoded RGB."""
    import numpy as np

    y = encoded[..., 0] * .2126 + encoded[..., 1] * .7152 + encoded[..., 2] * .0722
    cb = (encoded[..., 2] - y) / 1.8556
    cr = (encoded[..., 0] - y) / 1.5748
    return cb, cr


def _target_coordinates():
    """Return target names and integer plot coordinates for the reticle."""
    import numpy as np

    targets = {}
    for level, colors in REC709_COLOR_TARGETS.items():
        targets[level] = {}
        for name, rgb in colors.items():
            r, g, b = rgb
            y = .2126 * r + .7152 * g + .0722 * b
            cb = (b - y) / 1.8556
            cr = (r - y) / 1.5748
            x = int(np.rint((cb + .5) * 255))
            row = int(np.rint((.5 - cr) * 255))
            targets[level][name] = [x, row]
    return targets


def _draw_label(plot, x, y, text, color):
    """Draw compact 3x5 bitmap text, clipped to the scope canvas."""
    glyphs = {
        '7': ('111', '001', '010', '010', '010'),
        '5': ('111', '100', '110', '001', '110'),
        '1': ('010', '110', '010', '010', '111'),
        '0': ('111', '101', '101', '101', '111'),
        '%': ('101', '001', '010', '100', '101'),
    }
    for character_index, character in enumerate(text):
        bitmap = glyphs[character]
        left = x + character_index * 4
        for dy, line in enumerate(bitmap):
            for dx, pixel in enumerate(line):
                px, py = left + dx, y + dy
                if pixel == '1' and 0 <= px < SCOPE_SIZE and 0 <= py < SCOPE_SIZE:
                    plot[py, px] = color


def vectorscope(samples, *, encoding):
    """Return a 256x256 CbCr scope plot and exact pixel diagnostics.

    Rec.709 Y'CbCr is computed from transfer-encoded RGB. Cb and Cr are
    displayed over [-0.5, 0.5], with neutral at (128,128); samples outside
    that range clamp to the plot edge. Samples are additive full-brightness
    RGB marks. The reticle shows named Rec.709 75% and 100% color-bar targets;
    diagnostics include the exact target coordinates.
    """
    import numpy as np

    linear, encoded = _prepare_samples(samples, encoding)
    cb, cr = _cbcr(encoded)
    plot = np.zeros((SCOPE_SIZE, SCOPE_SIZE, 3), dtype=np.uint8)
    xs = np.rint((np.clip(cb, -.5, .5) + .5) * (SCOPE_SIZE - 1)).astype(np.int64)
    ys = np.rint((.5 - np.clip(cr, -.5, .5)) * (SCOPE_SIZE - 1)).astype(np.int64)
    # Point colors use clamped signal RGB, independent of density and input
    # scan order. The max operation makes overlapping samples repeatable.
    colors = np.rint(np.clip(encoded, 0.0, 1.0) * 255).astype(np.uint8)
    np.maximum.at(plot, (ys.ravel(), xs.ravel()), colors.reshape(-1, 3))

    target_coordinates = _target_coordinates()
    # Reticle target rings are drawn before labels and samples, so a sample
    # remains visible at its exact coordinate.
    for level, targets in target_coordinates.items():
        marker = (80, 80, 80) if level == '75%' else (150, 150, 150)
        for x, y in targets.values():
            if 1 <= x < SCOPE_SIZE - 1 and 1 <= y < SCOPE_SIZE - 1:
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    plot[y + dy, x + dx] = np.maximum(plot[y + dy, x + dx], marker)
    _draw_label(plot, 6, 6, '75%', (96, 96, 96))
    _draw_label(plot, 6, 13, '100%', (180, 180, 180))
    # Re-apply samples so sample marks take precedence over reticle marks.
    np.maximum.at(plot, (ys.ravel(), xs.ravel()), colors.reshape(-1, 3))
    diagnostics = _diagnostics(linear, encoded)
    diagnostics['vectorscope_limits_cb_cr'] = [-0.5, 0.5]
    diagnostics['rec709_color_targets'] = target_coordinates
    return plot, diagnostics
