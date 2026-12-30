"""Offline measurements of caller-supplied display-referred RGB swatches.

These measurements do not render, apply a view transform, or judge appearance.
"""
import math
from collections.abc import Mapping, Set
from numbers import Integral, Real

try:
    from numpy import bool_ as numpy_bool
except ImportError:
    _BOOLEAN_TYPES = (bool,)
else:
    _BOOLEAN_TYPES = (bool, numpy_bool)


def _ordered_length(value):
    """Require a sized, indexable container with meaningful positional order."""
    if isinstance(value, (Mapping, Set)) or not hasattr(value, '__getitem__'):
        raise ValueError('samples and masks must be ordered containers')
    return len(value)


def swatch_metrics(pixels, foreground):
    """Measure rectangular H x W RGB samples and an H x W boolean mask.

    Images, rows and RGB samples must be ordered, indexable containers.
    RGB channels are finite normalized display values in [0, 1]. All samples,
    including those outside the foreground, are validated. Each channel has 256
    bins: [i/256, (i+1)/256), with 1 included in the last bin. A channel is
    clipped at exactly 1; a pixel is clipped when any RGB channel is clipped.
    The blown-out flag is true only when clipped pixels exceed one fifth of the
    selected pixels. An empty selection has no fraction or flag (both None).
    Results are plain Python values, ordered red, green, blue.
    """
    try:
        height = _ordered_length(pixels)
        if not height or _ordered_length(foreground) != height:
            raise ValueError('pixels and foreground must have matching nonempty shapes')
        width = _ordered_length(pixels[0])
        if not width:
            raise ValueError('image width must be positive')
        histograms = [[0] * 256 for _ in range(3)]
        clipped_channels = [0, 0, 0]
        selected = clipped_pixels = 0
        for y in range(height):
            row, mask_row = pixels[y], foreground[y]
            if _ordered_length(row) != width or _ordered_length(mask_row) != width:
                raise ValueError('pixels and foreground must be rectangular and match')
            for x in range(width):
                pixel, include = row[x], mask_row[x]
                if not isinstance(include, _BOOLEAN_TYPES) or _ordered_length(pixel) != 3:
                    raise ValueError('mask must be boolean and pixels must be RGB')
                values = [pixel[channel] for channel in range(3)]
                if any(isinstance(v, bool) or not isinstance(v, Real) or
                       not math.isfinite(v) or v < 0 or v > 1 for v in values):
                    raise ValueError('RGB values must be finite numbers in [0, 1]')
                if include:
                    selected += 1
                    clipped = False
                    for channel, value in enumerate(values):
                        if isinstance(value, Integral):
                            value = int(value)
                        histograms[channel][min(int(value * 256), 255)] += 1
                        if value == 1:
                            clipped_channels[channel] += 1
                            clipped = True
                    clipped_pixels += clipped
    except (TypeError, OverflowError, IndexError, KeyError) as exc:
        raise ValueError('invalid pixel or foreground shape or value') from exc
    return {
        'foreground_pixels': selected,
        'histograms': histograms,
        'clipped_channels': clipped_channels,
        'clipped_pixels': clipped_pixels,
        'clipped_fraction': clipped_pixels / selected if selected else None,
        'blown_out': clipped_pixels * 5 > selected if selected else None,
    }
