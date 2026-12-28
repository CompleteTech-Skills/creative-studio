"""Offline measurements of caller-supplied display-referred RGB swatches.

These measurements do not render, apply a view transform, or judge appearance.
"""
import math
from numbers import Real


def swatch_metrics(pixels, foreground):
    """Measure rectangular H x W RGB samples and an H x W boolean mask.

    RGB channels are finite normalized display values in [0, 1]. All samples,
    including those outside the foreground, are validated. Each channel has 256
    bins: [i/256, (i+1)/256), with 1 included in the last bin. A channel is
    clipped at exactly 1; a pixel is clipped when any RGB channel is clipped.
    The blown-out flag is true only when clipped pixels exceed one fifth of the
    selected pixels. An empty selection has no fraction or flag (both None).
    Results are plain Python values, ordered red, green, blue.
    """
    try:
        height = len(pixels)
        if not height or len(foreground) != height:
            raise ValueError('pixels and foreground must have matching nonempty shapes')
        width = len(pixels[0])
        if not width:
            raise ValueError('image width must be positive')
        histograms = [[0] * 256 for _ in range(3)]
        clipped_channels = [0, 0, 0]
        selected = clipped_pixels = 0
        for row, mask_row in zip(pixels, foreground):
            if len(row) != width or len(mask_row) != width:
                raise ValueError('pixels and foreground must be rectangular and match')
            for pixel, include in zip(row, mask_row):
                if type(include) is not bool or len(pixel) != 3:
                    raise ValueError('mask must be boolean and pixels must be RGB')
                if any(isinstance(v, bool) or not isinstance(v, Real) or
                       not math.isfinite(v) or v < 0 or v > 1 for v in pixel):
                    raise ValueError('RGB values must be finite numbers in [0, 1]')
                if include:
                    selected += 1
                    clipped = False
                    for channel, value in enumerate(pixel):
                        histograms[channel][min(int(value * 256), 255)] += 1
                        if value == 1:
                            clipped_channels[channel] += 1
                            clipped = True
                    clipped_pixels += clipped
    except (TypeError, OverflowError) as exc:
        raise ValueError('invalid pixel or foreground shape or value') from exc
    return {
        'foreground_pixels': selected,
        'histograms': histograms,
        'clipped_channels': clipped_channels,
        'clipped_pixels': clipped_pixels,
        'clipped_fraction': clipped_pixels / selected if selected else None,
        'blown_out': clipped_pixels * 5 > selected if selected else None,
    }
