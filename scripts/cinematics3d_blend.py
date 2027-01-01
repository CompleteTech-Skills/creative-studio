"""Execute exact cinematic transition and fade schedules on scene-linear RGBA.

Frames are bounded nested row sequences of RGBA samples. Each supplied frame
declares its color space and input alpha convention. RGB arithmetic is
scene-linear sRGB; no display transform is applied. Transition samples are
combined in premultiplied space. Fades composite over the supplied opaque
scene-linear RGB background (black by default), so the background remains
visible when the fade opacity reaches zero.
"""
from math import isfinite
from numbers import Real

from rig_errors import RigError, require

MAX_PIXELS = 1_000_000
_COLOR_SPACE = 'linear-srgb'


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _frame(value, alpha, color_space):
    require(isinstance(value, dict) and set(value) == {'pixels', 'alpha', 'color_space'},
            'CINEMATICS_BLEND_FRAME', 'Frame supplier must return pixels, alpha and color_space.')
    require(value['alpha'] == alpha and alpha in ('straight', 'premultiplied'),
            'CINEMATICS_BLEND_ALPHA', 'Supplied frame alpha does not match the declared input convention.')
    require(value['color_space'] == color_space == _COLOR_SPACE,
            'CINEMATICS_BLEND_COLOR', 'Frames must use compatible scene-linear sRGB.')
    pixels = value['pixels']
    require(isinstance(pixels, (list, tuple)) and len(pixels) > 0,
            'CINEMATICS_BLEND_DIMENSIONS', 'Expected a nonempty image.')
    width = None
    count = 0
    copied = []
    for row in pixels:
        require(isinstance(row, (list, tuple)) and len(row) > 0,
                'CINEMATICS_BLEND_DIMENSIONS', 'Expected nonempty image rows.')
        if width is None:
            width = len(row)
        require(len(row) == width, 'CINEMATICS_BLEND_DIMENSIONS', 'Image rows must have matching widths.')
        count += width
        require(count <= MAX_PIXELS, 'CINEMATICS_BLEND_LIMIT', 'Image exceeds pixel budget.')
        copied_row = []
        for pixel in row:
            require(isinstance(pixel, (list, tuple)) and len(pixel) == 4
                    and all(_finite_number(channel) for channel in pixel),
                    'CINEMATICS_BLEND_DATA', 'Expected finite RGBA pixel values.')
            require(0 <= pixel[3] <= 1, 'CINEMATICS_BLEND_DATA', 'Alpha must be in [0, 1].')
            copied_row.append(tuple(float(channel) for channel in pixel))
        copied.append(copied_row)
    return copied, len(copied), width


def _background(value):
    require(isinstance(value, (list, tuple)) and len(value) == 3
            and all(_finite_number(channel) for channel in value),
            'CINEMATICS_BLEND_BACKGROUND', 'Fade background must be three finite scene-linear RGB values.')
    return tuple(float(channel) for channel in value)


def _encode(premultiplied, coverage, output_alpha):
    if output_alpha == 'straight':
        rgb = tuple(channel / coverage for channel in premultiplied) if coverage else (0.0, 0.0, 0.0)
    else:
        rgb = premultiplied
    return (*rgb, coverage)


def render(schedule, frame_supplier, output_frame, *, alpha='straight',
           output_alpha='straight', fade_background=(0, 0, 0),
           color_space='linear-srgb', source_id=None):
    """Return newly allocated RGBA rows for one exact schedule position.

    ``frame_supplier(source_id, local_time)`` must return a mapping with
    ``pixels`` (nested RGBA rows), ``alpha`` and ``color_space``. The declared
    ``alpha`` argument must match every supplied frame. A transition schedule
    supplies exact ``(source_id, local_time, weight)`` rows. A fade schedule
    supplies ``(opacity, local_time)`` and requires the caller's ``source_id``.
    Zero-weight inputs are not fetched. The fade background is opaque RGB.
    """
    require(callable(frame_supplier), 'CINEMATICS_BLEND_SUPPLIER', 'Expected a callable frame supplier.')
    require(alpha in ('straight', 'premultiplied') and
            output_alpha in ('straight', 'premultiplied'),
            'CINEMATICS_BLEND_ALPHA', 'Explicit supported input and output alpha conventions are required.')
    require(color_space == _COLOR_SPACE, 'CINEMATICS_BLEND_COLOR', 'Only scene-linear sRGB is supported.')

    samples = schedule.sample(output_frame)
    fade = (isinstance(samples, tuple) and len(samples) == 2
            and isinstance(samples[0], Real) and not isinstance(samples[0], bool))
    if fade:
        opacity, local_time = samples
        require(0 <= opacity <= 1, 'CINEMATICS_BLEND_WEIGHT', 'Fade opacity must be in [0, 1].')
        require(source_id is not None, 'CINEMATICS_BLEND_SOURCE', 'Fade rendering requires a source identity.')
        background = _background(fade_background)
        inputs = [(source_id, local_time, opacity)]
        use_fade_background = True
    else:
        require(isinstance(samples, (list, tuple)) and bool(samples),
                'CINEMATICS_BLEND_SCHEDULE', 'Schedule returned no transition samples.')
        inputs = samples
        use_fade_background = False
        background = None

    loaded = []
    dimensions = None
    for sample in inputs:
        require(isinstance(sample, (list, tuple)) and len(sample) == 3,
                'CINEMATICS_BLEND_SCHEDULE', 'Expected source identity, local time and exact weight.')
        identity, local_time, weight = sample
        require(_finite_number(weight) and 0 <= weight <= 1,
                'CINEMATICS_BLEND_WEIGHT', 'Schedule weight must be finite and in [0, 1].')
        if weight == 0:
            continue
        try:
            supplied = frame_supplier(identity, local_time)
        except Exception as exc:
            if isinstance(exc, RigError):
                raise
            raise RigError('CINEMATICS_BLEND_MISSING', 'Required source frame is unavailable.') from exc
        require(supplied is not None, 'CINEMATICS_BLEND_MISSING', 'Required source frame is unavailable.')
        pixels, height, width = _frame(supplied, alpha, color_space)
        if dimensions is None:
            dimensions = (height, width)
        require(dimensions == (height, width), 'CINEMATICS_BLEND_DIMENSIONS',
                'All contributing frames must have matching dimensions.')
        loaded.append((pixels, float(weight)))
    require(bool(loaded), 'CINEMATICS_BLEND_MISSING', 'Schedule has no contributing source frame.')

    height, width = dimensions
    result = []
    for y in range(height):
        row = []
        for x in range(width):
            premul = [0.0, 0.0, 0.0]
            coverage = 0.0
            for pixels, weight in loaded:
                pixel = pixels[y][x]
                pixel_alpha = pixel[3]
                coverage += pixel_alpha * weight
                scale = pixel_alpha if alpha == 'straight' else (1.0 if pixel_alpha else 0.0)
                for channel in range(3):
                    premul[channel] += pixel[channel] * scale * weight
            if use_fade_background:
                opacity = loaded[0][1]
                effective_alpha = opacity * loaded[0][0][y][x][3]
                coverage += 1.0 - effective_alpha
                for channel in range(3):
                    premul[channel] += background[channel] * (1.0 - effective_alpha)
            require(_finite_number(coverage) and all(_finite_number(channel) for channel in premul),
                    'CINEMATICS_BLEND_DATA', 'Blend produced nonfinite pixel values.')
            row.append(_encode(premul, coverage, output_alpha))
        result.append(row)
    return result
