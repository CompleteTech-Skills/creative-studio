"""Bounded image-space motion-vector blur preview for admitted cinematic passes.

This transports premultiplied RGBA samples through the supplied pixel/frame
vectors. It is a preview approximation; it does not evaluate scene subframes.
"""
from collections.abc import Mapping
import math

from cinematics3d_passes import validate_passes
from cinematics3d_shutter import plan


_DEFAULT_MAX_WORK = 16_777_216
_MAX_PIXELS = 1_048_576


def _fail(message):
    raise ValueError(message)


def preview_motion_blur(layout, buffers, *, frame, shot_start, shot_end, fps,
                        sample_count, shutter_width, allow_approximation,
                        visibility=None, max_work=_DEFAULT_MAX_WORK):
    """Return a bounded premultiplied RGBA vector-blur preview.

    Motion vectors are pixels per frame (+X right, +Y up). Each source pixel
    is splatted along its shutter trajectory with bilinear coverage. Edge taps
    clamp to the image; RGB and alpha are accumulated together.
    """
    if allow_approximation is not True:
        _fail('Motion-vector preview requires explicit approximation permission')
    if type(max_work) is not int or max_work <= 0:
        _fail('Motion blur work limit must be a positive integer')
    if not isinstance(layout, Mapping):
        _fail('Expected pass layout mapping')
    rgba_names = [name for name, spec in layout.items()
                  if isinstance(spec, (tuple, list)) and len(spec) == 2 and spec[0] == 'rgba']
    vector_names = [name for name, spec in layout.items()
                    if isinstance(spec, (tuple, list)) and len(spec) == 2 and spec[0] == 'vector']
    if len(rgba_names) != 1 or len(vector_names) != 1:
        _fail('Expected exactly one RGBA pass and one motion vector pass')
    rgba_name, vector_name = rgba_names[0], vector_names[0]
    if tuple(layout[rgba_name][1]) != ('R', 'G', 'B', 'A'):
        _fail('RGBA pass channels must be ordered R, G, B, A')
    if tuple(layout[vector_name][1]) != ('X', 'Y'):
        _fail('Motion vector pass must contain ordered X, Y channels')

    admitted = validate_passes(layout, buffers, visibility=visibility)
    rgba_buffer, vector_buffer = buffers[rgba_name], buffers[vector_name]
    width, height = rgba_buffer['width'], rgba_buffer['height']
    if type(frame) is not dict or frame.get('frame') != rgba_buffer['frame']:
        _fail('Requested frame does not match admitted pass frame')
    pixel_count = width * height
    if pixel_count > _MAX_PIXELS:
        _fail('Motion blur image exceeds the pixel limit')
    # The planner validates the exact stamp, sample count, shutter width, and
    # complete half-open shot coverage before any image work begins.
    shutter = plan(frame, fps, shot_start, shot_end, width=shutter_width,
                   samples=sample_count)
    if pixel_count * sample_count > max_work:
        _fail('Motion blur work exceeds the configured limit')

    colors = tuple(zip(*(admitted[rgba_name][channel] for channel in ('R', 'G', 'B', 'A'))))
    vx = admitted[vector_name]['X']
    vy = admitted[vector_name]['Y']
    totals = [[0.0, 0.0, 0.0, 0.0] for _ in range(pixel_count)]
    midpoint = (shutter['opening'] + shutter['closing']) / 2
    for sample_time in shutter['samples']:
        # The planner centers the shutter on the requested frame by default.
        delta = float(sample_time - midpoint)
        for source, color in enumerate(colors):
            x, row = source % width, source // width
            target_x = x + vx[source] * delta
            target_row = row - vy[source] * delta
            if not math.isfinite(target_x) or not math.isfinite(target_row):
                _fail('Motion vector displacement is nonfinite')
            x0, y0 = int(target_x // 1), int(target_row // 1)
            fx, fy = target_x - x0, target_row - y0
            for raw_y, wy in ((y0, 1.0 - fy), (y0 + 1, fy)):
                yy = min(height - 1, max(0, raw_y))
                for raw_x, wx in ((x0, 1.0 - fx), (x0 + 1, fx)):
                    xx = min(width - 1, max(0, raw_x))
                    weight = wx * wy
                    target = totals[yy * width + xx]
                    for channel in range(4):
                        target[channel] += color[channel] * weight
    scale = 1.0 / sample_count
    pixels = tuple(tuple(value * scale for value in pixel) for pixel in totals)
    return {'width': width, 'height': height, 'pixels': pixels,
            'approximate': True, 'rendered': False}
