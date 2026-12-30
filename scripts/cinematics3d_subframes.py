"""Integrate caller-supplied scene-linear RGBA subframes for one exposure.

Each sample has exactly ``time``, ``shot_id`` and ``rgba`` keys. This module
consumes actual images and never evaluates a scene or synthesizes poses.
"""
from math import isfinite
from numbers import Real

from cinematics3d_contracts import validate_document
from cinematics3d_shutter import from_cinematics_time, plan
from rig_errors import require

MAX_PIXELS = 1_000_000


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _dimensions(image):
    require(isinstance(image, (list, tuple)) and bool(image),
            'CINEMATICS_SUBFRAMES_DIMENSIONS', 'Image must contain rows.')
    require(isinstance(image[0], (list, tuple)) and bool(image[0]),
            'CINEMATICS_SUBFRAMES_DIMENSIONS', 'Image must contain pixels.')
    height, width = len(image), len(image[0])
    require(height * width <= MAX_PIXELS, 'CINEMATICS_SUBFRAMES_LIMIT',
            'Image exceeds pixel budget.')
    return height, width


def integrate(effect, frame, fps, shot_start, shot_end, samples, *, alpha,
              output_alpha, shot_id, placement='center', offset=0):
    """Average the planned images in premultiplied scene-linear space.

    ``alpha`` describes input pixels and ``output_alpha`` selects the result
    convention. RGB may be negative or HDR; alpha must be finite in [0, 1]. A
    zero-width shutter deliberately requires one unique image at the reference
    time. All tags, dimensions and values are validated before result allocation.
    """
    effect = validate_document(effect)
    require(effect['kind'] == 'cinematics3d-effect' and
            effect['operation']['type'] == 'motion-blur',
            'CINEMATICS_SUBFRAMES_EFFECT', 'Expected a motion-blur effect.')
    require(alpha in ('straight', 'premultiplied') and
            output_alpha in ('straight', 'premultiplied'),
            'CINEMATICS_SUBFRAMES_ALPHA', 'Explicit alpha conventions are required.')
    require(isinstance(shot_id, str) and bool(shot_id),
            'CINEMATICS_SUBFRAMES_SHOT', 'A nonempty shot identity is required.')
    params = effect['operation']['parameters']
    shutter_width = params['shutter_frames'] if effect['enabled'] else 0
    count = params['samples'] if effect['enabled'] else 1
    timing = plan(frame, fps, shot_start, shot_end, width=shutter_width,
                  samples=count, placement=placement, offset=offset)
    expected = timing['samples'][:1] if shutter_width == 0 else timing['samples']
    require(isinstance(samples, (list, tuple)) and len(samples) == len(expected),
            'CINEMATICS_SUBFRAMES_COVERAGE', 'Sample count does not match shutter plan.')

    dimensions = None
    seen = set()
    validated = []
    for sample in samples:
        require(isinstance(sample, dict) and set(sample) == {'time', 'shot_id', 'rgba'},
                'CINEMATICS_SUBFRAMES_INPUT', 'Each sample needs time, shot_id and rgba.')
        require(sample['shot_id'] == shot_id, 'CINEMATICS_SUBFRAMES_SHOT',
                'Sample shot identity does not match the requested shot.')
        sample_time = from_cinematics_time(sample['time'])
        require(sample_time in expected and sample_time not in seen,
                'CINEMATICS_SUBFRAMES_COVERAGE', 'Sample time is unexpected or duplicated.')
        seen.add(sample_time)
        image = sample['rgba']
        shape = _dimensions(image)
        if dimensions is None:
            dimensions = shape
        require(shape == dimensions, 'CINEMATICS_SUBFRAMES_DIMENSIONS',
                'Sample image dimensions do not match.')
        for row in image:
            require(isinstance(row, (list, tuple)) and len(row) == shape[1],
                    'CINEMATICS_SUBFRAMES_DIMENSIONS', 'Image is not rectangular.')
            for pixel in row:
                require(isinstance(pixel, (list, tuple)) and len(pixel) == 4 and
                        all(_finite(value) for value in pixel) and
                        0 <= pixel[3] <= 1,
                        'CINEMATICS_SUBFRAMES_DATA', 'Invalid finite RGBA pixel.')
        validated.append((sample_time, image))
    require(seen == set(expected), 'CINEMATICS_SUBFRAMES_COVERAGE',
            'A planned sample is missing.')

    ordered = [image for _, image in sorted(validated, key=lambda item: item[0])]
    height, pixel_width = dimensions
    divisor = len(expected)
    result = []
    for y in range(height):
        output_row = []
        for x in range(pixel_width):
            premult_rgb = [0.0, 0.0, 0.0]
            out_a = 0.0
            for image in ordered:
                pixel = image[y][x]
                a = pixel[3]
                out_a += a / divisor
                scale = (1.0 if a else 0.0) if alpha == 'premultiplied' else a
                for channel in range(3):
                    premult_rgb[channel] += pixel[channel] * scale / divisor
            if output_alpha == 'straight':
                rgb = [value / out_a for value in premult_rgb] if out_a else [0.0] * 3
            else:
                rgb = premult_rgb
            require(all(_finite(value) for value in rgb) and _finite(out_a),
                    'CINEMATICS_SUBFRAMES_DATA', 'Integrated output is not finite.')
            output_row.append([*rgb, out_a])
        result.append(output_row)
    return result
