"""Offline scene-linear RGB measurements for shader-ball calibration."""
import math


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f'{name} must be a finite number') from exc
    if not math.isfinite(result):
        raise ValueError(f'{name} must be a finite number')
    return result


def analyze_gray_card(image, rectangle, clipping_threshold):
    """Measure a card and highlights in a scene-linear Rec.709 RGB image.

    Image is a nonempty rectangular list or tuple of rows of RGB triples;
    channel samples are finite numbers in the same linear domain as the finite
    clipping threshold. HDR and negative values are retained. Rectangle is
    (left, top, right, bottom) in integer pixel coordinates: left and top are
    inclusive, right and bottom exclusive, with the origin at the first pixel
    of the first row. The rectangle must be nonempty and inside the image.

    Return gray_card_median_luminance (the mean of the two middle luminances
    for an even number of pixels) and clipped_highlight_fraction (the fraction
    of all image pixels with any channel greater than or equal to the threshold).
    Every sample is validated, including pixels outside the card.
    """
    threshold = _finite_number(clipping_threshold, 'clipping_threshold')
    if not isinstance(image, (list, tuple)) or not image:
        raise ValueError('image must contain rows of RGB pixels')
    if not isinstance(image[0], (list, tuple)) or not image[0]:
        raise ValueError('image must contain nonempty rows')
    height, width = len(image), len(image[0])
    if (not isinstance(rectangle, (list, tuple)) or len(rectangle) != 4 or
            any(isinstance(v, bool) or not isinstance(v, int) for v in rectangle)):
        raise ValueError('rectangle must contain four integer edges')
    left, top, right, bottom = rectangle
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError('rectangle must be nonempty and within the image')

    luminances = []
    clipped = 0
    for y, row in enumerate(image):
        if not isinstance(row, (list, tuple)) or len(row) != width:
            raise ValueError('image rows must have equal width')
        for x, pixel in enumerate(row):
            if not isinstance(pixel, (list, tuple)) or len(pixel) != 3:
                raise ValueError('each pixel must contain exactly three channels')
            red, green, blue = (_finite_number(v, 'sample') for v in pixel)
            clipped += red >= threshold or green >= threshold or blue >= threshold
            if left <= x < right and top <= y < bottom:
                luminances.append(math.fsum((0.2126 * red, 0.7152 * green, 0.0722 * blue)))
    luminances.sort()
    middle = len(luminances) // 2
    median = luminances[middle]
    if len(luminances) % 2 == 0:
        median = luminances[middle - 1] / 2 + median / 2
    return {'gray_card_median_luminance': median,
            'clipped_highlight_fraction': clipped / (width * height)}
